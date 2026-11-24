"""Verify Core ML Multifunction Shared Backbone parity, latency, and isolated per-tier RSS.

Each tier is benchmarked in its own fresh Core ML-only subprocess (no PyTorch loaded in
the Core ML process, and no prior tiers resident in memory) so `ru_maxrss` reflects the
true standalone memory footprint of each sequence tier.

Usage:
    uv run python -m backbone.verify_coreml --model models/backbone_fp16.mlpackage
    uv run python -m backbone.verify_coreml --model models/backbone_fp16.mlpackage --tiers 128,512,2048,4096,8192
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from backbone.wrapper import BackboneWrapper
from common.checkpoint import load_model, load_tokenizer
from common.parity import compare_embeddings

DEFAULT_TIERS = (128, 512, 2048, 4096, 8192)


def _peak_rss_gib() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)


def _run_worker(model_path: Path, fn_name: str, compute_units: str, inputs_npz: Path, out_json: Path) -> None:
    """Isolated Core ML-only worker: loads one function, runs warmup + timed predict, records RSS."""
    cu_map = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    data = np.load(inputs_npz)
    inputs = {
        "input_ids": data["input_ids"],
        "attention_mask": data["attention_mask"],
        "media_features": data["media_features"],
    }

    t_load = time.perf_counter()
    if model_path.suffix == ".mlmodelc":
        mlmodel = ct.models.CompiledMLModel(
            str(model_path),
            function_name=fn_name,
            compute_units=cu_map[compute_units],
        )
    else:
        mlmodel = ct.models.MLModel(
            str(model_path),
            function_name=fn_name,
            compute_units=cu_map[compute_units],
        )
    load_s = time.perf_counter() - t_load
    rss_after_load = _peak_rss_gib()

    # Warmup + timed run
    out = mlmodel.predict(inputs)
    t0 = time.perf_counter()
    out = mlmodel.predict(inputs)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    peak_rss = _peak_rss_gib()

    out_emb_path = out_json.with_suffix(".npy")
    np.save(out_emb_path, out["embedding"])
    out_json.write_text(
        json.dumps(
            {
                "load_s": load_s,
                "latency_ms": latency_ms,
                "rss_after_load_gib": rss_after_load,
                "peak_rss_gib": peak_rss,
                "embedding_path": str(out_emb_path),
            }
        )
    )


def _build_test_cases(
    tiers: tuple[int, ...],
    tokenizer,
    cfg,
) -> list[tuple[str, str, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build deterministic text + mixed-fusion test cases for the requested tiers."""
    hidden_size = cfg.text_config.hidden_size
    short_text = "task: search result | query: How does Core ML run transformer models on Apple Silicon?"
    cases: list[tuple[str, str, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    for tier in tiers:
        fn_name = f"s{tier}"
        if tier <= 512:
            text = short_text
        else:
            # Generate long text that scales with tier (>512 real tokens to exercise sliding window)
            n_sentences = max(60, tier // 25)
            text = " ".join(
                f"Sentence {i}: EmbeddingGemma 2 combines sliding-window attention with full attention every sixth layer."
                for i in range(n_sentences)
            )
        enc = tokenizer(text, return_tensors="pt", padding="max_length", max_length=tier, truncation=True)
        real_toks = int(enc["attention_mask"].sum().item())
        cases.append(
            (
                fn_name,
                f"text_{fn_name} (real={real_toks})",
                enc["input_ids"].to(torch.int32),
                enc["attention_mask"].to(torch.int32),
                torch.zeros((1, tier, hidden_size), dtype=torch.float32),
            )
        )

        # Also test interleaved multimodal fusion on the 512 tier
        if tier == 512:
            torch.manual_seed(42)
            n_img, n_aud = 280, 100
            prefix_ids = tokenizer("Describe and transcribe:", add_special_tokens=True)["input_ids"]
            mid_ids = tokenizer("Audio clip:", add_special_tokens=False)["input_ids"]
            seq_ids = (
                prefix_ids
                + [cfg.boi_token_id]
                + [cfg.image_token_id] * n_img
                + [cfg.eoi_token_id]
                + mid_ids
                + [cfg.boa_token_id]
                + [cfg.audio_token_id] * n_aud
                + [cfg.eoa_token_index]
            )
            pad_len = 512 - len(seq_ids)
            ids_mm = torch.tensor([seq_ids + [cfg.text_config.pad_token_id] * pad_len], dtype=torch.int32)
            mask_mm = torch.tensor([[1] * len(seq_ids) + [0] * pad_len], dtype=torch.int32)
            media_mm = torch.randn((1, 512, hidden_size), dtype=torch.float32) * 0.5
            cases.append(("s512", "mixed_fusion_s512", ids_mm, mask_mm, media_mm))

    return cases


@torch.no_grad()
def verify_isolated(model_path: Path, tiers: tuple[int, ...], compute_units: str = "ALL") -> None:
    print("Computing PyTorch F32 reference embeddings...")
    pt_model = load_model(dtype=torch.float32, load_vision=False, load_audio=False, attn_implementation="eager")
    wrapper = BackboneWrapper(pt_model).eval()
    tokenizer = load_tokenizer()
    cases = _build_test_cases(tiers, tokenizer, pt_model.config)

    with tempfile.TemporaryDirectory(prefix="eg2_verify_") as tmpdir:
        tmp = Path(tmpdir)
        prepared: list[tuple[str, str, Path, np.ndarray]] = []
        for idx, (fn_name, case_name, ids, mask, media) in enumerate(cases):
            pt_emb = wrapper(ids, mask, media).numpy()
            inp_path = tmp / f"case_{idx}.npz"
            np.savez(
                inp_path,
                input_ids=ids.numpy(),
                attention_mask=mask.numpy(),
                media_features=media.numpy(),
            )
            prepared.append((fn_name, case_name, inp_path, pt_emb))

        # Free PyTorch model before launching Core ML subprocesses
        del wrapper, pt_model

        print(f"\n=== Isolated Per-Tier Core ML Verification ({compute_units}) ===")
        all_ok = True
        for idx, (fn_name, case_name, inp_path, pt_emb) in enumerate(prepared):
            out_json = tmp / f"out_{idx}.json"
            cmd = [
                sys.executable,
                "-m",
                "backbone.verify_coreml",
                "--worker",
                "--model",
                str(model_path),
                "--fn",
                fn_name,
                "--compute-units",
                compute_units,
                "--inputs-npz",
                str(inp_path),
                "--out-json",
                str(out_json),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0 or not out_json.exists():
                all_ok = False
                err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
                print(f"  {case_name}: FAILED (exit {proc.returncode}) {' | '.join(err_tail)}")
                continue

            stats = json.loads(out_json.read_text())
            cm_emb = np.load(stats["embedding_path"])
            res = compare_embeddings(case_name, pt_emb, cm_emb)
            print(
                f"  {res.format_line()}  "
                f"[load={stats['load_s']:.2f}s, run={stats['latency_ms']:.1f}ms, "
                f"peak_rss={stats['peak_rss_gib']:.2f} GiB]"
            )
            threshold = 0.995 if "mixed_fusion" in case_name else 0.999
            if res.cosine_similarity <= threshold:
                all_ok = False
                print(f"    -> BELOW THRESHOLD ({threshold})")

        if not all_ok:
            raise SystemExit(1)
        print("\nAll isolated per-tier Core ML checks PASSED.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Core ML Multifunction Shared Backbone parity and RSS.")
    parser.add_argument("--model", type=Path, default=Path("models/backbone_fp16.mlpackage"))
    parser.add_argument("--tiers", default=",".join(str(t) for t in DEFAULT_TIERS))
    parser.add_argument("--compute-units", choices=("ALL", "CPU_AND_GPU", "CPU_AND_NE", "CPU_ONLY"), default="ALL")
    # Internal worker flags
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--fn", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--inputs-npz", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out-json", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        _run_worker(args.model, args.fn, args.compute_units, args.inputs_npz, args.out_json)
        return

    tiers = tuple(sorted({int(x.strip()) for x in args.tiers.split(",") if x.strip()}))
    verify_isolated(args.model, tiers=tiers, compute_units=args.compute_units)


if __name__ == "__main__":
    main()
