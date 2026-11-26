"""Verify Core ML Multifunction Audio Encoder parity, latency, isolated RSS, MLComputePlan, and E2E handoff.

Each tier is benchmarked in its own fresh Core ML-only subprocess (no PyTorch loaded in
the Core ML process) so `ru_maxrss` reflects the true standalone memory footprint.

Usage:
    uv run python -m audio.verify_coreml --model models/audio_fp16.mlmodelc
    uv run python -m audio.verify_coreml --model models/audio_fp16.mlmodelc --backbone models/backbone_fp16.mlmodelc
"""

from __future__ import annotations

import argparse
import collections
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
from transformers import AutoFeatureExtractor

from audio.verify_pytorch import extract_and_pad, make_synthetic_audio
from audio.wrapper import AUDIO_TIERS
from backbone.verify_pytorch import reference_pool_and_norm
from common.checkpoint import load_model, load_tokenizer, resolve_checkpoint
from common.parity import compare_embeddings

DEFAULT_TIERS = ("a8", "a16", "a30")


def _peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)


def _cu_enum(name: str) -> ct.ComputeUnit:
    return {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }[name]


def _load_coreml(model_path: Path, fn_name: str, compute_units: str):
    cu = _cu_enum(compute_units)
    if model_path.suffix == ".mlmodelc":
        return ct.models.CompiledMLModel(str(model_path), function_name=fn_name, compute_units=cu)
    return ct.models.MLModel(str(model_path), function_name=fn_name, compute_units=cu)


def _run_audio_worker(
    model_path: Path, fn_name: str, compute_units: str, inputs_npz: Path, out_json: Path
) -> None:
    """Isolated Core ML-only worker: loads one audio tier, runs warmup + timed predict, records RSS."""
    data = np.load(inputs_npz)
    inputs = {
        "input_features": data["input_features"],
        "input_features_mask": data["input_features_mask"],
    }

    t_load = time.perf_counter()
    mlmodel = _load_coreml(model_path, fn_name, compute_units)
    load_s = time.perf_counter() - t_load
    rss_after_load = _peak_rss_gib()

    # Warmup + timed run
    out = mlmodel.predict(inputs)
    t0 = time.perf_counter()
    out = mlmodel.predict(inputs)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    peak_rss = _peak_rss_gib()

    out_path = out_json.with_suffix(".npy")
    np.save(out_path, out["audio_features"])
    out_json.write_text(
        json.dumps(
            {
                "load_s": load_s,
                "latency_ms": latency_ms,
                "rss_after_load_gib": rss_after_load,
                "peak_rss_gib": peak_rss,
                "features_path": str(out_path),
            }
        )
    )


def _run_e2e_worker(
    audio_path: Path,
    backbone_path: Path,
    compute_units: str,
    spec_json: Path,
    out_json: Path,
) -> None:
    """Isolated Core ML-only worker: runs Audio (.mlmodelc) -> Backbone (.mlmodelc) end-to-end."""
    spec = json.loads(spec_json.read_text())
    loaded_audio: dict[str, object] = {}
    media_chunks: list[np.ndarray] = []

    t0 = time.perf_counter()
    for item in spec["audio_items"]:
        fn = item["fn_name"]
        if fn not in loaded_audio:
            loaded_audio[fn] = _load_coreml(audio_path, fn, compute_units)
        data = np.load(item["npz_path"])
        out = loaded_audio[fn].predict(
            {
                "input_features": data["input_features"],
                "input_features_mask": data["input_features_mask"],
            }
        )
        valid_tokens = int(item["valid_tokens"])
        media_chunks.append(out["audio_features"][0, :valid_tokens, :])
    audio_ms = (time.perf_counter() - t0) * 1000.0

    bb_data = np.load(spec["backbone_npz"])
    bb_fn = spec["backbone_fn"]
    backbone_model = _load_coreml(backbone_path, bb_fn, compute_units)

    seq_len = int(bb_data["input_ids"].shape[1])
    hidden_size = int(media_chunks[0].shape[-1])
    media_buf = np.zeros((1, seq_len, hidden_size), dtype=np.float32)
    stacked = np.concatenate(media_chunks, axis=0)
    media_buf[0, : stacked.shape[0], :] = stacked

    t1 = time.perf_counter()
    bb_out = backbone_model.predict(
        {
            "input_ids": bb_data["input_ids"],
            "attention_mask": bb_data["attention_mask"],
            "media_features": media_buf,
        }
    )
    backbone_ms = (time.perf_counter() - t1) * 1000.0
    peak_rss = _peak_rss_gib()

    emb_path = out_json.with_suffix(".npy")
    np.save(emb_path, bb_out["embedding"])
    out_json.write_text(
        json.dumps(
            {
                "audio_ms": audio_ms,
                "backbone_ms": backbone_ms,
                "peak_rss_gib": peak_rss,
                "embedding_path": str(emb_path),
            }
        )
    )


def _inspect_compute_plan(model_path: Path, compute_units: str = "ALL") -> None:
    """Inspect MLComputePlan device placement across ops in the compiled Audio model."""
    from coremltools.models.compute_plan import MLComputePlan

    print(f"\n=== MLComputePlan Inspection ({model_path.name}, {compute_units}) ===")
    plan = MLComputePlan.load_from_path(str(model_path), compute_units=_cu_enum(compute_units))
    program = plan.model_structure.program
    if program is None:
        print("  No MLProgram structure found in compute plan.")
        return

    for fn_name, fn in program.functions.items():
        dev_counts: collections.Counter[str] = collections.Counter()
        cpu_ops: collections.Counter[str] = collections.Counter()
        total_ops = 0
        for op in fn.block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is None:
                continue
            total_ops += 1
            pref = type(usage.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
            dev_counts[pref] += 1
            if pref == "CPU":
                cpu_ops[op.operator_name] += 1
        summary = ", ".join(f"{k}={v}" for k, v in dev_counts.most_common())
        print(f"  {fn_name} ({total_ops} ops): {summary}")
        if cpu_ops:
            top_cpu = ", ".join(f"{op}({cnt})" for op, cnt in cpu_ops.most_common(8))
            print(f"    CPU ops: {top_cpu}")


def _invoke_worker(cmd: list[str]) -> dict:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err_tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-8:])
        raise RuntimeError(f"Worker exited with code {proc.returncode}:\n{err_tail}")
    return json.loads(Path(cmd[-1]).read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Core ML Audio Encoder parity, RSS, and MLComputePlan.")
    parser.add_argument("--model", type=Path, default=Path("models/audio_fp16.mlmodelc"))
    parser.add_argument("--backbone", type=Path, default=Path("models/backbone_fp16.mlmodelc"))
    parser.add_argument("--tiers", default="a8,a16,a30")
    parser.add_argument("--compute-units", default="ALL", choices=("ALL", "CPU_AND_GPU", "CPU_AND_NE", "CPU_ONLY"))
    parser.add_argument("--skip-e2e", action="store_true", help="Skip Audio -> Backbone E2E checks")
    # Internal worker flags
    parser.add_argument("--_worker", choices=("audio", "e2e"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_fn", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_in", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_out", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker == "audio":
        _run_audio_worker(args.model, args._fn, args.compute_units, args._in, args._out)
        return
    if args._worker == "e2e":
        _run_e2e_worker(args.model, args.backbone, args.compute_units, args._in, args._out)
        return

    tiers = tuple(x.strip() for x in args.tiers.split(",") if x.strip())
    ckpt = resolve_checkpoint()
    feature_extractor = AutoFeatureExtractor.from_pretrained(ckpt, local_files_only=True)
    tokenizer = load_tokenizer()

    print("Loading PyTorch F32 reference model (backbone + audio)...")
    pt_model = load_model(dtype=torch.float32, load_vision=False, load_audio=True, attn_implementation="eager")

    all_passed = True

    with tempfile.TemporaryDirectory(prefix="eg2_audio_verify_") as tmpdir:
        tmp = Path(tmpdir)

        print(f"\n=== 1. Standalone Core ML Audio Parity & Isolated RSS ({args.model.name}, {args.compute_units}) ===")
        standalone_cases = [
            ("a8", 1.5, 101),
            ("a8", 8.0, 102),
            ("a16", 12.0, 201),
            ("a16", 16.0, 202),
            ("a30", 25.0, 301),
            ("a30", 30.0, 302),
        ]

        for idx, (tier_name, dur_sec, seed) in enumerate(standalone_cases):
            if tier_name not in tiers:
                continue
            mel_frames = AUDIO_TIERS[tier_name]
            wav = make_synthetic_audio(dur_sec, seed)
            feats, mask_i32, valid_tokens = extract_and_pad(feature_extractor, wav, mel_frames)

            ref_proc = feature_extractor([wav], sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                ref_out = pt_model.get_audio_features(
                    input_features=ref_proc["input_features"],
                    input_features_mask=ref_proc["input_features_mask"],
                    return_dict=True,
                )
                ref = ref_out.pooler_output[ref_out.attention_mask].numpy()

            in_npz = tmp / f"in_{idx}.npz"
            out_json = tmp / f"out_{idx}.json"
            np.savez(in_npz, input_features=feats.numpy(), input_features_mask=mask_i32.numpy())

            info = _invoke_worker(
                [
                    sys.executable,
                    "-m",
                    "audio.verify_coreml",
                    "--model",
                    str(args.model),
                    "--compute-units",
                    args.compute_units,
                    "--_worker",
                    "audio",
                    "--_fn",
                    tier_name,
                    "--_in",
                    str(in_npz),
                    "--_out",
                    str(out_json),
                ]
            )
            cand_full = np.load(info["features_path"])
            cand = cand_full[0, :valid_tokens, :]
            pad_max = (
                float(np.abs(cand_full[0, valid_tokens:, :]).max())
                if valid_tokens < cand_full.shape[1]
                else 0.0
            )
            res = compare_embeddings(f"{tier_name}_{dur_sec:.1f}s (toks={valid_tokens})", ref, cand)
            print(
                f"  {res.format_line()}  pad_max={pad_max:.2e}  "
                f"load={info['load_s']:.2f}s  lat={info['latency_ms']:.1f}ms  "
                f"rss={info['peak_rss_gib']:.2f}GiB"
            )
            if res.cosine_similarity < 0.999 or pad_max > 0.0:
                all_passed = False

        _inspect_compute_plan(args.model, args.compute_units)

        if not args.skip_e2e and args.backbone.exists():
            print(
                f"\n=== 2. End-to-End Core ML Audio -> Backbone ({args.model.name} -> {args.backbone.name}) ==="
            )
            cfg = pt_model.config
            boa_id = tokenizer.convert_tokens_to_ids("<|audio>")
            eoa_id = tokenizer.convert_tokens_to_ids("<audio|>")
            aud_tok_id = cfg.audio_token_id
            pad_id = cfg.text_config.pad_token_id

            e2e_cases = [
                ("single_audio_a8_s512", [("a8", 4.0, 401)], 512, "s512"),
                ("single_audio_a30_s2048", [("a30", 25.0, 402)], 2048, "s2048"),
                ("multi_audio_a8_a16_s2048", [("a8", 3.0, 403), ("a16", 12.0, 404)], 2048, "s2048"),
            ]

            for case_idx, (case_name, clips, seq_len, bb_fn) in enumerate(e2e_cases):
                audio_items = []
                ref_media_chunks = []
                seq_ids = tokenizer(
                    "task: search result | query: Describe the audio clips: ", add_special_tokens=True
                )["input_ids"]

                for c_idx, (tier_name, dur_sec, seed) in enumerate(clips):
                    if c_idx > 0:
                        seq_ids += tokenizer(" and ", add_special_tokens=False)["input_ids"]
                    mel_frames = AUDIO_TIERS[tier_name]
                    wav = make_synthetic_audio(dur_sec, seed)
                    feats, mask_i32, valid_tokens = extract_and_pad(feature_extractor, wav, mel_frames)

                    ref_proc = feature_extractor([wav], sampling_rate=16000, return_tensors="pt")
                    with torch.no_grad():
                        ref_out = pt_model.get_audio_features(
                            input_features=ref_proc["input_features"],
                            input_features_mask=ref_proc["input_features_mask"],
                            return_dict=True,
                        )
                        ref_media_chunks.append(ref_out.pooler_output[ref_out.attention_mask])

                    clip_npz = tmp / f"e2e_{case_idx}_clip_{c_idx}.npz"
                    np.savez(clip_npz, input_features=feats.numpy(), input_features_mask=mask_i32.numpy())
                    audio_items.append(
                        {
                            "fn_name": tier_name,
                            "npz_path": str(clip_npz),
                            "valid_tokens": valid_tokens,
                        }
                    )
                    seq_ids += [boa_id] + [aud_tok_id] * valid_tokens + [eoa_id]

                padded_ids = seq_ids + [pad_id] * (seq_len - len(seq_ids))
                attn_mask = [1] * len(seq_ids) + [0] * (seq_len - len(seq_ids))
                input_ids_t = torch.tensor([padded_ids], dtype=torch.int32)
                attn_mask_t = torch.tensor([attn_mask], dtype=torch.int32)

                # Native PyTorch E2E reference
                with torch.no_grad():
                    ref_media = torch.cat(ref_media_chunks, dim=0)
                    aud_mask_1d = input_ids_t == aud_tok_id
                    llm_ids = torch.where(aud_mask_1d, pad_id, input_ids_t.long())
                    ref_embeds = pt_model.get_input_embeddings()(llm_ids)
                    ref_embeds = ref_embeds.masked_scatter(
                        aud_mask_1d.unsqueeze(-1).expand_as(ref_embeds), ref_media
                    )
                    ref_raw = pt_model(inputs_embeds=ref_embeds, attention_mask=attn_mask_t.long())
                    ref_emb = reference_pool_and_norm(ref_raw.last_hidden_state, attn_mask_t).numpy()

                bb_npz = tmp / f"e2e_{case_idx}_bb.npz"
                np.savez(bb_npz, input_ids=input_ids_t.numpy(), attention_mask=attn_mask_t.numpy())
                spec_json = tmp / f"e2e_{case_idx}_spec.json"
                out_json = tmp / f"e2e_{case_idx}_out.json"
                spec_json.write_text(
                    json.dumps(
                        {
                            "audio_items": audio_items,
                            "backbone_npz": str(bb_npz),
                            "backbone_fn": bb_fn,
                        }
                    )
                )

                info = _invoke_worker(
                    [
                        sys.executable,
                        "-m",
                        "audio.verify_coreml",
                        "--model",
                        str(args.model),
                        "--backbone",
                        str(args.backbone),
                        "--compute-units",
                        args.compute_units,
                        "--_worker",
                        "e2e",
                        "--_in",
                        str(spec_json),
                        "--_out",
                        str(out_json),
                    ]
                )
                cand_emb = np.load(info["embedding_path"])
                res = compare_embeddings(case_name, ref_emb, cand_emb)
                print(
                    f"  {res.format_line()}  "
                    f"aud={info['audio_ms']:.1f}ms  bb={info['backbone_ms']:.1f}ms  "
                    f"rss={info['peak_rss_gib']:.2f}GiB"
                )
                if res.cosine_similarity < 0.999:
                    all_passed = False

    if not all_passed:
        raise SystemExit("\nCore ML Audio verification FAILED.")
    print("\nAll Core ML Audio verification checks PASSED.")


if __name__ == "__main__":
    main()
