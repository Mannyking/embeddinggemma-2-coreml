"""Verify Core ML Multifunction Vision Encoder parity, latency, isolated RSS, MLComputePlan, and E2E handoff.

Each tier is benchmarked in its own fresh Core ML-only subprocess (no PyTorch loaded in
the Core ML process) so `ru_maxrss` reflects the true standalone memory footprint.

Usage:
    uv run python -m vision.verify_coreml --model models/vision_fp16.mlmodelc
    uv run python -m vision.verify_coreml --model models/vision_fp16.mlmodelc --backbone models/backbone_fp16.mlmodelc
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
from transformers import AutoImageProcessor

from backbone.verify_pytorch import reference_pool_and_norm
from common.checkpoint import load_model, load_tokenizer, resolve_checkpoint
from common.parity import compare_embeddings
from vision.verify_pytorch import make_synthetic_image

DEFAULT_TIERS = (70, 140, 280)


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


def _run_vision_worker(
    model_path: Path, fn_name: str, compute_units: str, inputs_npz: Path, out_json: Path
) -> None:
    """Isolated Core ML-only worker: loads one vision tier, runs warmup + timed predict, records RSS."""
    data = np.load(inputs_npz)
    inputs = {
        "pixel_values": data["pixel_values"],
        "image_position_ids": data["image_position_ids"],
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
    np.save(out_path, out["image_features"])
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
    vision_path: Path,
    backbone_path: Path,
    compute_units: str,
    spec_json: Path,
    out_json: Path,
) -> None:
    """Isolated Core ML-only worker: runs Vision (.mlmodelc) -> Backbone (.mlmodelc) end-to-end."""
    spec = json.loads(spec_json.read_text())
    loaded_vision: dict[str, object] = {}
    media_chunks: list[np.ndarray] = []

    t0 = time.perf_counter()
    for item in spec["vision_items"]:
        fn = item["fn_name"]
        if fn not in loaded_vision:
            loaded_vision[fn] = _load_coreml(vision_path, fn, compute_units)
        data = np.load(item["npz_path"])
        out = loaded_vision[fn].predict(
            {
                "pixel_values": data["pixel_values"],
                "image_position_ids": data["image_position_ids"],
            }
        )
        valid_tokens = int(item["valid_tokens"])
        media_chunks.append(out["image_features"][0, :valid_tokens, :])

    vision_ms = (time.perf_counter() - t0) * 1000.0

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
                "vision_ms": vision_ms,
                "backbone_ms": backbone_ms,
                "peak_rss_gib": peak_rss,
                "embedding_path": str(emb_path),
            }
        )
    )


def _inspect_compute_plan(model_path: Path, compute_units: str = "ALL") -> None:
    """Inspect MLComputePlan device placement across ops in the compiled Vision model."""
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
    parser = argparse.ArgumentParser(description="Verify Core ML Vision Encoder parity, RSS, and MLComputePlan.")
    parser.add_argument("--model", type=Path, default=Path("models/vision_fp16.mlmodelc"))
    parser.add_argument("--backbone", type=Path, default=Path("models/backbone_fp16.mlmodelc"))
    parser.add_argument("--tiers", default="70,140,280")
    parser.add_argument("--compute-units", default="ALL", choices=("ALL", "CPU_AND_GPU", "CPU_AND_NE", "CPU_ONLY"))
    parser.add_argument("--compare-cu", action="store_true", help="Also compare ALL vs CPU_AND_GPU vs CPU_AND_NE on v280")
    parser.add_argument("--skip-e2e", action="store_true", help="Skip Vision -> Backbone E2E checks")
    # Internal worker flags
    parser.add_argument("--_worker", choices=("vision", "e2e"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_fn", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_in", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_out", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker == "vision":
        _run_vision_worker(args.model, args._fn, args.compute_units, args._in, args._out)
        return
    if args._worker == "e2e":
        _run_e2e_worker(args.model, args.backbone, args.compute_units, args._in, args._out)
        return

    tiers = tuple(sorted(int(x.strip()) for x in args.tiers.split(",") if x.strip()))
    ckpt = resolve_checkpoint()
    image_processor = AutoImageProcessor.from_pretrained(ckpt, local_files_only=True)
    tokenizer = load_tokenizer()

    print("Loading PyTorch F32 reference model (backbone + vision)...")
    pt_model = load_model(dtype=torch.float32, load_vision=True, load_audio=False, attn_implementation="eager")

    all_passed = True

    with tempfile.TemporaryDirectory(prefix="eg2_vision_verify_") as tmpdir:
        tmp = Path(tmpdir)

        print(f"\n=== 1. Standalone Core ML Vision Parity & Isolated RSS ({args.model.name}, {args.compute_units}) ===")
        standalone_cases = [
            (70, (512, 512), 101),
            (140, (512, 512), 201),
            (140, (200, 600), 202),
            (280, (512, 512), 301),
            (280, (800, 300), 302),
        ]

        for idx, (budget, (w, h), seed) in enumerate(standalone_cases):
            if budget not in tiers:
                continue
            img = make_synthetic_image(w, h, seed)
            proc = image_processor(images=img, max_soft_tokens=budget, return_tensors="pt")
            pv = proc["pixel_values"]
            pos = proc["image_position_ids"]
            valid_tokens = int((pos != -1).all(dim=-1).sum().item()) // 9

            with torch.no_grad():
                ref = pt_model.get_image_features(pixel_values=pv, image_position_ids=pos).pooler_output[0].numpy()

            in_npz = tmp / f"vis_{idx}.npz"
            out_json = tmp / f"vis_{idx}.json"
            np.savez(
                in_npz,
                pixel_values=pv.numpy().astype(np.float32),
                image_position_ids=pos.numpy().astype(np.int32),
            )
            res_meta = _invoke_worker(
                [
                    sys.executable,
                    "-m",
                    "vision.verify_coreml",
                    "--_worker",
                    "vision",
                    "--model",
                    str(args.model),
                    "--_fn",
                    f"v{budget}",
                    "--compute-units",
                    args.compute_units,
                    "--_in",
                    str(in_npz),
                    "--_out",
                    str(out_json),
                ]
            )
            cand_full = np.load(res_meta["features_path"])
            cand = cand_full[0, :valid_tokens, :]
            pad_max = float(np.abs(cand_full[0, valid_tokens:, :]).max()) if valid_tokens < budget else 0.0
            parity = compare_embeddings(f"v{budget}_{w}x{h} (toks={valid_tokens})", ref, cand)
            print(
                f"  {parity.format_line()}  pad_max={pad_max:.2e}  "
                f"load={res_meta['load_s']:.2f}s  lat={res_meta['latency_ms']:.1f}ms  "
                f"rss={res_meta['peak_rss_gib']:.2f}GiB"
            )
            if parity.cosine_similarity < 0.999:
                all_passed = False

        if args.compare_cu and 280 in tiers:
            print(f"\n=== 2. Compute Unit Comparison on v280 (512x512) ===")
            img = make_synthetic_image(512, 512, 301)
            proc = image_processor(images=img, max_soft_tokens=280, return_tensors="pt")
            pv, pos = proc["pixel_values"], proc["image_position_ids"]
            valid_tokens = int((pos != -1).all(dim=-1).sum().item()) // 9
            with torch.no_grad():
                ref = pt_model.get_image_features(pixel_values=pv, image_position_ids=pos).pooler_output[0].numpy()

            in_npz = tmp / "cu_v280.npz"
            np.savez(
                in_npz,
                pixel_values=pv.numpy().astype(np.float32),
                image_position_ids=pos.numpy().astype(np.int32),
            )
            for cu in ("ALL", "CPU_AND_GPU", "CPU_AND_NE"):
                out_json = tmp / f"cu_{cu}.json"
                try:
                    res_meta = _invoke_worker(
                        [
                            sys.executable,
                            "-m",
                            "vision.verify_coreml",
                            "--_worker",
                            "vision",
                            "--model",
                            str(args.model),
                            "--_fn",
                            "v280",
                            "--compute-units",
                            cu,
                            "--_in",
                            str(in_npz),
                            "--_out",
                            str(out_json),
                        ]
                    )
                    cand = np.load(res_meta["features_path"])[0, :valid_tokens, :]
                    parity = compare_embeddings(f"v280 [{cu:11s}]", ref, cand)
                    print(
                        f"  {parity.format_line()}  load={res_meta['load_s']:.2f}s  "
                        f"lat={res_meta['latency_ms']:.1f}ms  rss={res_meta['peak_rss_gib']:.2f}GiB"
                    )
                except RuntimeError as exc:
                    print(f"  v280 [{cu:11s}]: FAILED ({exc.args[0].splitlines()[-1]})")

        if not args.skip_e2e and args.backbone.exists():
            print(f"\n=== 3. End-to-End Core ML Vision -> Backbone Parity ({args.compute_units}) ===")
            cfg = pt_model.config
            pad_id = cfg.text_config.pad_token_id
            boi_id, eoi_id = cfg.boi_token_id, cfg.eoi_token_id
            img_tok_id, vid_tok_id = cfg.image_token_id, cfg.video_token_id

            e2e_scenarios = [
                (
                    "single_image_v280_s512",
                    "s512",
                    512,
                    img_tok_id,
                    [(280, (512, 512), 501)],
                ),
                (
                    "multi_image_v280_v140_s512",
                    "s512",
                    512,
                    img_tok_id,
                    [(280, (512, 512), 502), (140, (800, 300), 503)],
                ),
                (
                    "video_4frames_v140_s2048",
                    "s2048",
                    2048,
                    vid_tok_id,
                    [(140, (640, 360), 600 + f) for f in range(4)],
                ),
            ]

            for s_idx, (name, bb_fn, seq_len, media_tok_id, items) in enumerate(e2e_scenarios):
                prefix = tokenizer(f"task: search result | query: Describe {name}: ", add_special_tokens=True)[
                    "input_ids"
                ]
                sep = tokenizer(" ", add_special_tokens=False)["input_ids"]
                seq_ids = list(prefix)
                vision_items_spec = []
                ref_media_list = []

                for i_idx, (budget, (w, h), seed) in enumerate(items):
                    img = make_synthetic_image(w, h, seed)
                    proc = image_processor(images=img, max_soft_tokens=budget, return_tensors="pt")
                    pv, pos = proc["pixel_values"], proc["image_position_ids"]
                    valid_tokens = int((pos != -1).all(dim=-1).sum().item()) // 9
                    with torch.no_grad():
                        ref_f = pt_model.get_image_features(
                            pixel_values=pv, image_position_ids=pos
                        ).pooler_output[0]
                    ref_media_list.append(ref_f)

                    if i_idx > 0:
                        seq_ids.extend(sep)
                    seq_ids.extend([boi_id] + [media_tok_id] * valid_tokens + [eoi_id])

                    npz_path = tmp / f"e2e_{s_idx}_v{i_idx}.npz"
                    np.savez(
                        npz_path,
                        pixel_values=pv.numpy().astype(np.float32),
                        image_position_ids=pos.numpy().astype(np.int32),
                    )
                    vision_items_spec.append(
                        {"fn_name": f"v{budget}", "npz_path": str(npz_path), "valid_tokens": valid_tokens}
                    )

                assert len(seq_ids) <= seq_len
                padded_ids = seq_ids + [pad_id] * (seq_len - len(seq_ids))
                attn_mask = [1] * len(seq_ids) + [0] * (seq_len - len(seq_ids))

                input_ids_t = torch.tensor([padded_ids], dtype=torch.int32)
                attn_mask_t = torch.tensor([attn_mask], dtype=torch.int32)

                with torch.no_grad():
                    ref_media = torch.cat(ref_media_list, dim=0)
                    mm_mask_1d = input_ids_t == media_tok_id
                    llm_ids = torch.where(mm_mask_1d, pad_id, input_ids_t.long())
                    ref_embeds = pt_model.get_input_embeddings()(llm_ids)
                    ref_embeds = ref_embeds.masked_scatter(
                        mm_mask_1d.unsqueeze(-1).expand_as(ref_embeds), ref_media
                    )
                    ref_raw = pt_model(inputs_embeds=ref_embeds, attention_mask=attn_mask_t.long())
                    ref_emb = reference_pool_and_norm(ref_raw.last_hidden_state, attn_mask_t).numpy()

                bb_npz = tmp / f"e2e_{s_idx}_bb.npz"
                np.savez(
                    bb_npz,
                    input_ids=input_ids_t.numpy().astype(np.int32),
                    attention_mask=attn_mask_t.numpy().astype(np.int32),
                )
                spec_json = tmp / f"e2e_{s_idx}_spec.json"
                out_json = tmp / f"e2e_{s_idx}_out.json"
                spec_json.write_text(
                    json.dumps(
                        {
                            "vision_items": vision_items_spec,
                            "backbone_npz": str(bb_npz),
                            "backbone_fn": bb_fn,
                        }
                    )
                )
                e2e_meta = _invoke_worker(
                    [
                        sys.executable,
                        "-m",
                        "vision.verify_coreml",
                        "--_worker",
                        "e2e",
                        "--model",
                        str(args.model),
                        "--backbone",
                        str(args.backbone),
                        "--compute-units",
                        args.compute_units,
                        "--_in",
                        str(spec_json),
                        "--_out",
                        str(out_json),
                    ]
                )
                cand_emb = np.load(e2e_meta["embedding_path"])
                parity = compare_embeddings(name, ref_emb, cand_emb)
                print(
                    f"  {parity.format_line()}  vis={e2e_meta['vision_ms']:.1f}ms  "
                    f"bb={e2e_meta['backbone_ms']:.1f}ms  rss={e2e_meta['peak_rss_gib']:.2f}GiB"
                )
                if parity.cosine_similarity < 0.999:
                    all_passed = False

    _inspect_compute_plan(args.model, args.compute_units)

    if not all_passed:
        raise SystemExit("Core ML Vision verification FAILED.")
    print("\nAll Core ML Vision verification checks PASSED.")


if __name__ == "__main__":
    main()
