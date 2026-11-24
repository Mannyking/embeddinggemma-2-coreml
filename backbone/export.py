"""Export the EmbeddingGemma 2 Shared Backbone (270M) as an iOS 18 Multifunction Core ML package.

Each static sequence tier (e.g. `s128`, `s512`, `s2048`) is exported with fixed shapes
so Core ML can compile it for the Apple Neural Engine without CPU fallback, then merged
into a single `.mlpackage` that shares one deduplicated set of weights.

Usage:
    uv run python -m backbone.export
    uv run python -m backbone.export --tiers 128,512,2048 --precision fp16
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from backbone.wrapper import BackboneWrapper
from common.checkpoint import DEFAULT_MODEL_ID, load_model
from common.precision import fp16_with_fp32_rmsnorm

DEFAULT_TIERS = (128, 512, 2048, 4096, 8192)


def parse_tiers(raw: str) -> tuple[int, ...]:
    values = tuple(sorted({int(x.strip()) for x in raw.split(",") if x.strip()}))
    if not values or any(v <= 0 for v in values):
        raise ValueError(f"Invalid tier list: {raw!r}")
    return values


def export_backbone_multifunction(
    *,
    output_path: Path,
    tiers: tuple[int, ...] = DEFAULT_TIERS,
    precision: str = "fp16",
    model_id: str = DEFAULT_MODEL_ID,
) -> Path:
    """Export one fixed-shape function per tier and merge into one weight-sharing `.mlpackage`."""
    t0 = time.perf_counter()
    print(f"Loading text backbone from local cache ({model_id})...")
    model = load_model(model_id, dtype=torch.float32, load_vision=False, load_audio=False, attn_implementation="eager")
    wrapper = BackboneWrapper(model).eval()
    hidden_size = model.config.text_config.hidden_size

    if precision == "fp16":
        compute_precision = fp16_with_fp32_rmsnorm()
    elif precision == "fp32":
        compute_precision = ct.precision.FLOAT32
    else:
        raise ValueError(f"Unsupported precision: {precision!r}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="eg2_backbone_tiers_") as tmpdir:
        tmp = Path(tmpdir)
        tier_paths: list[tuple[int, Path]] = []

        for tier in tiers:
            t_tier = time.perf_counter()
            print(f"\n--- Converting static tier s{tier} ({precision}, iOS 18) ---")
            example_ids = torch.zeros((1, tier), dtype=torch.int32)
            example_mask = torch.ones((1, tier), dtype=torch.int32)
            example_media = torch.zeros((1, tier, hidden_size), dtype=torch.float32)

            with torch.no_grad():
                traced = torch.jit.trace(wrapper, (example_ids, example_mask, example_media))

            mlmodel = ct.convert(
                traced,
                convert_to="mlprogram",
                minimum_deployment_target=ct.target.iOS18,
                compute_precision=compute_precision,
                inputs=[
                    ct.TensorType(name="input_ids", shape=(1, tier), dtype=np.int32),
                    ct.TensorType(name="attention_mask", shape=(1, tier), dtype=np.int32),
                    ct.TensorType(name="media_features", shape=(1, tier, hidden_size), dtype=np.float32),
                ],
                outputs=[
                    ct.TensorType(name="embedding", dtype=np.float32),
                ],
            )
            tier_pkg = tmp / f"backbone_s{tier}.mlpackage"
            mlmodel.save(str(tier_pkg))
            tier_paths.append((tier, tier_pkg))
            print(f"Finished s{tier} in {time.perf_counter() - t_tier:.1f}s")

        if len(tier_paths) == 1:
            # Single-tier export: save directly
            single_pkg = tier_paths[0][1]
            single_model = ct.models.MLModel(str(single_pkg), skip_model_load=True)
            single_model.short_description = (
                f"EmbeddingGemma 2 Shared Backbone (270M, {precision.upper()}, static s{tiers[0]})"
            )
            single_model.save(str(output_path))
        else:
            print(f"\nMerging {len(tier_paths)} functions into weight-sharing multifunction {output_path}...")
            desc = ct.utils.MultiFunctionDescriptor()
            for tier, pkg_path in tier_paths:
                desc.add_function(
                    str(pkg_path),
                    src_function_name="main",
                    target_function_name=f"s{tier}",
                )
            desc.default_function_name = f"s{tiers[0]}"
            ct.utils.save_multifunction(desc, str(output_path))

    elapsed = time.perf_counter() - t0
    print(f"\nSaved multifunction package {output_path} (functions: {[f's{t}' for t in tiers]}) in {elapsed:.1f}s")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export EmbeddingGemma 2 Shared Backbone as an iOS 18 Multifunction Core ML package."
    )
    parser.add_argument(
        "--tiers",
        default=",".join(str(t) for t in DEFAULT_TIERS),
        help="Comma-separated static sequence length tiers (default: 128,512,2048,4096,8192)",
    )
    parser.add_argument(
        "--precision",
        choices=("fp16", "fp32"),
        default="fp16",
        help="Core ML compute precision (default: fp16 with FP32 RMSNorm)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .mlpackage path (default: models/backbone_<precision>.mlpackage)",
    )
    args = parser.parse_args()

    out = args.output or Path(f"models/backbone_{args.precision}.mlpackage")
    export_backbone_multifunction(
        output_path=out,
        tiers=parse_tiers(args.tiers),
        precision=args.precision,
    )


if __name__ == "__main__":
    main()
