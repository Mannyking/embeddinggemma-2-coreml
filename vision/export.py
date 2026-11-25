"""Export the EmbeddingGemma 2 Vision Encoder (170M) as an iOS 18 Multifunction Core ML package.

Each static soft-token tier (`v70`, `v140`, `v280`) is exported with fixed patch shapes
(`630`, `1260`, `2520`) and no Core ML loops, then merged into a single `.mlpackage`
that shares one deduplicated set of weights.

Usage:
    uv run python -m vision.export
    uv run python -m vision.export --tiers 70,140,280 --precision fp16
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from common.checkpoint import DEFAULT_MODEL_ID, load_model
from common.precision import fp16_with_fp32_rmsnorm
from vision.wrapper import VisionWrapper

DEFAULT_TIERS = (70, 140, 280)


def parse_tiers(raw: str) -> tuple[int, ...]:
    values = tuple(sorted({int(x.strip()) for x in raw.split(",") if x.strip()}))
    if not values or any(v <= 0 for v in values):
        raise ValueError(f"Invalid tier list: {raw!r}")
    return values


def _make_example_position_ids(num_patches: int) -> torch.Tensor:
    """Build a valid example `(1, num_patches, 2)` grid with both valid and (-1, -1) pad slots."""
    pos = torch.full((1, num_patches, 2), -1, dtype=torch.int32)
    # Fill one 3x3 valid patch block at (0..2, 0..2) so kernel_idxs stay strictly in-bounds
    for idx in range(9):
        pos[0, idx, 0] = idx % 3
        pos[0, idx, 1] = idx // 3
    return pos


def export_vision_multifunction(
    *,
    output_path: Path,
    tiers: tuple[int, ...] = DEFAULT_TIERS,
    precision: str = "fp16",
    model_id: str = DEFAULT_MODEL_ID,
) -> Path:
    """Export one fixed-shape function per soft-token tier and merge into one `.mlpackage`."""
    t0 = time.perf_counter()
    print(f"Loading vision encoder from local cache ({model_id})...")
    model = load_model(model_id, dtype=torch.float32, load_vision=True, load_audio=False, attn_implementation="eager")

    vcfg = model.config.vision_config
    patch_dim = int(vcfg.patch_size) * int(vcfg.patch_size) * 3  # 16 * 16 * 3 = 768
    pool_sq = int(vcfg.pooling_kernel_size) ** 2  # 9

    if precision == "fp16":
        compute_precision = fp16_with_fp32_rmsnorm()
    elif precision == "fp32":
        compute_precision = ct.precision.FLOAT32
    else:
        raise ValueError(f"Unsupported precision: {precision!r}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="eg2_vision_tiers_") as tmpdir:
        tmp = Path(tmpdir)
        tier_paths: list[tuple[int, Path]] = []

        for tier in tiers:
            t_tier = time.perf_counter()
            num_patches = tier * pool_sq
            print(f"\n--- Converting static tier v{tier} ({num_patches} patches, {precision}, iOS 18) ---")
            wrapper = VisionWrapper(model, output_length=tier).eval()
            example_pv = torch.full((1, num_patches, patch_dim), 0.5, dtype=torch.float32)
            example_pos = _make_example_position_ids(num_patches)

            with torch.no_grad():
                traced = torch.jit.trace(wrapper, (example_pv, example_pos))

            mlmodel = ct.convert(
                traced,
                convert_to="mlprogram",
                minimum_deployment_target=ct.target.iOS18,
                compute_precision=compute_precision,
                inputs=[
                    ct.TensorType(name="pixel_values", shape=(1, num_patches, patch_dim), dtype=np.float32),
                    ct.TensorType(name="image_position_ids", shape=(1, num_patches, 2), dtype=np.int32),
                ],
                outputs=[
                    ct.TensorType(name="image_features", dtype=np.float32),
                ],
            )
            tier_pkg = tmp / f"vision_v{tier}.mlpackage"
            mlmodel.save(str(tier_pkg))
            tier_paths.append((tier, tier_pkg))
            print(f"Finished v{tier} in {time.perf_counter() - t_tier:.1f}s")

        if len(tier_paths) == 1:
            single_pkg = tier_paths[0][1]
            single_model = ct.models.MLModel(str(single_pkg), skip_model_load=True)
            single_model.short_description = (
                f"EmbeddingGemma 2 Vision Encoder (170M, {precision.upper()}, static v{tiers[0]})"
            )
            single_model.save(str(output_path))
        else:
            print(f"\nMerging {len(tier_paths)} functions into weight-sharing multifunction {output_path}...")
            desc = ct.utils.MultiFunctionDescriptor()
            for tier, pkg_path in tier_paths:
                desc.add_function(
                    str(pkg_path),
                    src_function_name="main",
                    target_function_name=f"v{tier}",
                )
            desc.default_function_name = f"v{280 if 280 in tiers else tiers[-1]}"
            ct.utils.save_multifunction(desc, str(output_path))

    elapsed = time.perf_counter() - t0
    print(f"\nSaved multifunction package {output_path} (functions: {[f'v{t}' for t in tiers]}) in {elapsed:.1f}s")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export EmbeddingGemma 2 Vision Encoder as an iOS 18 Multifunction Core ML package."
    )
    parser.add_argument(
        "--tiers",
        default=",".join(str(t) for t in DEFAULT_TIERS),
        help="Comma-separated soft-token tiers (default: 70,140,280)",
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
        help="Output .mlpackage path (default: models/vision_<precision>.mlpackage)",
    )
    args = parser.parse_args()

    out = args.output or Path(f"models/vision_{args.precision}.mlpackage")
    export_vision_multifunction(
        output_path=out,
        tiers=parse_tiers(args.tiers),
        precision=args.precision,
    )


if __name__ == "__main__":
    main()
