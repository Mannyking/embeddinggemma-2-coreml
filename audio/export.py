"""Export the EmbeddingGemma 2 Audio Encoder (305.6M) as an iOS 18 Multifunction Core ML package.

Each static duration tier (`a8`, `a16`, `a30`) is exported with fixed 48-frame-aligned
mel spectrogram shapes (`816`, `1632`, `3024`), then merged into a single `.mlpackage`
that shares one deduplicated set of FP16 weights.

Usage:
    uv run python -m audio.export
    uv run python -m audio.export --tiers a8,a16,a30 --precision fp16
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from audio.wrapper import AUDIO_TIERS, AudioWrapper
from common.checkpoint import DEFAULT_MODEL_ID, load_model
from common.precision import fp16_with_fp32_rmsnorm

DEFAULT_TIERS = ("a8", "a16", "a30")


def parse_tiers(raw: str) -> tuple[str, ...]:
    names = tuple(x.strip() for x in raw.split(",") if x.strip())
    if not names:
        raise ValueError(f"Invalid tier list: {raw!r}")
    for name in names:
        if name not in AUDIO_TIERS:
            raise ValueError(f"Unknown audio tier {name!r}; expected one of {tuple(AUDIO_TIERS)}.")
    # Preserve canonical ascending order without duplicates
    return tuple(dict.fromkeys(names))


def export_audio_multifunction(
    *,
    output_path: Path,
    tiers: tuple[str, ...] = DEFAULT_TIERS,
    precision: str = "fp16",
    model_id: str = DEFAULT_MODEL_ID,
) -> Path:
    """Export one fixed-shape function per duration tier and merge into one `.mlpackage`."""
    t0 = time.perf_counter()
    print(f"Loading audio encoder from local cache ({model_id})...")
    model = load_model(model_id, dtype=torch.float32, load_vision=False, load_audio=True, attn_implementation="eager")

    if precision == "fp16":
        compute_precision = fp16_with_fp32_rmsnorm()
    elif precision == "fp32":
        compute_precision = ct.precision.FLOAT32
    else:
        raise ValueError(f"Unsupported precision: {precision!r}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="eg2_audio_tiers_") as tmpdir:
        tmp = Path(tmpdir)
        tier_paths: list[tuple[str, Path]] = []

        for tier_name in tiers:
            t_tier = time.perf_counter()
            mel_frames = AUDIO_TIERS[tier_name]
            out_tokens = mel_frames // 4
            print(
                f"\n--- Converting static tier {tier_name} "
                f"({mel_frames} mel frames -> {out_tokens} tokens, {precision}, iOS 18) ---"
            )
            wrapper = AudioWrapper(model, mel_frames=mel_frames).eval()
            example_feats = torch.zeros((1, mel_frames, 128), dtype=torch.float32)
            example_mask = torch.ones((1, mel_frames), dtype=torch.int32)
            example_mask[:, mel_frames // 2 :] = 0

            with torch.no_grad():
                traced = torch.jit.trace(wrapper, (example_feats, example_mask))

            mlmodel = ct.convert(
                traced,
                convert_to="mlprogram",
                minimum_deployment_target=ct.target.iOS18,
                compute_precision=compute_precision,
                inputs=[
                    ct.TensorType(name="input_features", shape=(1, mel_frames, 128), dtype=np.float32),
                    ct.TensorType(name="input_features_mask", shape=(1, mel_frames), dtype=np.int32),
                ],
                outputs=[
                    ct.TensorType(name="audio_features", dtype=np.float32),
                ],
            )
            tier_pkg = tmp / f"audio_{tier_name}.mlpackage"
            mlmodel.save(str(tier_pkg))
            tier_paths.append((tier_name, tier_pkg))
            print(f"Finished {tier_name} in {time.perf_counter() - t_tier:.1f}s")

        if len(tier_paths) == 1:
            single_name, single_pkg = tier_paths[0]
            single_model = ct.models.MLModel(str(single_pkg), skip_model_load=True)
            single_model.short_description = (
                f"EmbeddingGemma 2 Audio Encoder (305.6M, {precision.upper()}, static {single_name})"
            )
            single_model.save(str(output_path))
        else:
            print(f"\nMerging {len(tier_paths)} functions into weight-sharing multifunction {output_path}...")
            desc = ct.utils.MultiFunctionDescriptor()
            for tier_name, pkg_path in tier_paths:
                desc.add_function(
                    str(pkg_path),
                    src_function_name="main",
                    target_function_name=tier_name,
                )
            desc.default_function_name = "a8" if "a8" in tiers else tiers[0]
            ct.utils.save_multifunction(desc, str(output_path))

    elapsed = time.perf_counter() - t0
    print(f"\nSaved multifunction package {output_path} (functions: {list(tiers)}) in {elapsed:.1f}s")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export EmbeddingGemma 2 Audio Encoder as an iOS 18 Multifunction Core ML package."
    )
    parser.add_argument(
        "--tiers",
        default=",".join(DEFAULT_TIERS),
        help="Comma-separated duration tiers (default: a8,a16,a30)",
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
        help="Output .mlpackage path (default: models/audio_<precision>.mlpackage)",
    )
    args = parser.parse_args()

    out = args.output or Path(f"models/audio_{args.precision}.mlpackage")
    export_audio_multifunction(
        output_path=out,
        tiers=parse_tiers(args.tiers),
        precision=args.precision,
    )


if __name__ == "__main__":
    main()
