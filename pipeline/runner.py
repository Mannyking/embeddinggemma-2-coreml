"""Unified Core ML runner for EmbeddingGemma 2 (Text + Vision + Video + Audio -> Backbone).

Usage (CLI):
    uv run python -m pipeline.runner --text "What is Core ML?" --prompt query
    uv run python -m pipeline.runner --text "Describe:" --image photo.jpg --audio clip.wav
    uv run python -m pipeline.runner --video clip.mp4 --video-include-audio --low-memory
"""

from __future__ import annotations

import argparse
import collections
import gc
import resource
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import coremltools as ct
import numpy as np
from PIL import Image

from common.checkpoint import DEFAULT_MODEL_ID
from pipeline.inputs import (
    AudioItem,
    ImageItem,
    MediaItem,
    TextItem,
    VideoItem,
    truncate_matryoshka,
)
from pipeline.preprocess import MultimodalPreprocessor, PreparedBatch

DEFAULT_BACKBONE_PATH = Path("models/backbone_fp16.mlmodelc")
DEFAULT_VISION_PATH = Path("models/vision_fp16.mlmodelc")
DEFAULT_AUDIO_PATH = Path("models/audio_fp16.mlmodelc")

ModalityKey = Literal["backbone", "vision", "audio"]


def _peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)


def _cu_enum(name: str) -> ct.ComputeUnit:
    mapping = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported compute_units={name!r}; expected one of {tuple(mapping)}.")
    return mapping[name]


def _load_coreml_model(model_path: Path, fn_name: str, compute_units: ct.ComputeUnit) -> Any:
    if not model_path.exists():
        raise FileNotFoundError(f"Core ML model not found: {model_path}")
    if model_path.suffix == ".mlmodelc":
        return ct.models.CompiledMLModel(str(model_path), function_name=fn_name, compute_units=compute_units)
    return ct.models.MLModel(str(model_path), function_name=fn_name, compute_units=compute_units)


@dataclass(frozen=True)
class EmbeddingResult:
    """Embedding output plus execution metadata and timings."""

    embedding: np.ndarray  # (D,) float32 L2-normalized vector
    backbone_fn: str
    real_tokens: int
    seq_len: int
    vision_tiers: tuple[str, ...]
    audio_tiers: tuple[str, ...]
    preprocess_ms: float
    vision_ms: float
    audio_ms: float
    backbone_ms: float
    total_ms: float
    peak_rss_gib: float


class EmbeddingPipeline:
    """End-to-end Core ML orchestrator for EmbeddingGemma 2 across Text, Image, Video, and Audio.

    Uses a bounded LRU cache of loaded `(modality, function_name)` handles so repeated
    calls stay warm while preventing unbounded Core ML / Metal memory accumulation.
    Pass `low_memory=True` (equivalent to `max_cached_models=1`) to keep only a single
    model function resident at a time (~5.3 GiB peak RSS ceiling).
    """

    def __init__(
        self,
        *,
        backbone_path: Path = DEFAULT_BACKBONE_PATH,
        vision_path: Path = DEFAULT_VISION_PATH,
        audio_path: Path = DEFAULT_AUDIO_PATH,
        compute_units: str = "ALL",
        max_cached_models: int = 3,
        low_memory: bool = False,
        model_id: str = DEFAULT_MODEL_ID,
        local_files_only: bool = True,
    ) -> None:
        if low_memory:
            max_cached_models = 1
        if max_cached_models <= 0:
            raise ValueError(f"max_cached_models must be >= 1, got {max_cached_models}.")

        self.paths: dict[ModalityKey, Path] = {
            "backbone": Path(backbone_path),
            "vision": Path(vision_path),
            "audio": Path(audio_path),
        }
        self.compute_units_name = compute_units
        self._compute_units = _cu_enum(compute_units)
        self.max_cached_models = int(max_cached_models)
        self.low_memory = bool(low_memory)

        self.preprocessor = MultimodalPreprocessor(model_id=model_id, local_files_only=local_files_only)
        self._cache: collections.OrderedDict[tuple[ModalityKey, str], Any] = collections.OrderedDict()

    @property
    def loaded_models(self) -> tuple[tuple[ModalityKey, str], ...]:
        """Currently resident `(modality, function_name)` handles in LRU order."""
        return tuple(self._cache.keys())

    def clear_cache(self) -> None:
        """Release all loaded Core ML model handles."""
        self._cache.clear()
        gc.collect()

    def _get_model(self, modality: ModalityKey, fn_name: str) -> Any:
        key: tuple[ModalityKey, str] = (modality, fn_name)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        while len(self._cache) >= self.max_cached_models:
            self._cache.popitem(last=False)
            gc.collect()

        model = _load_coreml_model(self.paths[modality], fn_name, self._compute_units)
        self._cache[key] = model
        return model

    def _run_prepared(self, prepared: PreparedBatch) -> tuple[np.ndarray, float, float, float]:
        vision_outputs: dict[int, np.ndarray] = {}
        t_vis = time.perf_counter()
        if prepared.vision_requests:
            # Group by tier so each function is loaded at most once per call
            by_tier: dict[str, list[int]] = {}
            for idx, req in enumerate(prepared.vision_requests):
                by_tier.setdefault(req.fn_name, []).append(idx)
            for fn_name, indices in by_tier.items():
                vis_model = self._get_model("vision", fn_name)
                for idx in indices:
                    req = prepared.vision_requests[idx]
                    out = vis_model.predict(
                        {
                            "pixel_values": req.pixel_values,
                            "image_position_ids": req.image_position_ids,
                        }
                    )
                    vision_outputs[idx] = np.asarray(out["image_features"], dtype=np.float32)[
                        0, : req.valid_tokens, :
                    ]
        vision_ms = (time.perf_counter() - t_vis) * 1000.0

        audio_outputs: dict[int, np.ndarray] = {}
        t_aud = time.perf_counter()
        if prepared.audio_requests:
            by_tier = {}
            for idx, req in enumerate(prepared.audio_requests):
                by_tier.setdefault(req.fn_name, []).append(idx)
            for fn_name, indices in by_tier.items():
                aud_model = self._get_model("audio", fn_name)
                for idx in indices:
                    req = prepared.audio_requests[idx]
                    out = aud_model.predict(
                        {
                            "input_features": req.input_features,
                            "input_features_mask": req.input_features_mask,
                        }
                    )
                    audio_outputs[idx] = np.asarray(out["audio_features"], dtype=np.float32)[
                        0, : req.valid_tokens, :
                    ]
        audio_ms = (time.perf_counter() - t_aud) * 1000.0

        hidden_size = self.preprocessor.tokens.hidden_size
        media_buf = np.zeros((1, prepared.seq_len, hidden_size), dtype=np.float32)
        if prepared.media_order:
            ordered_chunks = [
                vision_outputs[idx] if kind == "vision" else audio_outputs[idx]
                for kind, idx in prepared.media_order
            ]
            stacked = np.concatenate(ordered_chunks, axis=0)
            media_buf[0, : stacked.shape[0], :] = stacked

        t_bb = time.perf_counter()
        bb_model = self._get_model("backbone", prepared.backbone_fn)
        bb_out = bb_model.predict(
            {
                "input_ids": prepared.input_ids,
                "attention_mask": prepared.attention_mask,
                "media_features": media_buf,
            }
        )
        backbone_ms = (time.perf_counter() - t_bb) * 1000.0

        emb = np.asarray(bb_out["embedding"], dtype=np.float32).reshape(-1)
        return emb, vision_ms, audio_ms, backbone_ms

    def embed_with_metadata(
        self,
        items: MediaItem | Sequence[MediaItem],
        *,
        prompt: str | None = None,
        truncate_dim: int | None = None,
        backbone_tier: int | None = None,
    ) -> EmbeddingResult:
        """Run the full multimodal pipeline and return the embedding with timings and metadata."""
        t_total = time.perf_counter()
        t_pre = time.perf_counter()
        prepared = self.preprocessor.prepare(items, prompt=prompt, backbone_tier=backbone_tier)
        preprocess_ms = (time.perf_counter() - t_pre) * 1000.0

        emb, vision_ms, audio_ms, backbone_ms = self._run_prepared(prepared)
        if truncate_dim is not None:
            emb = truncate_matryoshka(emb, truncate_dim)

        total_ms = (time.perf_counter() - t_total) * 1000.0
        return EmbeddingResult(
            embedding=emb,
            backbone_fn=prepared.backbone_fn,
            real_tokens=prepared.real_tokens,
            seq_len=prepared.seq_len,
            vision_tiers=tuple(req.fn_name for req in prepared.vision_requests),
            audio_tiers=tuple(req.fn_name for req in prepared.audio_requests),
            preprocess_ms=preprocess_ms,
            vision_ms=vision_ms,
            audio_ms=audio_ms,
            backbone_ms=backbone_ms,
            total_ms=total_ms,
            peak_rss_gib=_peak_rss_gib(),
        )

    def embed(
        self,
        items: MediaItem | Sequence[MediaItem],
        *,
        prompt: str | None = None,
        truncate_dim: int | None = None,
        backbone_tier: int | None = None,
    ) -> np.ndarray:
        """Embed an ordered sequence of text, image, video, and/or audio items into a 1D float32 vector."""
        return self.embed_with_metadata(
            items,
            prompt=prompt,
            truncate_dim=truncate_dim,
            backbone_tier=backbone_tier,
        ).embedding

    def embed_text(
        self, text: str, *, prompt: str | None = None, truncate_dim: int | None = None
    ) -> np.ndarray:
        return self.embed(TextItem(text), prompt=prompt, truncate_dim=truncate_dim)

    def embed_image(
        self,
        source: Image.Image | str | Path,
        *,
        budget: int = 280,
        prompt: str | None = None,
        truncate_dim: int | None = None,
    ) -> np.ndarray:
        return self.embed(ImageItem(source, budget=budget), prompt=prompt, truncate_dim=truncate_dim)

    def embed_video(
        self,
        source: str | Path | Sequence[Image.Image | str | Path],
        *,
        budget: int = 140,
        fps: float | None = 1.0,
        max_frames: int = 32,
        include_audio: bool = False,
        max_audio_seconds: float | None = None,
        prompt: str | None = None,
        truncate_dim: int | None = None,
    ) -> np.ndarray:
        return self.embed(
            VideoItem(
                source,
                budget=budget,
                fps=fps,
                max_frames=max_frames,
                include_audio=include_audio,
                max_audio_seconds=max_audio_seconds,
            ),
            prompt=prompt,
            truncate_dim=truncate_dim,
        )

    def embed_audio(
        self,
        source: np.ndarray | str | Path,
        *,
        sample_rate: int = 16000,
        max_audio_seconds: float | None = None,
        prompt: str | None = None,
        truncate_dim: int | None = None,
    ) -> np.ndarray:
        return self.embed(
            AudioItem(source, sample_rate=sample_rate, max_audio_seconds=max_audio_seconds),
            prompt=prompt,
            truncate_dim=truncate_dim,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the unified EmbeddingGemma 2 Core ML pipeline on text, images, video, and audio."
    )
    parser.add_argument("--text", action="append", default=[], help="Text segment (repeatable)")
    parser.add_argument("--image", action="append", default=[], help="Image file path (repeatable)")
    parser.add_argument("--image-budget", type=int, choices=(70, 140, 280), default=280)
    parser.add_argument("--video", action="append", default=[], help="Video file path (repeatable)")
    parser.add_argument("--video-budget", type=int, choices=(70, 140, 280), default=140)
    parser.add_argument("--video-fps", type=float, default=1.0)
    parser.add_argument("--video-max-frames", type=int, default=32)
    parser.add_argument("--video-include-audio", action="store_true")
    parser.add_argument("--audio", action="append", default=[], help="Audio file path (repeatable)")
    parser.add_argument(
        "--max-audio-seconds",
        type=float,
        default=None,
        help="Optional cap on decoded audio duration in seconds (applies to --audio and --video-include-audio)",
    )
    parser.add_argument("--prompt", default=None, help="Task prompt name (e.g. query, document) or raw prefix")
    parser.add_argument("--truncate-dim", type=int, default=None, help="Matryoshka dimension (e.g. 512, 256, 128)")
    parser.add_argument("--backbone", type=Path, default=DEFAULT_BACKBONE_PATH)
    parser.add_argument("--vision", type=Path, default=DEFAULT_VISION_PATH)
    parser.add_argument("--audio-model", type=Path, default=DEFAULT_AUDIO_PATH)
    parser.add_argument("--compute-units", choices=("ALL", "CPU_AND_GPU", "CPU_AND_NE", "CPU_ONLY"), default="ALL")
    parser.add_argument("--max-cached-models", type=int, default=3)
    parser.add_argument("--low-memory", action="store_true", help="Keep only 1 model tier loaded at a time")
    parser.add_argument("--save-npy", type=Path, default=None, help="Optional path to save the embedding .npy")
    args = parser.parse_args()

    items: list[MediaItem] = []
    for t in args.text:
        items.append(TextItem(t))
    for img_path in args.image:
        items.append(ImageItem(img_path, budget=args.image_budget))
    for vid_path in args.video:
        items.append(
            VideoItem(
                vid_path,
                budget=args.video_budget,
                fps=args.video_fps,
                max_frames=args.video_max_frames,
                include_audio=args.video_include_audio,
                max_audio_seconds=args.max_audio_seconds,
            )
        )
    for aud_path in args.audio:
        items.append(AudioItem(aud_path, max_audio_seconds=args.max_audio_seconds))

    if not items:
        parser.error("Provide at least one of --text, --image, --video, or --audio.")

    pipe = EmbeddingPipeline(
        backbone_path=args.backbone,
        vision_path=args.vision,
        audio_path=args.audio_model,
        compute_units=args.compute_units,
        max_cached_models=args.max_cached_models,
        low_memory=args.low_memory,
    )
    res = pipe.embed_with_metadata(items, prompt=args.prompt, truncate_dim=args.truncate_dim)

    norm = float(np.linalg.norm(res.embedding))
    print(f"Embedding shape : {res.embedding.shape}  L2 norm={norm:.6f}")
    print(f"Backbone tier   : {res.backbone_fn} ({res.real_tokens} / {res.seq_len} tokens)")
    if res.vision_tiers:
        print(f"Vision calls    : {list(res.vision_tiers)}")
    if res.audio_tiers:
        print(f"Audio calls     : {list(res.audio_tiers)}")
    print(
        f"Timings         : pre={res.preprocess_ms:.1f}ms  vis={res.vision_ms:.1f}ms  "
        f"aud={res.audio_ms:.1f}ms  bb={res.backbone_ms:.1f}ms  total={res.total_ms:.1f}ms  "
        f"rss={res.peak_rss_gib:.2f}GiB"
    )
    print(f"First 8 dims    : {np.round(res.embedding[:8], 5).tolist()}")
    if args.save_npy is not None:
        args.save_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_npy, res.embedding)
        print(f"Saved embedding to {args.save_npy}")


if __name__ == "__main__":
    main()
