"""Unified Core ML multimodal embedding pipeline for EmbeddingGemma 2."""

from pipeline.inputs import (
    TASK_PROMPTS,
    AudioItem,
    ImageItem,
    MediaItem,
    TextItem,
    VideoItem,
    resolve_prompt,
    truncate_matryoshka,
)
from pipeline.preprocess import MultimodalPreprocessor, PreparedBatch
from pipeline.runner import EmbeddingPipeline, EmbeddingResult

__all__ = [
    "AudioItem",
    "EmbeddingPipeline",
    "EmbeddingResult",
    "ImageItem",
    "MediaItem",
    "MultimodalPreprocessor",
    "PreparedBatch",
    "TASK_PROMPTS",
    "TextItem",
    "VideoItem",
    "resolve_prompt",
    "truncate_matryoshka",
]
