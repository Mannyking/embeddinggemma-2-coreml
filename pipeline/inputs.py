"""Typed multimodal input items, official task prompts, and Matryoshka helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

# Official task prefixes from google/embeddinggemma-2 `config_sentence_transformers.json`
TASK_PROMPTS: dict[str, str] = {
    "BitextMining": "task: search result | query: ",
    "Classification": "task: classification | query: ",
    "Clustering": "task: clustering | query: ",
    "CodeRetrieval": "task: code retrieval | query: ",
    "Document": "title: none | text: ",
    "FactChecking": "task: fact checking | query: ",
    "InstructionRetrieval": "task: code retrieval | query: ",
    "MultilabelClassification": "task: classification | query: ",
    "PairClassification": "task: sentence similarity | query: ",
    "QuestionAnswering": "task: question answering | query: ",
    "Reranking": "task: search result | query: ",
    "Retrieval": "task: search result | query: ",
    "Retrieval-document": "title: none | text: ",
    "Retrieval-query": "task: search result | query: ",
    "STS": "task: sentence similarity | query: ",
    "SearchQuery": "task: search result | query: ",
    "SentenceSimilarity": "task: sentence similarity | query: ",
    "Summarization": "task: sentence similarity | query: ",
    "document": "title: none | text: ",
    "query": "task: search result | query: ",
}

VALID_VISION_BUDGETS = (70, 140, 280)
VALID_MATRYOSHKA_DIMS = (128, 256, 512, 768)


def resolve_prompt(prompt: str | None) -> str:
    """Resolve a task prompt name (e.g. 'query', 'Document') or pass through a raw prefix."""
    if not prompt:
        return ""
    return TASK_PROMPTS.get(prompt, prompt)


def truncate_matryoshka(embedding: np.ndarray, dim: int) -> np.ndarray:
    """Truncate a 768-d embedding to `dim` (e.g. 512/256/128) and L2-normalize."""
    arr = np.asarray(embedding, dtype=np.float32)
    if dim <= 0 or dim > arr.shape[-1]:
        raise ValueError(f"Invalid truncate_dim={dim}; must be in 1..{arr.shape[-1]}.")
    sliced = arr[..., :dim]
    norms = np.linalg.norm(sliced, axis=-1, keepdims=True)
    return (sliced / np.maximum(norms, 1e-12)).astype(np.float32)


@dataclass(frozen=True)
class TextItem:
    """Plain text segment."""

    text: str


@dataclass(frozen=True)
class ImageItem:
    """Single image (PIL Image or file path) encoded via Vision Encoder (`v70`/`v140`/`v280`)."""

    source: Union[Image.Image, str, Path]
    budget: int = 280

    def __post_init__(self) -> None:
        if self.budget not in VALID_VISION_BUDGETS:
            raise ValueError(f"Unsupported image budget {self.budget}; expected one of {VALID_VISION_BUDGETS}.")


@dataclass(frozen=True)
class VideoItem:
    """Video file path (decoded via ffmpeg) or pre-extracted sequence of frames.

    Args:
        source: Path to a video container (`.mp4`, `.mov`, `.mkv`, `.webm`, ...) or a
            non-empty sequence of `PIL.Image` / image file paths.
        budget: Soft-token budget per frame (`140` default for video; `70`/`280` also supported).
        fps: Target frame sampling rate for video files. If `None`, samples `max_frames` evenly.
        max_frames: Maximum number of frames to extract from a video file (default `32`).
        include_audio: If `True` and `source` is a video file containing an audio stream,
            also extracts the 16 kHz mono audio track and appends it after the frames.
    """

    source: Union[str, Path, Sequence[Union[Image.Image, str, Path]]]
    budget: int = 140
    fps: float | None = 1.0
    max_frames: int = 32
    include_audio: bool = False
    max_audio_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.budget not in VALID_VISION_BUDGETS:
            raise ValueError(f"Unsupported video frame budget {self.budget}; expected one of {VALID_VISION_BUDGETS}.")
        if self.max_frames <= 0:
            raise ValueError(f"max_frames must be positive, got {self.max_frames}.")
        if self.fps is not None and self.fps <= 0:
            raise ValueError(f"fps must be positive or None, got {self.fps}.")
        if self.max_audio_seconds is not None and self.max_audio_seconds <= 0:
            raise ValueError(f"max_audio_seconds must be positive or None, got {self.max_audio_seconds}.")


@dataclass(frozen=True)
class AudioItem:
    """Audio clip (1D/2D numpy waveform or audio file path) encoded via Audio Encoder.

    Clips longer than 30 s are automatically split into consecutive `a30` windows and
    placed inside a single `<boa> ... <eoa>` span.
    """

    source: Union[np.ndarray, str, Path]
    sample_rate: int = 16000
    max_audio_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}.")
        if self.max_audio_seconds is not None and self.max_audio_seconds <= 0:
            raise ValueError(f"max_audio_seconds must be positive or None, got {self.max_audio_seconds}.")


MediaItem = Union[TextItem, ImageItem, VideoItem, AudioItem, str]


def normalize_items(items: MediaItem | Sequence[MediaItem]) -> list[TextItem | ImageItem | VideoItem | AudioItem]:
    """Normalize a single item or sequence (allowing bare strings) into typed items."""
    if isinstance(items, (str, TextItem, ImageItem, VideoItem, AudioItem)):
        raw_list: Sequence[MediaItem] = [items]
    else:
        raw_list = items

    normalized: list[TextItem | ImageItem | VideoItem | AudioItem] = []
    for item in raw_list:
        if isinstance(item, str):
            normalized.append(TextItem(item))
        elif isinstance(item, (TextItem, ImageItem, VideoItem, AudioItem)):
            normalized.append(item)
        else:
            raise TypeError(f"Unsupported pipeline item type: {type(item).__name__}")
    return normalized
