"""Checkpoint resolution and selective model loading from local Hugging Face cache."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, EmbeddingGemma2Model

DEFAULT_MODEL_ID = "google/embeddinggemma-2"


def resolve_checkpoint(model_id: str = DEFAULT_MODEL_ID, local_files_only: bool = True) -> Path:
    """Resolve the local snapshot directory for EmbeddingGemma 2."""
    path = Path(model_id)
    if path.exists():
        return path.resolve()
    snapshot_dir = snapshot_download(repo_id=model_id, local_files_only=local_files_only)
    return Path(snapshot_dir)


def load_tokenizer(model_id: str = DEFAULT_MODEL_ID, local_files_only: bool = True):
    """Load the EmbeddingGemma 2 text tokenizer from local cache (no vision/video deps)."""
    ckpt = resolve_checkpoint(model_id, local_files_only=local_files_only)
    return AutoTokenizer.from_pretrained(ckpt, local_files_only=True)


def load_processor(model_id: str = DEFAULT_MODEL_ID, local_files_only: bool = True):
    """Load the EmbeddingGemma 2 processor/tokenizer from local cache."""
    ckpt = resolve_checkpoint(model_id, local_files_only=local_files_only)
    return AutoProcessor.from_pretrained(ckpt, local_files_only=True)


def load_model(
    model_id: str = DEFAULT_MODEL_ID,
    *,
    dtype: torch.dtype = torch.float32,
    load_vision: bool = False,
    load_audio: bool = False,
    attn_implementation: str = "eager",
    local_files_only: bool = True,
) -> EmbeddingGemma2Model:
    """Load EmbeddingGemma2Model with selective modality towers enabled.

    Setting `load_vision=False` and `load_audio=False` loads only the 270M text
    backbone, keeping memory usage low during Milestone 1 work.
    """
    ckpt = resolve_checkpoint(model_id, local_files_only=local_files_only)
    config = AutoConfig.from_pretrained(ckpt, local_files_only=True)
    config = copy.deepcopy(config)
    if not load_vision:
        config.vision_config = None
    if not load_audio:
        config.audio_config = None

    model = EmbeddingGemma2Model.from_pretrained(
        ckpt,
        config=config,
        dtype=dtype,
        attn_implementation=attn_implementation,
        local_files_only=True,
    )
    model.eval()
    return model
