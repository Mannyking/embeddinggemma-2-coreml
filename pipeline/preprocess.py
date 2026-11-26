"""Host-side multimodal preprocessing for the unified EmbeddingGemma 2 Core ML pipeline.

Handles:
- Text tokenization with official task prompts (`AutoTokenizer`)
- Image & video frame patching (`AutoImageProcessor` / pure Pillow)
- Video file frame sampling + optional audio track extraction (`ffmpeg` / `ffprobe`)
- Audio file loading (`soundfile` + `ffmpeg` fallback), 16 kHz resampling, auto-chunking (>30 s),
  and 128-bin log-mel extraction (`AutoFeatureExtractor`)
- Automatic static tier selection (`v70/v140/v280`, `a8/a16/a30`, `s128..s8192`) and
  placeholder sequence assembly in chronological input order.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from PIL import Image
from scipy.signal import resample_poly
from transformers import AutoConfig, AutoFeatureExtractor, AutoImageProcessor

from audio.wrapper import AUDIO_TIERS
from backbone.export import DEFAULT_TIERS as BACKBONE_TIERS
from common.checkpoint import DEFAULT_MODEL_ID, load_tokenizer, resolve_checkpoint
from pipeline.inputs import (
    AudioItem,
    ImageItem,
    MediaItem,
    TextItem,
    VideoItem,
    normalize_items,
    resolve_prompt,
)

AUDIO_SAMPLE_RATE = 16000
AUDIO_CHUNK_SECONDS = 30.0
AUDIO_CHUNK_SAMPLES = int(AUDIO_CHUNK_SECONDS * AUDIO_SAMPLE_RATE)  # 480,000 samples -> <= 3000 mel frames

# Ascending (tier_name, mel_frames) table
_AUDIO_TIERS_ASC: tuple[tuple[str, int], ...] = tuple(sorted(AUDIO_TIERS.items(), key=lambda kv: kv[1]))


@dataclass(frozen=True)
class SpecialTokens:
    """Special token IDs read directly from the EmbeddingGemma 2 checkpoint config."""

    bos_token_id: int
    eos_token_id: int
    pad_token_id: int
    boi_token_id: int
    eoi_token_id: int
    boa_token_id: int
    eoa_token_id: int
    image_token_id: int
    audio_token_id: int
    video_token_id: int
    hidden_size: int

    @classmethod
    def from_checkpoint(cls, ckpt: Path) -> SpecialTokens:
        cfg = AutoConfig.from_pretrained(ckpt, local_files_only=True)
        eoa_id = getattr(cfg, "eoa_token_id", getattr(cfg, "eoa_token_index", None))
        if eoa_id is None:
            raise ValueError("Checkpoint config missing eoa_token_id / eoa_token_index.")
        return cls(
            bos_token_id=int(cfg.text_config.bos_token_id),
            eos_token_id=int(cfg.text_config.eos_token_id),
            pad_token_id=int(cfg.text_config.pad_token_id),
            boi_token_id=int(cfg.boi_token_id),
            eoi_token_id=int(cfg.eoi_token_id),
            boa_token_id=int(cfg.boa_token_id),
            eoa_token_id=int(eoa_id),
            image_token_id=int(cfg.image_token_id),
            audio_token_id=int(cfg.audio_token_id),
            video_token_id=int(cfg.video_token_id),
            hidden_size=int(cfg.text_config.hidden_size),
        )


@dataclass(frozen=True)
class VisionRequest:
    """Preprocessed single image or video frame ready for `vision_fp16.mlmodelc`."""

    fn_name: str
    pixel_values: np.ndarray  # (1, num_patches, 768) float32
    image_position_ids: np.ndarray  # (1, num_patches, 2) int32
    valid_tokens: int
    placeholder_token_id: int


@dataclass(frozen=True)
class AudioRequest:
    """Preprocessed audio clip or 30 s chunk ready for `audio_fp16.mlmodelc`."""

    fn_name: str
    input_features: np.ndarray  # (1, mel_frames, 128) float32
    input_features_mask: np.ndarray  # (1, mel_frames) int32
    valid_tokens: int


@dataclass(frozen=True)
class PreparedBatch:
    """All host-prepared tensors and encoder requests for one unified pipeline call."""

    backbone_fn: str
    seq_len: int
    real_tokens: int
    input_ids: np.ndarray  # (1, seq_len) int32
    attention_mask: np.ndarray  # (1, seq_len) int32
    media_order: tuple[tuple[Literal["vision", "audio"], int], ...]
    vision_requests: tuple[VisionRequest, ...]
    audio_requests: tuple[AudioRequest, ...]


def select_backbone_tier(num_tokens: int, tiers: Sequence[int] = BACKBONE_TIERS) -> tuple[str, int]:
    """Choose the smallest static Backbone tier fitting `num_tokens`."""
    for tier in sorted(tiers):
        if num_tokens <= tier:
            return f"s{tier}", int(tier)
    max_tier = max(tiers)
    raise ValueError(
        f"Sequence length {num_tokens} exceeds maximum Backbone tier s{max_tier} ({max_tier} tokens)."
    )


def select_audio_tier(num_mel_frames: int) -> tuple[str, int]:
    """Choose the smallest static Audio tier fitting `num_mel_frames`."""
    for tier_name, tier_frames in _AUDIO_TIERS_ASC:
        if num_mel_frames <= tier_frames:
            return tier_name, tier_frames
    max_name, max_frames = _AUDIO_TIERS_ASC[-1]
    raise ValueError(
        f"Audio chunk has {num_mel_frames} mel frames, exceeding maximum tier {max_name} ({max_frames} frames)."
    )


def _require_binary(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"Required binary {name!r} not found on PATH. Install it (e.g. `brew install ffmpeg`).")
    return path


def probe_video(path: Path) -> tuple[float, bool]:
    """Return `(duration_seconds, has_audio_stream)` for a video file using `ffprobe`."""
    ffprobe = _require_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}:\n{proc.stderr}")

    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    duration_raw = info.get("format", {}).get("duration")
    if duration_raw is None:
        for s in streams:
            if s.get("codec_type") == "video" and s.get("duration") is not None:
                duration_raw = s["duration"]
                break
    duration = float(duration_raw) if duration_raw is not None else 0.0
    return duration, has_audio


def extract_video_frames(
    path: Path,
    *,
    fps: float | None = 1.0,
    max_frames: int = 32,
) -> list[Image.Image]:
    """Extract evenly sampled RGB `PIL.Image` frames from a video file using `ffmpeg`."""
    ffmpeg = _require_binary("ffmpeg")
    duration, _ = probe_video(path)

    if duration > 0.0:
        if fps is not None:
            target_frames = min(max_frames, max(1, int(round(duration * fps))))
            effective_fps = target_frames / duration
        else:
            target_frames = max_frames
            effective_fps = max_frames / duration
        vf_filter = f"fps={effective_fps:.6f}"
    else:
        target_frames = max_frames
        vf_filter = f"fps={fps or 1.0:.6f}"

    with tempfile.TemporaryDirectory(prefix="eg2_video_frames_") as tmpdir:
        out_pattern = str(Path(tmpdir) / "frame_%04d.png")
        cmd = [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            vf_filter,
            "-frames:v",
            str(target_frames),
            out_pattern,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg frame extraction failed on {path}:\n{proc.stderr}")

        frame_paths = sorted(Path(tmpdir).glob("frame_*.png"))
        if not frame_paths:
            raise RuntimeError(f"ffmpeg extracted 0 frames from {path}.")

        frames: list[Image.Image] = []
        for fp in frame_paths[:max_frames]:
            with Image.open(fp) as im:
                frames.append(im.convert("RGB"))
        return frames


def extract_audio_ffmpeg(
    path: Path,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    max_seconds: float | None = None,
) -> np.ndarray:
    """Decode any audio/video container to 1D mono float32 PCM at `sample_rate` via `ffmpeg`."""
    ffmpeg = _require_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
    ]
    if max_seconds is not None:
        cmd.extend(["-t", f"{max_seconds:.3f}"])
    cmd.extend(
        [
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio decoding failed on {path}:\n{proc.stderr.decode(errors='replace')}")
    if not proc.stdout:
        raise RuntimeError(f"ffmpeg decoded 0 audio samples from {path}.")
    wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if max_seconds is not None:
        wav = wav[: int(round(max_seconds * sample_rate))]
    return wav


def load_audio_waveform(
    source: np.ndarray | str | Path,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    max_seconds: float | None = None,
) -> np.ndarray:
    """Load and resample an audio waveform to 1D mono float32 at 16 kHz, optionally truncated."""
    if isinstance(source, np.ndarray):
        wav = np.asarray(source, dtype=np.float32)
        sr = int(sample_rate)
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        try:
            wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        except Exception:
            return extract_audio_ffmpeg(path, sample_rate=AUDIO_SAMPLE_RATE, max_seconds=max_seconds)

    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    elif wav.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {wav.shape}.")

    wav = np.asarray(wav, dtype=np.float32)
    if sr != AUDIO_SAMPLE_RATE:
        g = math.gcd(sr, AUDIO_SAMPLE_RATE)
        wav = resample_poly(wav, AUDIO_SAMPLE_RATE // g, sr // g).astype(np.float32)
    if max_seconds is not None:
        wav = wav[: int(round(max_seconds * AUDIO_SAMPLE_RATE))]
    return wav


def chunk_waveform(waveform: np.ndarray, max_chunk_samples: int = AUDIO_CHUNK_SAMPLES) -> list[np.ndarray]:
    """Split a 16 kHz waveform into consecutive <=30 s chunks for static Audio tiers."""
    if waveform.size == 0:
        raise ValueError("Audio waveform is empty.")
    if waveform.shape[0] <= max_chunk_samples:
        return [waveform]
    chunks: list[np.ndarray] = []
    for start in range(0, waveform.shape[0], max_chunk_samples):
        chunk = waveform[start : start + max_chunk_samples]
        if chunk.shape[0] > 0:
            chunks.append(chunk)
    return chunks


class MultimodalPreprocessor:
    """Host preprocessor translating ordered multimodal items into Core ML-ready tensors."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        backbone_tiers: Sequence[int] = BACKBONE_TIERS,
        local_files_only: bool = True,
    ) -> None:
        self.model_id = model_id
        self.ckpt = resolve_checkpoint(model_id, local_files_only=local_files_only)
        self.backbone_tiers = tuple(sorted(backbone_tiers))
        self.tokens = SpecialTokens.from_checkpoint(self.ckpt)
        self.tokenizer = load_tokenizer(model_id, local_files_only=local_files_only)
        self._image_processor = None
        self._feature_extractor = None

        # Mirror tokenizer's native BOS/EOS conventions
        probe_ids = self.tokenizer("a", add_special_tokens=True)["input_ids"]
        self._add_bos = bool(probe_ids and probe_ids[0] == self.tokens.bos_token_id)
        self._add_eos = bool(len(probe_ids) >= 2 and probe_ids[-1] == self.tokens.eos_token_id)

    @property
    def image_processor(self):
        if self._image_processor is None:
            self._image_processor = AutoImageProcessor.from_pretrained(self.ckpt, local_files_only=True)
        return self._image_processor

    @property
    def feature_extractor(self):
        if self._feature_extractor is None:
            self._feature_extractor = AutoFeatureExtractor.from_pretrained(self.ckpt, local_files_only=True)
        return self._feature_extractor

    def _prepare_image(self, image: Image.Image | str | Path, budget: int, placeholder_id: int) -> VisionRequest:
        if isinstance(image, (str, Path)):
            path = Path(image)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")
            with Image.open(path) as im:
                pil_img = im.convert("RGB")
        else:
            pil_img = image.convert("RGB")

        proc = self.image_processor(images=pil_img, max_soft_tokens=budget, return_tensors="np")
        pv = np.asarray(proc["pixel_values"], dtype=np.float32)
        pos = np.asarray(proc["image_position_ids"], dtype=np.int32)
        valid_patches = int(np.all(pos != -1, axis=-1).sum())
        valid_tokens = valid_patches // 9

        return VisionRequest(
            fn_name=f"v{budget}",
            pixel_values=pv,
            image_position_ids=pos,
            valid_tokens=valid_tokens,
            placeholder_token_id=placeholder_id,
        )

    def _prepare_audio_chunk(self, wav_chunk: np.ndarray) -> AudioRequest:
        proc = self.feature_extractor([wav_chunk], sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="np")
        feats = np.asarray(proc["input_features"], dtype=np.float32)  # (1, T_real, 128)
        mask_bool = np.asarray(proc["input_features_mask"], dtype=bool)  # (1, T_real)
        t_real = int(feats.shape[1])

        tier_name, tier_frames = select_audio_tier(t_real)
        pad_len = tier_frames - t_real
        if pad_len > 0:
            feats = np.pad(feats, ((0, 0), (0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
            mask_bool = np.pad(mask_bool, ((0, 0), (0, pad_len)), mode="constant", constant_values=False)

        valid_tokens = int(mask_bool[:, ::2][:, ::2].sum())
        return AudioRequest(
            fn_name=tier_name,
            input_features=feats.astype(np.float32, copy=False),
            input_features_mask=mask_bool.astype(np.int32, copy=False),
            valid_tokens=valid_tokens,
        )

    def _append_audio_waveform(
        self,
        wav: np.ndarray,
        seq_ids: list[int],
        audio_requests: list[AudioRequest],
        media_order: list[tuple[Literal["vision", "audio"], int]],
    ) -> None:
        chunks = chunk_waveform(wav)
        seq_ids.append(self.tokens.boa_token_id)
        for chunk in chunks:
            req = self._prepare_audio_chunk(chunk)
            idx = len(audio_requests)
            audio_requests.append(req)
            media_order.append(("audio", idx))
            seq_ids.extend([self.tokens.audio_token_id] * req.valid_tokens)
        seq_ids.append(self.tokens.eoa_token_id)

    def prepare(
        self,
        items: MediaItem | Sequence[MediaItem],
        *,
        prompt: str | None = None,
        backbone_tier: int | None = None,
    ) -> PreparedBatch:
        """Preprocess an ordered sequence of multimodal items into a `PreparedBatch`."""
        typed_items = normalize_items(items)
        if not typed_items:
            raise ValueError("At least one input item is required.")

        seq_ids: list[int] = []
        if self._add_bos:
            seq_ids.append(self.tokens.bos_token_id)

        prefix = resolve_prompt(prompt)
        if prefix:
            seq_ids.extend(self.tokenizer(prefix, add_special_tokens=False)["input_ids"])

        space_ids = self.tokenizer(" ", add_special_tokens=False)["input_ids"]
        vision_requests: list[VisionRequest] = []
        audio_requests: list[AudioRequest] = []
        media_order: list[tuple[Literal["vision", "audio"], int]] = []

        for item in typed_items:
            if isinstance(item, TextItem):
                if item.text:
                    seq_ids.extend(self.tokenizer(item.text, add_special_tokens=False)["input_ids"])

            elif isinstance(item, ImageItem):
                req = self._prepare_image(item.source, item.budget, self.tokens.image_token_id)
                idx = len(vision_requests)
                vision_requests.append(req)
                media_order.append(("vision", idx))
                seq_ids.append(self.tokens.boi_token_id)
                seq_ids.extend([self.tokens.image_token_id] * req.valid_tokens)
                seq_ids.append(self.tokens.eoi_token_id)

            elif isinstance(item, VideoItem):
                audio_track: np.ndarray | None = None
                if isinstance(item.source, (str, Path)):
                    video_path = Path(item.source)
                    if not video_path.exists():
                        raise FileNotFoundError(f"Video file not found: {video_path}")
                    frames: Sequence[Image.Image | str | Path] = extract_video_frames(
                        video_path, fps=item.fps, max_frames=item.max_frames
                    )
                    if item.include_audio:
                        _, has_audio = probe_video(video_path)
                        if has_audio:
                            audio_track = extract_audio_ffmpeg(
                                video_path,
                                sample_rate=AUDIO_SAMPLE_RATE,
                                max_seconds=item.max_audio_seconds,
                            )
                else:
                    frames = list(item.source)
                    if not frames:
                        raise ValueError("VideoItem frame sequence is empty.")

                for f_idx, frame in enumerate(frames):
                    if f_idx > 0:
                        seq_ids.extend(space_ids)
                    req = self._prepare_image(frame, item.budget, self.tokens.video_token_id)
                    idx = len(vision_requests)
                    vision_requests.append(req)
                    media_order.append(("vision", idx))
                    seq_ids.append(self.tokens.boi_token_id)
                    seq_ids.extend([self.tokens.video_token_id] * req.valid_tokens)
                    seq_ids.append(self.tokens.eoi_token_id)

                if audio_track is not None:
                    seq_ids.extend(space_ids)
                    self._append_audio_waveform(audio_track, seq_ids, audio_requests, media_order)

            elif isinstance(item, AudioItem):
                wav = load_audio_waveform(
                    item.source,
                    sample_rate=item.sample_rate,
                    max_seconds=item.max_audio_seconds,
                )
                self._append_audio_waveform(wav, seq_ids, audio_requests, media_order)

        if self._add_eos:
            seq_ids.append(self.tokens.eos_token_id)

        real_tokens = len(seq_ids)
        if backbone_tier is not None:
            if real_tokens > backbone_tier:
                raise ValueError(f"Sequence has {real_tokens} tokens, exceeding requested tier s{backbone_tier}.")
            bb_fn, seq_len = f"s{backbone_tier}", int(backbone_tier)
        else:
            bb_fn, seq_len = select_backbone_tier(real_tokens, self.backbone_tiers)

        pad_len = seq_len - real_tokens
        padded_ids = seq_ids + [self.tokens.pad_token_id] * pad_len
        attn_mask = [1] * real_tokens + [0] * pad_len

        return PreparedBatch(
            backbone_fn=bb_fn,
            seq_len=seq_len,
            real_tokens=real_tokens,
            input_ids=np.asarray([padded_ids], dtype=np.int32),
            attention_mask=np.asarray([attn_mask], dtype=np.int32),
            media_order=tuple(media_order),
            vision_requests=tuple(vision_requests),
            audio_requests=tuple(audio_requests),
        )
