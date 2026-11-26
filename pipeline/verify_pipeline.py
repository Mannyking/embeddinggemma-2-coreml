"""End-to-end Core ML vs. PyTorch F32 verification suite for the unified `pipeline/`.

Each Core ML scenario runs in its own isolated Core ML-only subprocess (no PyTorch loaded)
so `ru_maxrss` reflects the true standalone footprint of `EmbeddingPipeline`.

Scenarios verified:
1. Text-only with official `query` prompt (`s128`) + Matryoshka truncation (`512/256/128`)
2. Text + Image (`v280 -> s512`)
3. Text + Audio (`a8 -> s512`)
4. Long Audio auto-chunking (`38 s -> a30 + a8 -> s2048`)
5. Real `.mp4` video file with audio track decoded via `ffmpeg` (`v140 * 3 + a8 -> s2048`)
6. Full tri-modal interleaved (`Text + Image + Text + Audio + Text + Video + Text -> s2048`)
7. Same full tri-modal scenario with `low_memory=True` (`max_cached_models=1`)

Usage:
    uv run python -m pipeline.verify_pipeline
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image

from audio.verify_pytorch import make_synthetic_audio
from backbone.verify_pytorch import reference_pool_and_norm
from common.checkpoint import load_model
from common.parity import compare_embeddings
from pipeline.inputs import AudioItem, ImageItem, TextItem, VideoItem, truncate_matryoshka
from pipeline.preprocess import MultimodalPreprocessor, PreparedBatch
from pipeline.runner import (
    DEFAULT_AUDIO_PATH,
    DEFAULT_BACKBONE_PATH,
    DEFAULT_VISION_PATH,
    EmbeddingPipeline,
)
from vision.verify_pytorch import make_synthetic_image


def _make_synthetic_mp4(mp4_path: Path, tmpdir: Path, duration_sec: float = 3.0) -> Path:
    """Create a deterministic synthetic `.mp4` (320x240 video + 16 kHz AAC audio) via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to generate the synthetic mp4 test fixture.")

    wav = make_synthetic_audio(duration_sec, seed=909)
    wav_path = tmpdir / "fixture_track.wav"
    sf.write(str(wav_path), wav, 16000)

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=320x240:rate=10:duration={duration_sec:.2f}",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to synthesize mp4 fixture:\n{proc.stderr}")
    return mp4_path


def _deserialize_items(raw_items: list[dict]) -> list[TextItem | ImageItem | VideoItem | AudioItem]:
    items: list[TextItem | ImageItem | VideoItem | AudioItem] = []
    for entry in raw_items:
        kind = entry["kind"]
        if kind == "text":
            items.append(TextItem(entry["text"]))
        elif kind == "image":
            items.append(ImageItem(Path(entry["path"]), budget=int(entry["budget"])))
        elif kind == "video":
            src = (
                [Path(p) for p in entry["frames"]]
                if "frames" in entry
                else Path(entry["path"])
            )
            items.append(
                VideoItem(
                    src,
                    budget=int(entry["budget"]),
                    fps=entry.get("fps"),
                    max_frames=int(entry.get("max_frames", 32)),
                    include_audio=bool(entry.get("include_audio", False)),
                )
            )
        elif kind == "audio":
            items.append(AudioItem(Path(entry["path"])))
        else:
            raise ValueError(f"Unknown serialized item kind: {kind!r}")
    return items


def _run_worker(spec_json: Path, out_json: Path) -> None:
    """Isolated Core ML-only worker executing `EmbeddingPipeline.embed_with_metadata`."""
    spec = json.loads(spec_json.read_text())
    pipe = EmbeddingPipeline(
        backbone_path=Path(spec["backbone_path"]),
        vision_path=Path(spec["vision_path"]),
        audio_path=Path(spec["audio_path"]),
        compute_units=spec["compute_units"],
        max_cached_models=int(spec["max_cached_models"]),
        low_memory=bool(spec["low_memory"]),
    )
    items = _deserialize_items(spec["items"])
    res = pipe.embed_with_metadata(items, prompt=spec.get("prompt"))

    emb_path = out_json.with_suffix(".npy")
    np.save(emb_path, res.embedding)
    out_json.write_text(
        json.dumps(
            {
                "embedding_path": str(emb_path),
                "backbone_fn": res.backbone_fn,
                "real_tokens": res.real_tokens,
                "seq_len": res.seq_len,
                "vision_tiers": list(res.vision_tiers),
                "audio_tiers": list(res.audio_tiers),
                "preprocess_ms": res.preprocess_ms,
                "vision_ms": res.vision_ms,
                "audio_ms": res.audio_ms,
                "backbone_ms": res.backbone_ms,
                "total_ms": res.total_ms,
                "peak_rss_gib": res.peak_rss_gib,
                "loaded_models": [list(x) for x in pipe.loaded_models],
            }
        )
    )


def _invoke_worker(spec: dict, tmpdir: Path, name: str) -> dict:
    spec_json = tmpdir / f"{name}_spec.json"
    out_json = tmpdir / f"{name}_out.json"
    spec_json.write_text(json.dumps(spec))

    cmd = [
        sys.executable,
        "-m",
        "pipeline.verify_pipeline",
        "--_worker",
        "--_spec",
        str(spec_json),
        "--_out",
        str(out_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker {name} failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(out_json.read_text())


@torch.no_grad()
def _pytorch_reference(pt_model, prepared: PreparedBatch) -> np.ndarray:
    """Compute exact PyTorch F32 reference embedding for a `PreparedBatch`."""
    cfg = pt_model.config
    pad_id = cfg.text_config.pad_token_id

    vision_feats: list[torch.Tensor] = []
    for req in prepared.vision_requests:
        pv = torch.from_numpy(req.pixel_values)
        pos = torch.from_numpy(req.image_position_ids).long()
        out = pt_model.get_image_features(pixel_values=pv, image_position_ids=pos).pooler_output[0]
        vision_feats.append(out[: req.valid_tokens])

    audio_feats: list[torch.Tensor] = []
    for req in prepared.audio_requests:
        # Unpad back to real mel frames for native get_audio_features
        valid_frames = int(req.input_features_mask.sum())
        feats = torch.from_numpy(req.input_features[:, :valid_frames, :])
        mask = torch.from_numpy(req.input_features_mask[:, :valid_frames].astype(bool))
        out = pt_model.get_audio_features(
            input_features=feats, input_features_mask=mask, return_dict=True
        )
        audio_feats.append(out.pooler_output[out.attention_mask][: req.valid_tokens])

    input_ids_t = torch.from_numpy(prepared.input_ids)
    attn_mask_t = torch.from_numpy(prepared.attention_mask)

    is_media = (
        (input_ids_t == cfg.image_token_id)
        | (input_ids_t == cfg.audio_token_id)
        | (input_ids_t == cfg.video_token_id)
    )
    llm_ids = torch.where(is_media, pad_id, input_ids_t.long())
    embeds = pt_model.get_input_embeddings()(llm_ids)

    if prepared.media_order:
        ordered = [
            vision_feats[idx] if kind == "vision" else audio_feats[idx]
            for kind, idx in prepared.media_order
        ]
        stacked = torch.cat(ordered, dim=0)
        embeds = embeds.masked_scatter(is_media.unsqueeze(-1).expand_as(embeds), stacked)

    raw = pt_model(inputs_embeds=embeds, attention_mask=attn_mask_t.long())
    return reference_pool_and_norm(raw.last_hidden_state, attn_mask_t).numpy().reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify unified EmbeddingGemma 2 Core ML pipeline vs. PyTorch F32.")
    parser.add_argument("--backbone", type=Path, default=DEFAULT_BACKBONE_PATH)
    parser.add_argument("--vision", type=Path, default=DEFAULT_VISION_PATH)
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO_PATH)
    parser.add_argument("--compute-units", choices=("ALL", "CPU_AND_GPU", "CPU_AND_NE", "CPU_ONLY"), default="ALL")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_spec", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_out", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker:
        _run_worker(args._spec, args._out)
        return

    print("Loading native PyTorch F32 EmbeddingGemma2Model (Backbone + Vision + Audio)...")
    pt_model = load_model(
        dtype=torch.float32, load_vision=True, load_audio=True, attn_implementation="eager"
    )
    preprocessor = MultimodalPreprocessor()

    all_passed = True

    with tempfile.TemporaryDirectory(prefix="eg2_pipeline_verify_") as tmpdir:
        tmp = Path(tmpdir)

        # Save deterministic media fixtures on disk so workers exercise full file loading
        img1_path = tmp / "img_512.png"
        make_synthetic_image(512, 512, seed=701).save(img1_path)

        frame1_path = tmp / "vid_f0.png"
        frame2_path = tmp / "vid_f1.png"
        make_synthetic_image(640, 360, seed=710).save(frame1_path)
        make_synthetic_image(640, 360, seed=711).save(frame2_path)

        aud5_path = tmp / "aud_5s.wav"
        sf.write(str(aud5_path), make_synthetic_audio(5.0, seed=801), 16000)

        aud38_path = tmp / "aud_38s.wav"
        sf.write(str(aud38_path), make_synthetic_audio(38.0, seed=802), 16000)

        mp4_path = _make_synthetic_mp4(tmp / "clip_3s.mp4", tmp, duration_sec=3.0)

        scenarios = [
            (
                "text_only_query_s128",
                "query",
                [{"kind": "text", "text": "How does Core ML execute multifunction transformer models?"}],
                False,
                3,
            ),
            (
                "text_plus_image_v280_s512",
                "document",
                [
                    {"kind": "text", "text": "Inspect this image: "},
                    {"kind": "image", "path": str(img1_path), "budget": 280},
                ],
                False,
                3,
            ),
            (
                "text_plus_audio_a8_s512",
                "document",
                [
                    {"kind": "text", "text": "Listen to this clip: "},
                    {"kind": "audio", "path": str(aud5_path)},
                ],
                False,
                3,
            ),
            (
                "long_audio_38s_chunked_s2048",
                "document",
                [
                    {"kind": "text", "text": "Long recording: "},
                    {"kind": "audio", "path": str(aud38_path)},
                ],
                False,
                3,
            ),
            (
                "mp4_video_with_audio_ffmpeg_s2048",
                "document",
                [
                    {"kind": "text", "text": "Video clip with audio: "},
                    {
                        "kind": "video",
                        "path": str(mp4_path),
                        "budget": 140,
                        "fps": 1.0,
                        "max_frames": 3,
                        "include_audio": True,
                    },
                ],
                False,
                3,
            ),
            (
                "trimodal_interleaved_s2048",
                "document",
                [
                    {"kind": "text", "text": "Photo: "},
                    {"kind": "image", "path": str(img1_path), "budget": 280},
                    {"kind": "text", "text": " Audio: "},
                    {"kind": "audio", "path": str(aud5_path)},
                    {"kind": "text", "text": " Video: "},
                    {"kind": "video", "frames": [str(frame1_path), str(frame2_path)], "budget": 140},
                    {"kind": "text", "text": " End of multimodal note."},
                ],
                False,
                3,
            ),
            (
                "trimodal_low_memory_s2048",
                "document",
                [
                    {"kind": "text", "text": "Photo: "},
                    {"kind": "image", "path": str(img1_path), "budget": 280},
                    {"kind": "text", "text": " Audio: "},
                    {"kind": "audio", "path": str(aud5_path)},
                    {"kind": "text", "text": " Video: "},
                    {"kind": "video", "frames": [str(frame1_path), str(frame2_path)], "budget": 140},
                    {"kind": "text", "text": " End of multimodal note."},
                ],
                True,
                1,
            ),
        ]

        print(f"\n=== Unified Pipeline End-to-End Parity ({args.compute_units}) ===")
        for name, prompt, raw_items, low_mem, max_cache in scenarios:
            typed_items = _deserialize_items(raw_items)
            prepared = preprocessor.prepare(typed_items, prompt=prompt)
            ref_emb = _pytorch_reference(pt_model, prepared)

            meta = _invoke_worker(
                {
                    "backbone_path": str(args.backbone),
                    "vision_path": str(args.vision),
                    "audio_path": str(args.audio),
                    "compute_units": args.compute_units,
                    "max_cached_models": max_cache,
                    "low_memory": low_mem,
                    "prompt": prompt,
                    "items": raw_items,
                },
                tmp,
                name,
            )
            cand_emb = np.load(meta["embedding_path"])
            parity = compare_embeddings(name, ref_emb, cand_emb)

            print(
                f"  {parity.format_line()}  bb={meta['backbone_fn']}({meta['real_tokens']})  "
                f"vis={meta['vision_ms']:.0f}ms  aud={meta['audio_ms']:.0f}ms  bb_ms={meta['backbone_ms']:.0f}ms  "
                f"total={meta['total_ms']:.0f}ms  rss={meta['peak_rss_gib']:.2f}GiB  "
                f"resident={len(meta['loaded_models'])}"
            )
            if parity.cosine_similarity < 0.999:
                all_passed = False

            # Check Matryoshka truncation on the text query scenario
            if name == "text_only_query_s128":
                for dim in (512, 256, 128):
                    ref_m = truncate_matryoshka(ref_emb, dim)
                    cand_m = truncate_matryoshka(cand_emb, dim)
                    m_res = compare_embeddings(f"  matryoshka_{dim}", ref_m, cand_m)
                    print(f"    {m_res.format_line()}  norm={np.linalg.norm(cand_m):.6f}")
                    if m_res.cosine_similarity < 0.999:
                        all_passed = False

    if not all_passed:
        raise SystemExit("\nUnified Pipeline verification FAILED.")
    print("\nAll Unified Pipeline verification checks PASSED.")


if __name__ == "__main__":
    main()
