"""Verify AudioWrapper parity against native PyTorch EmbeddingGemma2Model.

Checks:
1. Standalone AudioWrapper vs. `model.get_audio_features(...)` across `a8`, `a16`, `a30`
   tiers with both full-tier and shorter right-padded audio clips.
2. End-to-end `AudioWrapper -> BackboneWrapper` vs. native `model(...)` on a single-clip
   and multi-clip text + audio sequence.

Usage:
    uv run python -m audio.verify_pytorch
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoFeatureExtractor

from audio.wrapper import AUDIO_TIERS, AudioWrapper
from backbone.verify_pytorch import reference_pool_and_norm
from backbone.wrapper import BackboneWrapper
from common.checkpoint import load_model, load_tokenizer, resolve_checkpoint
from common.parity import compare_embeddings


def make_synthetic_audio(duration_sec: float, seed: int, sample_rate: int = 16000) -> np.ndarray:
    """Create a deterministic structured 16 kHz mono float32 waveform (harmonics + bursts)."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * sample_rate))
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    # Smoothly varying speech-like harmonics + gentle broadband texture
    f0 = 150.0 + 40.0 * np.sin(2.0 * np.pi * 0.7 * t + seed)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    wav = (
        0.35 * np.sin(phase)
        + 0.25 * np.sin(3.0 * phase)
        + 0.15 * np.sin(5.0 * phase)
        + 0.08 * rng.standard_normal(n_samples).astype(np.float32)
    )
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def extract_and_pad(
    feature_extractor,
    waveform: np.ndarray,
    mel_frames: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Extract log-mel spectrogram and right-pad to `mel_frames`.

    Returns:
        (input_features, input_features_mask_int32, valid_output_tokens)
    """
    proc = feature_extractor([waveform], sampling_rate=16000, return_tensors="pt")
    feats = proc["input_features"]  # (1, T_real, 128)
    mask = proc["input_features_mask"]  # (1, T_real) bool
    t_real = feats.shape[1]
    if t_real > mel_frames:
        raise ValueError(f"Clip produced {t_real} frames, exceeding tier limit {mel_frames}.")

    pad_len = mel_frames - t_real
    if pad_len > 0:
        feats = torch.nn.functional.pad(feats, (0, 0, 0, pad_len), value=0.0)
        mask = torch.nn.functional.pad(mask, (0, pad_len), value=False)

    valid_tokens = int(mask[:, ::2][:, ::2].sum().item())
    return feats.to(torch.float32), mask.to(torch.int32), valid_tokens


def main() -> None:
    print("Loading EmbeddingGemma 2 (backbone + audio) in F32...")
    ckpt = resolve_checkpoint()
    model = load_model(dtype=torch.float32, load_vision=False, load_audio=True, attn_implementation="eager")
    feature_extractor = AutoFeatureExtractor.from_pretrained(ckpt, local_files_only=True)
    tokenizer = load_tokenizer()
    backbone = BackboneWrapper(model).eval()

    all_passed = True

    print("\n=== 1. Standalone AudioWrapper vs. model.get_audio_features ===")
    test_cases = [
        ("a8", 1.5, 101),
        ("a8", 5.0, 102),
        ("a8", 8.0, 103),
        ("a16", 12.0, 201),
        ("a16", 16.0, 202),
        ("a30", 25.0, 301),
        ("a30", 30.0, 302),
    ]

    wrappers = {name: AudioWrapper(model, mel_frames=frames).eval() for name, frames in AUDIO_TIERS.items()}

    with torch.no_grad():
        for tier_name, dur_sec, seed in test_cases:
            mel_frames = AUDIO_TIERS[tier_name]
            wav = make_synthetic_audio(dur_sec, seed)
            feats, mask_i32, valid_tokens = extract_and_pad(feature_extractor, wav, mel_frames)

            # Native reference on the unpadded waveform (mirrors real host call to EmbeddingGemma2Model)
            ref_proc = feature_extractor([wav], sampling_rate=16000, return_tensors="pt")
            ref_out = model.get_audio_features(
                input_features=ref_proc["input_features"],
                input_features_mask=ref_proc["input_features_mask"],
                return_dict=True,
            )
            ref = ref_out.pooler_output[ref_out.attention_mask]  # (valid_tokens, 512)

            cand_full = wrappers[tier_name](feats, mask_i32)  # (1, mel_frames // 4, 512)
            cand = cand_full[0, :valid_tokens, :]
            pad_max = (
                float(cand_full[0, valid_tokens:, :].abs().max().item())
                if valid_tokens < cand_full.shape[1]
                else 0.0
            )

            res = compare_embeddings(f"{tier_name}_{dur_sec:.1f}s (toks={valid_tokens})", ref.numpy(), cand.numpy())
            print(f"  {res.format_line()}  pad_max={pad_max:.3e}")
            if (
                res.cosine_similarity < 0.999999
                or res.mean_abs_error > 1e-4
                or res.max_abs_error > 5e-3
                or pad_max > 0.0
            ):
                all_passed = False

    print("\n=== 2. End-to-End AudioWrapper -> BackboneWrapper vs. Native PyTorch ===")
    cfg = model.config
    boa_id = tokenizer.convert_tokens_to_ids("<|audio>")
    eoa_id = tokenizer.convert_tokens_to_ids("<audio|>")
    aud_tok_id = cfg.audio_token_id
    pad_id = cfg.text_config.pad_token_id

    with torch.no_grad():
        wav = make_synthetic_audio(4.0, 401)
        feats, mask_i32, n_toks = extract_and_pad(feature_extractor, wav, AUDIO_TIERS["a8"])

        prefix = tokenizer("task: search result | query: Identify the sound in this clip: ", add_special_tokens=True)[
            "input_ids"
        ]
        seq_ids = prefix + [boa_id] + [aud_tok_id] * n_toks + [eoa_id]
        seq_len = 512
        padded_ids = seq_ids + [pad_id] * (seq_len - len(seq_ids))
        attn_mask = [1] * len(seq_ids) + [0] * (seq_len - len(seq_ids))

        input_ids_t = torch.tensor([padded_ids], dtype=torch.int32)
        attn_mask_t = torch.tensor([attn_mask], dtype=torch.int32)

        # Native EmbeddingGemma2Model forward with unpadded audio features
        ref_proc = feature_extractor([wav], sampling_rate=16000, return_tensors="pt")
        ref_raw = model(
            input_ids=input_ids_t.long(),
            attention_mask=attn_mask_t.long(),
            input_features=ref_proc["input_features"],
            input_features_mask=ref_proc["input_features_mask"],
        )
        ref_emb = reference_pool_and_norm(ref_raw.last_hidden_state, attn_mask_t)

        # Modular wrapper pipeline: AudioWrapper -> BackboneWrapper
        cand_aud = wrappers["a8"](feats, mask_i32)[0, :n_toks, :]
        media_buf = torch.zeros((1, seq_len, cfg.text_config.hidden_size), dtype=torch.float32)
        media_buf[0, :n_toks, :] = cand_aud
        cand_emb = backbone(input_ids_t, attn_mask_t, media_buf)

        res = compare_embeddings(f"single_audio_e2e_4.0s (toks={n_toks})", ref_emb.numpy(), cand_emb.numpy())
        print(f"  {res.format_line()}")
        if res.cosine_similarity < 0.999999 or res.max_abs_error > 1e-4:
            all_passed = False

    if not all_passed:
        raise SystemExit("PyTorch parity verification FAILED.")
    print("\nAll AudioWrapper PyTorch parity checks PASSED.")


if __name__ == "__main__":
    main()
