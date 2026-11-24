"""Verify PyTorch-to-PyTorch parity between BackboneWrapper and upstream EmbeddingGemma2Model.

Tests:
1. Short text-only query (right-padded to 64 tokens).
2. Long text-only document (>512 tokens, padded to 640) to exercise the sliding-window boundary.
3. Interleaved mixed-modality fusion (text + image + audio placeholder slots) comparing
   our `cumsum` + `gather` fusion against upstream `inputs_embeds` with `masked_scatter`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from backbone.wrapper import BackboneWrapper
from common.checkpoint import load_model, load_tokenizer
from common.parity import compare_embeddings


def reference_pool_and_norm(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Reference SentenceTransformers-style masked mean pooling + L2 normalization."""
    mask_f = attention_mask.to(last_hidden_state.dtype).unsqueeze(-1)
    pooled = (last_hidden_state * mask_f).sum(dim=1) / torch.clamp(mask_f.sum(dim=1), min=1.0)
    return F.normalize(pooled, p=2, dim=-1, eps=1e-12)


@torch.no_grad()
def main() -> None:
    print("Loading EmbeddingGemma 2 text backbone (F32, eager) from local HF cache...")
    model = load_model(dtype=torch.float32, load_vision=False, load_audio=False, attn_implementation="eager")
    tokenizer = load_tokenizer()
    wrapper = BackboneWrapper(model).eval()

    results = []

    # --- Test 1: Short text-only (padded to 64) ---
    short_text = "task: search result | query: How does Core ML run transformer models on Apple Silicon?"
    enc_short = tokenizer(short_text, return_tensors="pt", padding="max_length", max_length=64, truncation=True)
    ids_short = enc_short["input_ids"].to(torch.int32)
    mask_short = enc_short["attention_mask"].to(torch.int32)
    dummy_media = torch.zeros((1, 1, model.config.text_config.hidden_size), dtype=torch.float32)

    ref_out = model(input_ids=ids_short.long(), attention_mask=mask_short.long())
    ref_emb = reference_pool_and_norm(ref_out.last_hidden_state, mask_short).numpy()
    wrap_emb = wrapper(ids_short, mask_short, dummy_media).numpy()
    results.append(compare_embeddings("text_short_64", ref_emb, wrap_emb))

    # --- Test 2: Long text-only (>512 tokens, padded to 640) ---
    long_text = " ".join(
        [
            f"Sentence {i}: EmbeddingGemma 2 combines sliding-window attention with full attention every sixth layer."
            for i in range(45)
        ]
    )
    enc_long = tokenizer(long_text, return_tensors="pt", padding="max_length", max_length=640, truncation=True)
    ids_long = enc_long["input_ids"].to(torch.int32)
    mask_long = enc_long["attention_mask"].to(torch.int32)
    real_tokens = int(mask_long.sum().item())
    print(f"Long text real tokens: {real_tokens} / {ids_long.shape[1]} (exercises sliding_window=512)")

    ref_out_long = model(input_ids=ids_long.long(), attention_mask=mask_long.long())
    ref_emb_long = reference_pool_and_norm(ref_out_long.last_hidden_state, mask_long).numpy()
    wrap_emb_long = wrapper(ids_long, mask_long, dummy_media).numpy()
    results.append(compare_embeddings("text_long_640", ref_emb_long, wrap_emb_long))

    # --- Test 3: Interleaved multimodal fusion (image + text + audio placeholders) ---
    torch.manual_seed(42)
    cfg = model.config
    n_img, n_aud = 10, 6
    prefix_ids = tokenizer("Describe these:", add_special_tokens=True)["input_ids"]
    mid_ids = tokenizer("and listen:", add_special_tokens=False)["input_ids"]
    seq_ids = (
        prefix_ids
        + [cfg.boi_token_id]
        + [cfg.image_token_id] * n_img
        + [cfg.eoi_token_id]
        + mid_ids
        + [cfg.boa_token_id]
        + [cfg.audio_token_id] * n_aud
        + [cfg.eoa_token_index]
    )
    pad_len = 64 - len(seq_ids)
    assert pad_len > 0
    ids_mm = torch.tensor([seq_ids + [cfg.text_config.pad_token_id] * pad_len], dtype=torch.int32)
    mask_mm = torch.tensor([[1] * len(seq_ids) + [0] * pad_len], dtype=torch.int32)

    # Synthetic 512-dim media features (M = 20, slightly larger than K = 16 to test padding tolerance)
    media_features = torch.randn((1, 20, cfg.text_config.hidden_size), dtype=torch.float32) * 0.5

    # Build reference inputs_embeds using upstream masked_scatter logic
    img_mask, vid_mask, aud_mask = model.get_placeholder_mask(input_ids=ids_mm.long())
    mm_mask = img_mask | vid_mask | aud_mask
    llm_ids = torch.where(mm_mask, cfg.text_config.pad_token_id, ids_mm.long())
    ref_embeds = model.get_input_embeddings()(llm_ids)
    ref_embeds = ref_embeds.masked_scatter(
        mm_mask.unsqueeze(-1).expand_as(ref_embeds),
        media_features[:, : n_img + n_aud, :],
    )

    ref_out_mm = model(inputs_embeds=ref_embeds, attention_mask=mask_mm.long())
    ref_emb_mm = reference_pool_and_norm(ref_out_mm.last_hidden_state, mask_mm).numpy()
    wrap_emb_mm = wrapper(ids_mm, mask_mm, media_features).numpy()
    results.append(compare_embeddings("mixed_fusion_64", ref_emb_mm, wrap_emb_mm))

    print("\n=== PyTorch-to-PyTorch Parity Results ===")
    for res in results:
        print(" ", res.format_line())
        assert res.cosine_similarity > 0.999999, f"Cosine parity failed on {res.name}"
        assert res.max_abs_error < 1e-5, f"Max abs error too high on {res.name}"

    print("\nAll PyTorch-to-PyTorch parity checks PASSED.")


if __name__ == "__main__":
    main()
