"""Core ML-friendly PyTorch wrapper for the EmbeddingGemma 2 Shared Backbone.

Implements the standalone 270M Shared Backbone:
    (input_ids, attention_mask, media_features) -> (1, 768) L2-normalized embedding

Key Core ML adaptations carried forward from ARCHITECTURE_INSIGHTS.md:
1. Placeholder fusion uses `cumsum` + `gather` + `where` instead of `masked_scatter`.
2. Attention masks use a finite blocking value (`MASK_MIN = -30000.0`) so FP16 never
   overflows to `-inf` / `NaN`.
3. Sliding-window attention mask uses multiplicative masking (`(~allowed).to(dtype) * mask_min`)
   so `coremltools` preserves 4D tensor shape under `RangeDim`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import EmbeddingGemma2Model

MASK_MIN = -30000.0


class BackboneWrapper(nn.Module):
    """Standalone Shared Backbone mapping text tokens + optional media soft tokens to a 768-dim vector."""

    def __init__(self, model: EmbeddingGemma2Model, mask_min: float = MASK_MIN) -> None:
        super().__init__()
        self.text_model = model.language_model
        self.mask_min = float(mask_min)

        cfg = model.config
        self.hidden_size = cfg.text_config.hidden_size
        self.sliding_window = cfg.text_config.sliding_window
        self.pad_token_id = cfg.text_config.pad_token_id
        self.image_token_id = cfg.image_token_id
        self.audio_token_id = cfg.audio_token_id
        self.video_token_id = cfg.video_token_id

        # Cache layer type order as plain Python strings for clean tracing
        self.layer_types = list(cfg.text_config.layer_types)

    def _fuse_media_features(
        self,
        input_ids: torch.Tensor,
        media_features: torch.Tensor,
    ) -> torch.Tensor:
        """Look up token embeddings and overwrite media placeholder slots in token order."""
        is_media = (
            (input_ids == self.image_token_id)
            | (input_ids == self.audio_token_id)
            | (input_ids == self.video_token_id)
        )

        # Replace placeholder IDs with pad_token_id before embedding lookup
        pad_ids = torch.full_like(input_ids, self.pad_token_id)
        safe_ids = torch.where(is_media, pad_ids, input_ids)
        text_embeds = self.text_model.embed_tokens(safe_ids)

        # Map each media slot to its sequential index 0..K-1 in media_features.
        # Non-media positions before the first media token yield -1, clamped to 0.
        media_idx = torch.cumsum(is_media.to(torch.int32), dim=1) - 1
        media_idx = torch.clamp(media_idx, min=0).to(torch.long)

        gather_idx = media_idx.unsqueeze(-1).expand(-1, -1, self.hidden_size)
        gathered_media = torch.gather(media_features.to(text_embeds.dtype), dim=1, index=gather_idx)

        return torch.where(is_media.unsqueeze(-1), gathered_media, text_embeds)

    def _build_attention_masks(
        self,
        attention_mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Build Core ML-safe 4D additive bidirectional full and sliding-window masks."""
        seq_len = attention_mask.shape[1]
        device = attention_mask.device

        # Key validity mask: (1, 1, 1, N)
        key_valid = attention_mask.to(torch.bool).unsqueeze(1).unsqueeze(2)
        full_mask = (~key_valid).to(dtype) * self.mask_min

        # Bidirectional sliding window: |q - k| <= sliding_window (512) and key is valid
        pos = torch.arange(seq_len, device=device, dtype=torch.int32)
        dist = torch.abs(pos.unsqueeze(1) - pos.unsqueeze(0))
        in_window = (dist <= self.sliding_window).unsqueeze(0).unsqueeze(0)
        sliding_allowed = key_valid & in_window
        sliding_mask = (~sliding_allowed).to(dtype) * self.mask_min

        return {
            "full_attention": full_mask,
            "sliding_attention": sliding_mask,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        media_features: torch.Tensor,
    ) -> torch.Tensor:
        """Run the Shared Backbone and return a `(1, 768)` L2-normalized embedding.

        Args:
            input_ids: `(1, N)` int32 token IDs (including any media placeholder IDs).
            attention_mask: `(1, N)` int32 mask (`1` for valid tokens, `0` for right-padding).
            media_features: `(1, M, 512)` float32 soft tokens from Vision/Audio encoders.
                For text-only calls, pass a dummy `(1, 1, 512)` zero tensor.
        """
        inputs_embeds = self._fuse_media_features(input_ids, media_features)
        per_layer_inputs = self.text_model.ple(inputs_embeds)

        seq_len = input_ids.shape[1]
        position_ids = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0)
        attention_masks = self._build_attention_masks(attention_mask, inputs_embeds.dtype)

        position_embeddings = {
            "full_attention": self.text_model.rotary_emb(inputs_embeds, position_ids, "full_attention"),
            "sliding_attention": self.text_model.rotary_emb(inputs_embeds, position_ids, "sliding_attention"),
        }

        hidden_states = inputs_embeds
        for i, encoder_layer in enumerate(self.text_model.layers):
            layer_type = self.layer_types[i]
            hidden_states = encoder_layer(
                hidden_states,
                per_layer_inputs[:, :, i, :],
                attention_mask=attention_masks[layer_type],
                position_embeddings=position_embeddings[layer_type],
            )

        hidden_states = self.text_model.norm(hidden_states)

        # Masked mean pooling at 512-dim, then linear projection to 768-dim and L2 norm
        mask_f = attention_mask.to(hidden_states.dtype).unsqueeze(-1)
        denom = torch.clamp(mask_f.sum(dim=1), min=1.0)
        pooled = (hidden_states * mask_f).sum(dim=1) / denom
        projected = self.text_model.embedding_projection(pooled)
        return F.normalize(projected, p=2, dim=-1, eps=1e-12)
