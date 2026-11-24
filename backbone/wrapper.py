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

        # Cache layer type order and per-layer attention geometry as plain Python constants
        self.layer_types = list(cfg.text_config.layer_types)
        self.num_hidden_layers = cfg.text_config.num_hidden_layers
        self.num_attention_heads = cfg.text_config.num_attention_heads
        self.hidden_size_per_layer_input = cfg.text_config.hidden_size_per_layer_input
        self.layer_head_dims = [
            cfg.text_config.per_layer_config[i].head_dim for i in range(self.num_hidden_layers)
        ]
        self.layer_kv_heads = [
            cfg.text_config.per_layer_config[i].num_key_value_heads for i in range(self.num_hidden_layers)
        ]

    @staticmethod
    def _rotate_half(x: torch.Tensor, half: int) -> torch.Tensor:
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def _forward_ple(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Projection-only PLE using static-rank `-1` reshape (avoids traced `prim::Int`)."""
        ple = self.text_model.ple
        proj = ple.per_layer_model_projection(inputs_embeds) * ple.per_layer_model_projection_scale
        proj = proj.reshape(1, -1, self.num_hidden_layers, self.hidden_size_per_layer_input)
        return ple.per_layer_projection_norm(proj)

    def _forward_attention(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Bidirectional GQA with Q/K/V RMSNorm and RoPE using Core ML-safe `-1` reshapes."""
        attn = self.text_model.layers[layer_idx].self_attn
        num_q = self.num_attention_heads
        num_kv = self.layer_kv_heads[layer_idx]
        head_dim = self.layer_head_dims[layer_idx]
        n_rep = num_q // num_kv

        q = attn.q_proj(hidden_states).reshape(1, -1, num_q, head_dim).transpose(1, 2)
        k = attn.k_proj(hidden_states).reshape(1, -1, num_kv, head_dim).transpose(1, 2)
        v = attn.v_proj(hidden_states).reshape(1, -1, num_kv, head_dim).transpose(1, 2)

        q = attn.q_norm(q)
        k = attn.k_norm(k)
        v = attn.v_norm(v)

        cos_u = cos.unsqueeze(1)
        sin_u = sin.unsqueeze(1)
        half = head_dim // 2
        q = (q * cos_u) + (self._rotate_half(q, half) * sin_u)
        k = (k * cos_u) + (self._rotate_half(k, half) * sin_u)

        if n_rep > 1:
            k = k.unsqueeze(2).expand(1, num_kv, n_rep, -1, head_dim).reshape(1, num_q, -1, head_dim)
            v = v.unsqueeze(2).expand(1, num_kv, n_rep, -1, head_dim).reshape(1, num_q, -1, head_dim)

        # scaling == 1.0 because Q, K, and V are all RMSNorm'd
        attn_weights = torch.matmul(q, k.transpose(2, 3)) + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).reshape(1, -1, num_q * head_dim)
        return attn.o_proj(attn_output)

    def _forward_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor,
        attention_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Single bidirectional encoder layer: Attention -> MLP -> PLE block -> layer_scalar."""
        layer = self.text_model.layers[layer_idx]

        residual = hidden_states
        h = layer.input_layernorm(hidden_states)
        h = self._forward_attention(layer_idx, h, attention_mask, cos, sin)
        h = layer.post_attention_layernorm(h)
        hidden_states = residual + h

        residual = hidden_states
        h = layer.pre_feedforward_layernorm(hidden_states)
        h = layer.mlp(h)
        h = layer.post_feedforward_layernorm(h)
        hidden_states = residual + h

        hidden_states = layer.ple_block(hidden_states, per_layer_input)
        return hidden_states * layer.layer_scalar

    def _fuse_media_features(
        self,
        input_ids: torch.Tensor,
        media_features: torch.Tensor,
    ) -> torch.Tensor:
        """Look up token embeddings and overwrite media placeholder slots in token order."""
        is_media = torch.logical_or(
            torch.logical_or(input_ids == self.image_token_id, input_ids == self.audio_token_id),
            input_ids == self.video_token_id,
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
        pos: torch.Tensor,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Build Core ML-safe 4D additive bidirectional full and sliding-window masks."""
        # Key validity mask: (1, 1, 1, N)
        key_valid = attention_mask.to(torch.bool).unsqueeze(1).unsqueeze(2)
        full_mask = torch.logical_not(key_valid).to(dtype) * self.mask_min

        # Bidirectional sliding window: |q - k| <= sliding_window (512) and key is valid
        dist = torch.abs(pos.unsqueeze(1) - pos.unsqueeze(0))
        in_window = (dist <= self.sliding_window).unsqueeze(0).unsqueeze(0)
        sliding_allowed = torch.logical_and(key_valid, in_window)
        sliding_mask = torch.logical_not(sliding_allowed).to(dtype) * self.mask_min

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
        per_layer_inputs = self._forward_ple(inputs_embeds)

        # Use exact 0..N-1 positions (avoiding ANE FP16 cumsum saturation at 2048)
        # while anchoring to a runtime-zero tensor so Core ML does not constant-fold
        # the (N, N) sliding-window matrix into weight.bin (+128 MB on disk, +1 GB RAM).
        seq_len = input_ids.shape[1]
        pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.int32)
        runtime_zero = (attention_mask[0] < 0).to(torch.int32)
        pos_runtime = pos + runtime_zero
        position_ids = pos_runtime.to(torch.long).unsqueeze(0)
        attention_masks = self._build_attention_masks(attention_mask, pos_runtime, inputs_embeds.dtype)

        position_embeddings = {
            "full_attention": self.text_model.rotary_emb(inputs_embeds, position_ids, "full_attention"),
            "sliding_attention": self.text_model.rotary_emb(inputs_embeds, position_ids, "sliding_attention"),
        }

        hidden_states = inputs_embeds
        for i in range(self.num_hidden_layers):
            layer_type = self.layer_types[i]
            cos, sin = position_embeddings[layer_type]
            hidden_states = self._forward_layer(
                i,
                hidden_states,
                per_layer_inputs[:, :, i, :],
                attention_masks[layer_type],
                cos,
                sin,
            )

        hidden_states = self.text_model.norm(hidden_states)

        # Masked mean pooling at 512-dim, then linear projection to 768-dim and L2 norm
        mask_f = attention_mask.to(hidden_states.dtype).unsqueeze(-1)
        denom = torch.clamp(mask_f.sum(dim=1), min=1.0)
        pooled = (hidden_states * mask_f).sum(dim=1) / denom
        projected = self.text_model.embedding_projection(pooled)
        return F.normalize(projected, p=2, dim=-1, eps=1e-12)
