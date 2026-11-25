"""Core ML-friendly PyTorch wrapper for the EmbeddingGemma 2 Vision Encoder (170M).

Implements the standalone Vision Encoder (`Gemma4VisionModel` + `embed_vision`):
    (pixel_values, image_position_ids) -> (1, output_length, 512) soft tokens

Static tiers (pooling_kernel_size = 3, so num_patches = output_length * 9):
    - v70:  630 patches ->  70 soft tokens (fast budget)
    - v140: 1260 patches -> 140 soft tokens (video frames)
    - v280: 2520 patches -> 280 soft tokens (images)

Key Core ML adaptations:
1. No dynamic boolean indexing (`hidden_states[pooler_mask]`): returns fixed-shape
   `(1, output_length, 512)` with padded trailing slots zeroed out. The host takes
   the first `valid_patches // 9` tokens, which match `model.get_image_features` exactly.
2. Static Python-int shapes per tier to avoid traced `aten::Int` nodes.
3. Finite attention blocking value (`MASK_MIN = -30000.0`) so FP16 never overflows.
4. Explicit 2D axial RoPE via static channel slices instead of dynamic `torch.split`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import EmbeddingGemma2Model

MASK_MIN = -30000.0


class VisionWrapper(nn.Module):
    """Standalone Vision Encoder mapping host-side patches + 2D coords to 512-dim soft tokens."""

    def __init__(
        self,
        model: EmbeddingGemma2Model,
        output_length: int = 280,
        mask_min: float = MASK_MIN,
    ) -> None:
        super().__init__()
        if model.vision_tower is None:
            raise ValueError("Model must be loaded with load_vision=True.")

        self.vision_tower = model.vision_tower
        self.embed_vision = model.embed_vision
        self.mask_min = float(mask_min)

        vcfg = model.config.vision_config
        self.hidden_size = int(vcfg.hidden_size)
        self.num_hidden_layers = int(vcfg.num_hidden_layers)
        self.num_attention_heads = int(vcfg.num_attention_heads)
        self.num_key_value_heads = int(vcfg.num_key_value_heads)
        self.head_dim = int(vcfg.head_dim)
        self.pooling_kernel_size = int(vcfg.pooling_kernel_size)
        self.standardize = bool(vcfg.standardize)
        self.root_hidden_size = float(self.hidden_size**0.5)

        self.output_length = int(output_length)
        self.num_patches = self.output_length * (self.pooling_kernel_size**2)

    @staticmethod
    def _rotate_half(x: torch.Tensor, half: int) -> torch.Tensor:
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def _apply_2d_rope(
        self,
        x: torch.Tensor,
        cos_h: torch.Tensor,
        sin_h: torch.Tensor,
        cos_w: torch.Tensor,
        sin_w: torch.Tensor,
    ) -> torch.Tensor:
        """Apply 2D axial RoPE to x of shape (1, num_heads, num_patches, head_dim)."""
        spatial_dim = self.head_dim // 2  # 32
        quarter = spatial_dim // 2  # 16
        x_h = x[..., :spatial_dim]
        x_w = x[..., spatial_dim:]
        y_h = (x_h * cos_h) + (self._rotate_half(x_h, quarter) * sin_h)
        y_w = (x_w * cos_w) + (self._rotate_half(x_w, quarter) * sin_w)
        return torch.cat((y_h, y_w), dim=-1)

    def _compute_2d_rope(
        self,
        pixel_position_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (cos_h, sin_h, cos_w, sin_w) broadcastable to (1, num_heads, num_patches, head_dim // 2)."""
        inv_freq = self.vision_tower.encoder.rotary_emb.inv_freq.to(
            device=pixel_position_ids.device, dtype=torch.float32
        )
        # pixel_position_ids: (1, N, 2) -> freqs: (1, N, 2, 16)
        freqs = pixel_position_ids.to(torch.float32).unsqueeze(-1) * inv_freq
        cos = torch.cos(freqs)
        sin = torch.sin(freqs)

        cos_h = torch.cat((cos[:, :, 0, :], cos[:, :, 0, :]), dim=-1).unsqueeze(1).to(dtype)
        sin_h = torch.cat((sin[:, :, 0, :], sin[:, :, 0, :]), dim=-1).unsqueeze(1).to(dtype)
        cos_w = torch.cat((cos[:, :, 1, :], cos[:, :, 1, :]), dim=-1).unsqueeze(1).to(dtype)
        sin_w = torch.cat((sin[:, :, 1, :], sin[:, :, 1, :]), dim=-1).unsqueeze(1).to(dtype)
        return cos_h, sin_h, cos_w, sin_w

    def _forward_patch_embedder(
        self,
        pixel_values: torch.Tensor,
        pixel_position_ids: torch.Tensor,
        padding_positions: torch.Tensor,
    ) -> torch.Tensor:
        pe = self.vision_tower.patch_embedder
        scaled_pixels = 2.0 * (pixel_values - 0.5)
        hidden_states = pe.input_proj(scaled_pixels)

        clamped = pixel_position_ids.clamp(min=0)
        x_emb = F.embedding(clamped[..., 0], pe.position_embedding_table[0])
        y_emb = F.embedding(clamped[..., 1], pe.position_embedding_table[1])
        pos_emb = x_emb + y_emb
        pos_emb = torch.where(padding_positions.unsqueeze(-1), torch.zeros_like(pos_emb), pos_emb)
        return hidden_states + pos_emb

    def _forward_attention(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        attn_mask: torch.Tensor,
        cos_h: torch.Tensor,
        sin_h: torch.Tensor,
        cos_w: torch.Tensor,
        sin_w: torch.Tensor,
    ) -> torch.Tensor:
        attn = self.vision_tower.encoder.layers[layer_idx].self_attn
        n = self.num_patches
        nh = self.num_attention_heads
        hd = self.head_dim

        q = attn.q_proj(hidden_states).reshape(1, n, nh, hd)
        k = attn.k_proj(hidden_states).reshape(1, n, nh, hd)
        v = attn.v_proj(hidden_states).reshape(1, n, nh, hd)

        q = attn.q_norm(q).transpose(1, 2)
        k = attn.k_norm(k).transpose(1, 2)
        v = attn.v_norm(v).transpose(1, 2)

        q = self._apply_2d_rope(q, cos_h, sin_h, cos_w, sin_w)
        k = self._apply_2d_rope(k, cos_h, sin_h, cos_w, sin_w)

        # scaling == 1.0 because Q, K, and V are all RMSNorm'd
        attn_weights = torch.matmul(q, k.transpose(2, 3)) + attn_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).reshape(1, n, nh * hd)
        return attn.o_proj(attn_output)

    def _forward_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        attn_mask: torch.Tensor,
        cos_h: torch.Tensor,
        sin_h: torch.Tensor,
        cos_w: torch.Tensor,
        sin_w: torch.Tensor,
    ) -> torch.Tensor:
        layer = self.vision_tower.encoder.layers[layer_idx]

        residual = hidden_states
        h = layer.input_layernorm(hidden_states)
        h = self._forward_attention(layer_idx, h, attn_mask, cos_h, sin_h, cos_w, sin_w)
        h = layer.post_attention_layernorm(h)
        hidden_states = residual + h

        residual = hidden_states
        h = layer.pre_feedforward_layernorm(hidden_states)
        h = layer.mlp(h)
        h = layer.post_feedforward_layernorm(h)
        hidden_states = residual + h
        return hidden_states

    def _forward_pooler(
        self,
        hidden_states: torch.Tensor,
        pixel_position_ids: torch.Tensor,
        padding_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """2D spatial average pooling by patch coordinates + sqrt(hidden_size) scaling."""
        k = self.pooling_kernel_size
        k_sq = k * k

        # Zero padded patch hidden states so they contribute nothing when clamped to (0, 0)
        hidden_states = torch.where(
            padding_positions.unsqueeze(-1), torch.zeros_like(hidden_states), hidden_states
        )

        clamped = pixel_position_ids.clamp(min=0)
        max_x = clamped[..., 0].max(dim=-1, keepdim=True)[0] + 1
        kernel_x = torch.div(clamped[..., 0], k, rounding_mode="floor")
        kernel_y = torch.div(clamped[..., 1], k, rounding_mode="floor")
        grid_w = torch.div(max_x, k, rounding_mode="floor")
        kernel_idxs = kernel_x + grid_w * kernel_y

        weights = F.one_hot(kernel_idxs.long(), self.output_length).to(torch.float32) * (1.0 / k_sq)
        pooled = torch.matmul(weights.transpose(1, 2), hidden_states.to(torch.float32))
        pooler_mask = weights.sum(dim=1) > 0.0

        pooled = pooled * self.root_hidden_size
        if self.standardize:
            pooled = (pooled - self.vision_tower.std_bias.float()) * self.vision_tower.std_scale.float()

        return pooled, pooler_mask

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Run standalone vision encoder and multimodal embedder.

        Args:
            pixel_values: `(1, num_patches, 768)` float32 in `[0, 1]`.
            image_position_ids: `(1, num_patches, 2)` int32 `(x, y)` coords, `(-1, -1)` for pad.

        Returns:
            `(1, output_length, 512)` float32 soft tokens (trailing padded slots zeroed).
        """
        padding_positions = torch.logical_and(
            image_position_ids[..., 0] == -1,
            image_position_ids[..., 1] == -1,
        )

        hidden_states = self._forward_patch_embedder(pixel_values, image_position_ids, padding_positions)
        dtype = hidden_states.dtype

        # Bidirectional attention mask: block attending to padded patches
        attn_mask = padding_positions.to(dtype).unsqueeze(1).unsqueeze(2) * self.mask_min

        cos_h, sin_h, cos_w, sin_w = self._compute_2d_rope(image_position_ids, dtype)

        for layer_idx in range(self.num_hidden_layers):
            hidden_states = self._forward_layer(
                layer_idx, hidden_states, attn_mask, cos_h, sin_h, cos_w, sin_w
            )

        pooled, pooler_mask = self._forward_pooler(hidden_states, image_position_ids, padding_positions)
        soft_tokens = self.embed_vision(pooled.to(dtype))
        soft_tokens = torch.where(pooler_mask.unsqueeze(-1), soft_tokens, torch.zeros_like(soft_tokens))
        return soft_tokens
