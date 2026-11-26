"""Core ML-friendly PyTorch wrapper for the EmbeddingGemma 2 Audio Encoder (305.6M).

Implements the standalone Audio Encoder (`Gemma4AudioModel` + `embed_audio`):
    (input_features, input_features_mask) -> (1, mel_frames // 4, 512) soft tokens

Static tiers (all multiples of 48 = 4x subsampling * 12-token local attention chunks):
    - a8:  816 mel frames (up to 8.17 s)  -> 204 soft tokens (17 blocks)
    - a16: 1632 mel frames (up to 16.33 s) -> 408 soft tokens (34 blocks)
    - a30: 3024 mel frames (up to 30.25 s) -> 756 soft tokens (63 blocks)

Key Core ML adaptations:
1. Explicit all-zero bias (`beta = 0`) on the two subsampler LayerNorms (Core ML's
   bias-free `layer_norm` diverges natively after the first audio convolution).
2. Static precomputed integer `context_indices` gather buffer and `(12, 24)` local
   window mask instead of `Tensor.unfold` and dynamic `torch.arange`.
3. Finite attention blocking value (`MASK_MIN = -30000.0`) and FP16-safe gradient
   clipping cap (`65504.0`) instead of `-1e9`, `finfo.min`, and `1e10`.
4. Static Python-int reshapes and explicit `GLU` (`a * sigmoid(b)`) to avoid traced
   `aten::Int` / unsupported MIL ops.
5. Fixed-shape `(1, T_out, 512)` output with trailing padded slots zeroed out
   (mirroring `VisionWrapper`); the host slices the valid token count.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import EmbeddingGemma2Model

MASK_MIN = -30000.0
FP16_SAFE_CLIP = 65504.0

AUDIO_TIERS: dict[str, int] = {
    "a8": 816,
    "a16": 1632,
    "a30": 3024,
}


class AudioWrapper(nn.Module):
    """Standalone Audio Encoder mapping padded mel spectrograms to 512-dim soft tokens."""

    def __init__(
        self,
        model: EmbeddingGemma2Model,
        mel_frames: int = 816,
        mask_min: float = MASK_MIN,
    ) -> None:
        super().__init__()
        if model.audio_tower is None:
            raise ValueError("Model must be loaded with load_audio=True.")

        self.audio_tower = model.audio_tower
        self.embed_audio = model.embed_audio
        self.mask_min = float(mask_min)

        acfg = model.config.audio_config
        self.hidden_size = int(acfg.hidden_size)
        self.num_hidden_layers = int(acfg.num_hidden_layers)
        self.num_heads = int(acfg.num_attention_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.chunk_size = int(acfg.attention_chunk_size)
        self.max_past_horizon = int(acfg.attention_context_left) - 1
        self.max_future_horizon = int(acfg.attention_context_right)
        self.context_size = self.chunk_size + self.max_past_horizon + self.max_future_horizon
        self.rms_norm_eps = float(acfg.rms_norm_eps)
        self.residual_weight = float(acfg.residual_weight)
        self.softcap = float(acfg.attention_logit_cap)
        self.grad_clip = float(min(acfg.gradient_clipping, FP16_SAFE_CLIP))
        self.conv_left_pad = int(acfg.conv_kernel_size) - 1

        self.q_scale = (self.head_dim**-0.5) / math.log(2)
        self.k_scale = math.log(1 + math.e) / math.log(2)

        stride_unit = 4 * self.chunk_size  # 48 frames = 4x subsampling * 12-token chunks
        if mel_frames <= 0 or mel_frames % stride_unit != 0:
            raise ValueError(f"mel_frames must be a positive multiple of {stride_unit}, got {mel_frames}.")

        self.mel_frames = int(mel_frames)
        self.output_length = self.mel_frames // 4
        self.num_blocks = self.output_length // self.chunk_size

        # Explicit all-zero biases for subsampler LayerNorms (Core ML parity fix).
        self.subsampler_c0 = int(acfg.subsampling_conv_channels[0])
        self.subsampler_c1 = int(acfg.subsampling_conv_channels[1])
        self.register_buffer("subsampler_norm0_bias", torch.zeros(self.subsampler_c0, dtype=torch.float32), persistent=False)
        self.register_buffer("subsampler_norm1_bias", torch.zeros(self.subsampler_c1, dtype=torch.float32), persistent=False)

        # Precompute constant sinusoidal relative positional encoding: (1, 13, hidden_size).
        rel_pos = self._build_rel_pos_embed()
        self.register_buffer("rel_pos_embed", rel_pos, persistent=False)

        # Static gather indices replacing `unfold` over left-padded (T_out + max_past_horizon) sequence.
        # For block b in [0, num_blocks), window positions are b*chunk_size + [0 .. context_size - 1].
        block_starts = torch.arange(self.num_blocks, dtype=torch.int32) * self.chunk_size
        offsets = torch.arange(self.context_size, dtype=torch.int32)
        context_indices = (block_starts[:, None] + offsets[None, :]).reshape(-1)
        self.register_buffer("context_indices", context_indices, persistent=False)

        # Static local window validity mask of shape (1, 1, 1, chunk_size, context_size).
        # For query offset i in [0..11] and context offset c in [0..23],
        # relative distance q - k = i + max_past_horizon - c; upstream
        # `sliding_window_mask_function((12, 0))` uses strict `< 12`, so valid iff 0 <= q - k < max_past_horizon.
        q_pos = torch.arange(self.chunk_size, dtype=torch.int32)[:, None]
        c_pos = torch.arange(self.context_size, dtype=torch.int32)[None, :]
        rel_dist = q_pos + self.max_past_horizon - c_pos
        window_allowed = (rel_dist >= 0) & (rel_dist < self.max_past_horizon)
        self.register_buffer("window_allowed", window_allowed[None, None, None, :, :], persistent=False)

    def _build_rel_pos_embed(self) -> torch.Tensor:
        inv_timescales = self.audio_tower.rel_pos_enc.inv_timescales.detach().to(torch.float32)
        position_ids = torch.arange(self.context_size // 2, -1, -1, dtype=torch.float32)[..., None]
        scaled_time = position_ids * inv_timescales
        return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=-1)

    def _forward_subsampler(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sub = self.audio_tower.subsample_conv_projection
        dtype = input_features.dtype

        # (1, T, 128) -> (1, 1, T, 128)
        x = input_features.unsqueeze(1)
        mask = input_features_mask.to(dtype)

        # Layer 0: stride-2 Conv2d + explicit zero-bias LayerNorm + ReLU
        x = x * mask[:, None, :, None]
        x = sub.layer0.conv(x)
        x = F.layer_norm(
            x.permute(0, 2, 3, 1),
            (self.subsampler_c0,),
            weight=sub.layer0.norm.weight,
            bias=self.subsampler_norm0_bias.to(dtype),
            eps=self.rms_norm_eps,
        ).permute(0, 3, 1, 2)
        x = F.relu(x)
        mask = mask[:, ::2]

        # Layer 1: stride-2 Conv2d + explicit zero-bias LayerNorm + ReLU
        x = x * mask[:, None, :, None]
        x = sub.layer1.conv(x)
        x = F.layer_norm(
            x.permute(0, 2, 3, 1),
            (self.subsampler_c1,),
            weight=sub.layer1.norm.weight,
            bias=self.subsampler_norm1_bias.to(dtype),
            eps=self.rms_norm_eps,
        ).permute(0, 3, 1, 2)
        x = F.relu(x)
        mask = mask[:, ::2]  # (1, output_length)

        # (1, 32, T/4, 32) -> (1, T/4, 1024) -> Linear(1024 -> 1024)
        x = x.permute(0, 2, 3, 1).contiguous().reshape(1, self.output_length, -1)
        x = sub.input_proj_linear(x)
        return x, mask

    def _build_blocked_attn_bias(self, output_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Build additive 5D blocked attention bias (1, 1, num_blocks, chunk_size, context_size)."""
        # Pad mask on left by max_past_horizon zeros so out-of-bounds past slots are invalid.
        valid_1d = output_mask > 0.5  # (1, output_length)
        padded_valid = F.pad(valid_1d, (self.max_past_horizon, self.max_future_horizon), value=False)
        # Gather context validity for every block using static integer indices.
        ctx_valid = torch.index_select(padded_valid, 1, self.context_indices).reshape(
            1, 1, self.num_blocks, 1, self.context_size
        )
        allowed = torch.logical_and(self.window_allowed, ctx_valid)
        blocked = torch.logical_not(allowed)
        return blocked.to(dtype) * self.mask_min

    def _forward_ffn(self, ffn: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        x = torch.clamp(hidden_states, -self.grad_clip, self.grad_clip)
        x = ffn.pre_layer_norm(x)
        x = ffn.ffw_layer_1(x)
        x = F.silu(x)
        x = ffn.ffw_layer_2(x)
        x = torch.clamp(x, -self.grad_clip, self.grad_clip)
        x = ffn.post_layer_norm(x)
        return residual + x * self.residual_weight

    def _forward_attention(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        pos_embed: torch.Tensor,
        attn_bias: torch.Tensor,
    ) -> torch.Tensor:
        q = attn.q_proj(hidden_states).reshape(1, self.output_length, self.num_heads, self.head_dim)
        k = attn.k_proj(hidden_states).reshape(1, self.output_length, self.num_heads, self.head_dim)
        v = attn.v_proj(hidden_states).reshape(1, self.output_length, self.num_heads, self.head_dim)

        q = q * (self.q_scale * F.softplus(attn.per_dim_scale))
        k = k * self.k_scale

        # Queries into non-overlapping blocks: (1, num_heads, num_blocks, chunk_size, head_dim)
        q_blk = q.reshape(1, self.num_blocks, self.chunk_size, self.num_heads, self.head_dim).permute(0, 3, 1, 2, 4)

        # Keys & Values into overlapping context windows via left-pad + static index_select (no unfold).
        k_pad = F.pad(k, (0, 0, 0, 0, self.max_past_horizon, self.max_future_horizon))
        v_pad = F.pad(v, (0, 0, 0, 0, self.max_past_horizon, self.max_future_horizon))
        k_ctx = torch.index_select(k_pad, 1, self.context_indices).reshape(
            1, self.num_blocks, self.context_size, self.num_heads, self.head_dim
        )
        v_ctx = torch.index_select(v_pad, 1, self.context_indices).reshape(
            1, self.num_blocks, self.context_size, self.num_heads, self.head_dim
        )

        # Content attention logits: (1, num_heads, num_blocks, chunk_size, context_size)
        matrix_ac = torch.matmul(q_blk, k_ctx.permute(0, 3, 1, 4, 2))

        # Relative positional logits + static rel_shift.
        pos_len = self.context_size // 2 + 1  # 13
        rel_k = attn.relative_k_proj(pos_embed).reshape(pos_len, self.num_heads, self.head_dim)
        q_flat = q_blk.reshape(1, self.num_heads, self.output_length, self.head_dim)
        matrix_bd = torch.matmul(q_flat, rel_k.permute(1, 2, 0)).reshape(
            1, self.num_heads, self.num_blocks, self.chunk_size, pos_len
        )
        # _rel_shift with static ints: pad last dim 13 -> 25, flatten 12*25=300, slice :288, reshape (12, 24).
        matrix_bd = F.pad(matrix_bd, (0, self.context_size + 1 - pos_len))
        matrix_bd = matrix_bd.reshape(1, self.num_heads, self.num_blocks, self.chunk_size * (self.context_size + 1))
        matrix_bd = matrix_bd[:, :, :, : self.chunk_size * self.context_size].reshape(
            1, self.num_heads, self.num_blocks, self.chunk_size, self.context_size
        )

        # Combine, tanh softcap, apply finite additive mask, softmax.
        logits = matrix_ac + matrix_bd
        logits = torch.tanh(logits / self.softcap) * self.softcap
        logits = logits + attn_bias
        probs = F.softmax(logits, dim=-1)

        out = torch.matmul(probs, v_ctx.permute(0, 3, 1, 2, 4))
        out = out.permute(0, 2, 3, 1, 4).reshape(1, self.output_length, self.hidden_size)
        return attn.post(out)

    def _forward_lconv1d(self, lconv: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        x = lconv.pre_layer_norm(hidden_states)
        x = lconv.linear_start(x)
        # Explicit GLU: a * sigmoid(b)
        x = x[..., : self.hidden_size] * torch.sigmoid(x[..., self.hidden_size :])
        # Causal depthwise Conv1d
        x = x.transpose(1, 2)
        x = F.pad(x, (self.conv_left_pad, 0))
        x = F.conv1d(x, lconv.depthwise_conv1d.weight, bias=None, stride=1, padding=0, dilation=1, groups=self.hidden_size)
        x = x.transpose(1, 2)
        x = torch.clamp(x, -self.grad_clip, self.grad_clip)
        x = lconv.conv_norm(x)
        x = F.silu(x)
        x = lconv.linear_end(x)
        return residual + x

    def forward(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode padded mel spectrogram into fixed-shape (1, output_length, 512) soft tokens.

        Args:
            input_features: `(1, mel_frames, 128)` float32 log-mel spectrogram (right-padded).
            input_features_mask: `(1, mel_frames)` int32 mask (`1` = valid frame, `0` = pad).

        Returns:
            `(1, mel_frames // 4, 512)` soft tokens ready for Backbone `media_features`,
            with padded trailing slots zeroed out.
        """
        dtype = input_features.dtype
        hidden_states, output_mask = self._forward_subsampler(input_features, input_features_mask)
        pos_embed = self.rel_pos_embed.to(dtype)
        attn_bias = self._build_blocked_attn_bias(output_mask, dtype)

        for layer in self.audio_tower.layers:
            hidden_states = self._forward_ffn(layer.feed_forward1, hidden_states)
            residual = hidden_states
            x = torch.clamp(hidden_states, -self.grad_clip, self.grad_clip)
            x = layer.norm_pre_attn(x)
            x = self._forward_attention(layer.self_attn, x, pos_embed, attn_bias)
            x = torch.clamp(x, -self.grad_clip, self.grad_clip)
            x = layer.norm_post_attn(x)
            hidden_states = residual + x
            hidden_states = self._forward_lconv1d(layer.lconv1d, hidden_states)
            hidden_states = self._forward_ffn(layer.feed_forward2, hidden_states)
            hidden_states = torch.clamp(hidden_states, -self.grad_clip, self.grad_clip)
            hidden_states = layer.norm_out(hidden_states)

        hidden_states = self.audio_tower.output_proj(hidden_states)
        soft_tokens = self.embed_audio(inputs_embeds=hidden_states)

        # Zero out padded trailing soft tokens so host can cleanly slice valid_tokens.
        return soft_tokens * output_mask.unsqueeze(-1)
