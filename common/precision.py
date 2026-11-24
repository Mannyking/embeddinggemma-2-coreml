"""Core ML compute precision policy keeping RMSNorm ops in FP32 inside FP16 models.

Carries forward Fix #1 from ARCHITECTURE_INSIGHTS.md:
Vision/audio/text activations squared inside RMSNorm can overflow FP16's 65,504 ceiling.
Keeping `pow`, `reduce_mean`, `rsqrt`, `sqrt`, and norm-epsilon `add` ops in FP32 while
running the rest of the graph in FP16 preserves >0.9994 cosine parity vs. F32 baselines.
"""

from __future__ import annotations

import coremltools as ct

FP32_NORM_OP_TYPES = frozenset({"pow", "reduce_mean", "rsqrt", "sqrt"})


def _is_norm_eps_add(op) -> bool:
    """Detect the small-epsilon `add` inside RMSNorm / L2 norm (`mean_sq + 1e-6`)."""
    if op.op_type != "add":
        return False
    for inp in (op.x, op.y):
        val = getattr(inp, "val", None)
        if val is not None and val.size == 1:
            scalar = float(val.reshape(()))
            if 0.0 < scalar <= 1e-4:
                return True
    return False


def fp16_with_fp32_rmsnorm() -> ct.transform.FP16ComputePrecision:
    """Return a Core ML FP16 compute precision policy that keeps RMSNorm ops in FP32."""

    def op_selector(op) -> bool:
        # Returning True casts the op to FP16; returning False keeps it in FP32.
        if op.op_type in FP32_NORM_OP_TYPES:
            return False
        if _is_norm_eps_add(op):
            return False
        return True

    return ct.transform.FP16ComputePrecision(op_selector=op_selector)
