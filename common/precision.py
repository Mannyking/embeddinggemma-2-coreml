"""Core ML compute precision policy keeping RMSNorm, RoPE angles, and reductions in FP32.

Carries forward Fix #1 from ARCHITECTURE_INSIGHTS.md and extends it for 4K-8K context:
1. RMSNorm ops (`pow`, `reduce_mean`, `rsqrt`, `sqrt`, eps `add`) stay in FP32 to avoid
   FP16 overflow on large activations.
2. RoPE angle computation (`pos -> float -> mul(inv_freq) -> concat -> cos/sin`) stays
   in FP32 because FP16 only has 10 mantissa bits and loses angular precision at pos 4K-8K.
3. `reduce_sum` stays in FP32 so masked mean pooling over 4K-8K tokens does not drift.
"""

from __future__ import annotations

import coremltools as ct

FP32_ALWAYS_OP_TYPES = frozenset({"pow", "reduce_mean", "reduce_sum", "rsqrt", "sqrt", "cos", "sin", "cumsum"})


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


def _feeds_trig(op, max_depth: int = 3) -> bool:
    """Return True if `op` feeds directly into a `cos`/`sin` RoPE calculation within `max_depth` hops."""
    if op.op_type not in {"concat", "mul", "cast", "expand_dims", "reshape"}:
        return False
    frontier = [op]
    for _ in range(max_depth):
        next_frontier = []
        for cur in frontier:
            for out in cur.outputs:
                for child in out.child_ops:
                    if child.op_type in {"cos", "sin"}:
                        return True
                    if child.op_type in {"concat", "mul", "cast", "expand_dims", "reshape"}:
                        next_frontier.append(child)
        frontier = next_frontier
        if not frontier:
            break
    return False


def fp16_with_fp32_rmsnorm() -> ct.transform.FP16ComputePrecision:
    """Return a Core ML FP16 compute precision policy keeping RMSNorm, RoPE, and sums in FP32."""

    def op_selector(op) -> bool:
        # Returning True casts the op to FP16; returning False keeps it in FP32.
        if op.op_type in FP32_ALWAYS_OP_TYPES:
            return False
        if _is_norm_eps_add(op):
            return False
        if _feeds_trig(op):
            return False
        return True

    return ct.transform.FP16ComputePrecision(op_selector=op_selector)
