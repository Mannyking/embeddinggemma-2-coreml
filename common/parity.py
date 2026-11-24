"""Parity metrics for comparing wrapper and Core ML outputs against PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ParityResult:
    name: str
    cosine_similarity: float
    max_abs_error: float
    mean_abs_error: float

    def format_line(self) -> str:
        return (
            f"{self.name}: cos={self.cosine_similarity:.6f}  "
            f"max_err={self.max_abs_error:.3e}  mean_err={self.mean_abs_error:.3e}"
        )


def compare_embeddings(name: str, reference: np.ndarray, candidate: np.ndarray) -> ParityResult:
    """Compute cosine similarity and elementwise error between two embedding vectors."""
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    cand = np.asarray(candidate, dtype=np.float64).reshape(-1)
    if ref.shape != cand.shape:
        raise ValueError(f"Shape mismatch for {name}: ref={ref.shape} vs cand={cand.shape}")

    denom = np.linalg.norm(ref) * np.linalg.norm(cand)
    cos = float(np.dot(ref, cand) / denom) if denom > 0 else 0.0
    diff = np.abs(ref - cand)
    return ParityResult(
        name=name,
        cosine_similarity=cos,
        max_abs_error=float(diff.max()),
        mean_abs_error=float(diff.mean()),
    )
