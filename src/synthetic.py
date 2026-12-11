"""Deterministic synthetic tensor generators shared by the CPU studies."""
from __future__ import annotations

import numpy as np


class SyntheticGenerator:
    """Deterministic synthetic tensor generator for regime, stress, and scaling studies."""

    @staticmethod
    def gaussian(seed: int, size: int) -> np.ndarray:
        """Generate standard normal float64 weights for complexity benchmarks."""
        return np.random.default_rng(seed).normal(size=size)

    @staticmethod
    def laplace_with_outliers(
        seed: int,
        size: int,
        fraction: float,
        severity: float,
    ) -> np.ndarray:
        """Generate a Laplace(0, 1) tensor with injected tail outliers at ``severity * std``."""
        rng = np.random.default_rng(seed)
        base = rng.laplace(size=size)
        order = rng.permutation(base.size)
        count = round(base.size * fraction)
        tensor = base.copy()
        tail_indices = order[:count]
        tensor[tail_indices] = np.where(base[tail_indices] < 0, -severity, severity) * base.std()
        return tensor

    @staticmethod
    def with_outlier_spike(values: np.ndarray, multiplier: float) -> dict[str, np.ndarray]:
        """Return ``{'original': values, 'outlier': stressed}`` with max-abs scaled by ``multiplier``."""
        outlier = values.copy()
        outlier[np.argmax(np.abs(outlier))] *= multiplier
        return {"original": values, "outlier": outlier}
