"""TV3 historical histogram optimizer kept for lambda_pair and reversal studies."""
from __future__ import annotations

import numpy as np

from src.ops import ops_for
from src.quantize import qmax_for_bits
from src.strategy_base import ClipStrategy, ThresholdRequest


class ClipWeightedHistogramMse(ClipStrategy):
    """Non-parametric 1-pass histogram optimizer with asymmetric clipping penalty.

    Minimizes ``lambda_clip * MSE_clip(c) + MSE_round(c)`` over ``B`` uniform
    histogram bin edges in ``O(n + B)`` time using suffix sums.
    """

    name: str = "clip_weighted_hist"
    theoretical_complexity: str = "O(n + B)"
    granularity: str = "per_tensor"

    def __init__(self, bins: int = 2048, clip_weight: float = 5.0) -> None:
        """Initialize the clip-weighted histogram selector.

        Args:
            bins: Number of uniform bins over ``[0, max |x|]``.
            clip_weight: Multiplier ``lambda_clip > 0`` penalizing clipping MSE.
        """
        if bins < 16:
            raise ValueError(f"Histogram bins must be >= 16, got {bins}.")
        if clip_weight <= 0.0:
            raise ValueError(f"clip_weight must be > 0, got {clip_weight}.")
        self.bins = int(bins)
        self.clip_weight = float(clip_weight)

    def select(self, request: ThresholdRequest) -> float:
        """Select bin-edge threshold minimizing ``clip_weight * MSE_clip + MSE_round``.

        Args:
            request: Threshold selection request.

        Returns:
            Optimal histogram threshold ``c >= 0.0``.
        """
        backend = ops_for(request.values)
        if request.resolved_stats(backend).max_abs <= 0.0:
            return 0.0

        counts, edges = backend.abs_histogram(
            request.values,
            bins=self.bins,
            chunk_elements=request.chunk_elements,
        )
        total_count = counts.sum()
        if total_count <= 0.0 or edges[-1] <= 0.0:
            return 0.0

        candidates = edges[1:]
        centers = (edges[:-1] + candidates) * 0.5
        moments = np.stack((counts, counts * centers, counts * centers**2))

        # At a bin's right edge, the tail begins with the next bin.
        suffix = np.cumsum(moments[:, ::-1], axis=1)[:, ::-1]
        tail_count, tail_sum, tail_squared_sum = np.pad(suffix[:, 1:], ((0, 0), (0, 1)))
        clip_sse = tail_squared_sum - 2.0 * candidates * tail_sum + candidates**2 * tail_count
        step = candidates / qmax_for_bits(request.bits)
        round_sse = (total_count - tail_count) * step**2 / 12.0
        score = self.clip_weight * np.maximum(clip_sse, 0.0) + round_sse
        return float(candidates[np.argmin(score)])

    def __repr__(self) -> str:
        """Return an unambiguous representation including bin count and penalty."""
        return f"ClipWeightedHistogramMse(bins={self.bins}, clip_weight={self.clip_weight})"
