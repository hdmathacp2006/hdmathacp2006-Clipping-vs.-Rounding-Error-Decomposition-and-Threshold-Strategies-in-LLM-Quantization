"""Per-tensor MinMax and weighted histogram threshold selection."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.ops import ArrayOps, TensorStats, ops_for
from src.quantize import QuantResult, qmax_for_bits, quantize_tensor


@dataclass(frozen=True, slots=True)
class ThresholdRequest:
    """Immutable input payload passed to every ``ClipStrategy``.

    Attributes:
        values: Input NumPy array (CPU) or PyTorch tensor (GPU).
        bits: Target integer bit-width (e.g. ``4`` or ``8``).
        stats: Optional precomputed ``TensorStats``.
        chunk_elements: Chunk size for streaming histogram accumulation.
    """

    values: Any
    bits: int
    stats: TensorStats | None = None
    chunk_elements: int = 4_194_304

    def resolved_stats(self, ops: ArrayOps) -> TensorStats:
        """Return cached ``TensorStats`` or compute them via ``ops``.

        Args:
            ops: Backend implementing ``ArrayOps``.

        Returns:
            ``TensorStats`` for ``self.values``.
        """
        return self.stats if self.stats is not None else ops.stats(self.values)


class ClipStrategy(ABC):
    """Abstract base class defining the unified contract for quantization strategies."""

    name: str
    theoretical_complexity: str
    granularity: str = "per_tensor"

    @abstractmethod
    def select(self, request: ThresholdRequest) -> float:
        """Select a non-negative representative clipping threshold ``c`` for ``request``.

        Args:
            request: ``ThresholdRequest`` containing tensor data and bit-width.

        Returns:
            Finite Python ``float`` threshold ``c >= 0.0``.
        """

    def quantize(self, request: ThresholdRequest) -> QuantResult:
        """Quantize ``request.values`` under this strategy and return ``QuantResult``.

        Per-tensor strategies inherit this method directly; group-wise strategies
        override it to apply per-group scales while preserving the same return type.

        Args:
            request: ``ThresholdRequest`` containing tensor data and bit-width.

        Returns:
            ``QuantResult`` containing codes, float64 reconstruction, and ``ErrorBreakdown``.
        """
        backend = ops_for(request.values)
        c = self.select(request)
        return quantize_tensor(request.values, bits=request.bits, threshold=c, ops=backend)


class MinMax(ClipStrategy):
    """Exact per-tensor extremum threshold ``c = max |x|`` with zero clipping error.

    Owner:
        ThanhVien1.
    """

    name: str = "minmax"
    theoretical_complexity: str = "O(n)"
    granularity: str = "per_tensor"

    def select(self, request: ThresholdRequest) -> float:
        """Return ``max |x|`` so that ``mse_clip == 0``.

        Args:
            request: Threshold selection request containing tensor data and bit-width.

        Returns:
            Maximum absolute magnitude ``c >= 0.0`` in ``request.values``.
        """
        return float(request.resolved_stats(ops_for(request.values)).max_abs)


class ClipWeightedHistogramMse(ClipStrategy):
    """Non-parametric 1-pass histogram optimizer with asymmetric clipping penalty.

    Owner:
        ThanhVien3.

    Minimizes ``lambda_clip * MSE_clip(c) + MSE_round(c)`` over ``B`` uniform
    histogram bin edges in ``O(n + B)`` time using suffix sums. Setting
    ``clip_weight > 1`` reflects the empirical LLM finding that clipping salient
    tail weights degrades Perplexity much more severely per unit MSE than
    zero-mean rounding noise.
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
        tail_count, tail_sum, tail_squared_sum = np.pad(
            suffix[:, 1:], ((0, 0), (0, 1))
        )
        clip_sse = tail_squared_sum - 2.0 * candidates * tail_sum + candidates**2 * tail_count
        step = candidates / qmax_for_bits(request.bits)
        round_sse = (total_count - tail_count) * step**2 / 12.0
        score = self.clip_weight * np.maximum(clip_sse, 0.0) + round_sse
        return float(candidates[np.argmin(score)])
