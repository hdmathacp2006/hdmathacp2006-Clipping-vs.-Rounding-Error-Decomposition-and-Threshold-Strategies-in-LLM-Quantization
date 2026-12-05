"""Four canonical A3 quantization strategies (1 per team member, unified OOP contract).

Strategies:
    1. ``MinMax`` (ThanhVien1): Per-tensor zero-clipping baseline, ``O(n)``.
    2. ``AciqLaplace`` (ThanhVien2): Exact analytical Laplace clipping solving
       ``u * exp(u) = 12 * qmax^2`` via 64-step bisection, ``O(n)``.
    3. ``ClipWeightedHistogramMse`` (ThanhVien3): Non-parametric 1-pass histogram
       optimizer minimizing ``lambda_clip * MSE_clip(c) + MSE_round(c)``, ``O(n + B)``.
    4. ``Group128Quant`` (ThanhVien4): Group-wise ``G=128`` symmetric MinMax
       quantization breaking the 1D per-tensor U-curve, ``O(n)``.
    5. ``Group128Clip`` (ThanhVien4, variant of 4): same groups, but each group picks the
       MSE-optimal clipping ratio ``alpha`` from a grid of ``A`` values, ``O(nA)``.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.ops import ArrayOps, TensorStats, ops_for
from src.quantize import QuantResult, qmax_for_bits, quantize_groupwise, quantize_tensor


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
        raise NotImplementedError("TODO (ThanhVien1): Implement MinMax.select().")


class AciqLaplace(ClipStrategy):
    """Analytical Clipping for Integer Quantization (ACIQ) under Laplace(0, b) prior.

    Owner:
        ThanhVien2.

    For symmetric quantization with step ``Delta = c / qmax``:
        ``MSE(c) = 2 * b^2 * exp(-c / b) + c^2 / (12 * qmax^2)``
    Setting ``dMSE/dc = 0`` with ``u = c / b`` yields the exact transcendental
    optimality condition ``u * exp(u) = 12 * qmax^2``, solved to machine precision
    via 64-step bisection without external libraries.
    """

    name: str = "aciq_laplace"
    theoretical_complexity: str = "O(n)"
    granularity: str = "per_tensor"

    def __init__(self, iterations: int = 64) -> None:
        """Initialize the ACIQ-Laplace bisection solver.

        Args:
            iterations: Number of bisection steps (64 achieves ~1e-16 accuracy).
        """
        if iterations < 8:
            raise ValueError(f"ACIQ bisection requires >= 8 iterations, got {iterations}.")
        self.iterations = int(iterations)

    def optimal_alpha_ratio(self, bits: int) -> float:
        """Solve ``u * exp(u) = 12 * qmax^2`` for ``u = c* / b`` via bisection.

        Args:
            bits: Target integer bit-width.

        Returns:
            Dimensionless optimal clipping ratio ``u = c* / b``.
        """
        raise NotImplementedError("TODO (ThanhVien2): Implement AciqLaplace.optimal_alpha_ratio().")

    def select(self, request: ThresholdRequest) -> float:
        """Return analytical Laplace clipping threshold ``min(u* * b, max |x|)``.

        Args:
            request: Threshold selection request.

        Returns:
            Clipping threshold ``c`` in ``[0.0, max_abs]``.
        """
        raise NotImplementedError("TODO (ThanhVien2): Implement AciqLaplace.select().")


class ClipWeightedHistogramMse(ClipStrategy):
    """Non-parametric 1-pass histogram optimizer with asymmetric clipping penalty.

    Owner:
        ThanhVien3.

    Minimizes ``lambda_clip * MSE_clip(c) + MSE_round(c)`` over ``B`` uniform
    histogram bin edges in ``O(n + B)`` time using suffix sums. A larger penalty favors
    thresholds with smaller estimated tail loss.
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


class Group128Quant(ClipStrategy):
    """Group-wise ``G=128`` symmetric MinMax quantization breaking the per-tensor U-curve.

    Owner:
        ThanhVien4.

    Assigns an independent symmetric scale ``max|x_g| / qmax`` to every contiguous
    block of ``group_size`` elements, eliminating clipping error (``mse_clip == 0``)
    while reducing rounding error by over an order of magnitude at INT4.
    """

    name: str = "group128_quant"
    theoretical_complexity: str = "O(n)"
    granularity: str = "group_128"

    alphas: tuple[float, ...] = (1.0,)

    def __init__(self, group_size: int = 128, scale_dtype: str | None = None) -> None:
        """Initialize the group-wise quantizer.

        Args:
            group_size: Number of contiguous elements sharing one symmetric scale.
            scale_dtype: Storage dtype of the per-group scales (``None`` keeps float64).
        """
        if group_size < 8:
            raise ValueError(f"group_size must be >= 8, got {group_size}.")
        self.group_size = int(group_size)
        self.scale_dtype = scale_dtype

    def select(self, request: ThresholdRequest) -> float:
        """Return the mean group clipping threshold across all ``G=128`` blocks.

        Args:
            request: Threshold selection request.

        Returns:
            Mean group threshold ``E_g[max |x_g|]``.
        """
        return self.quantize(request).threshold

    def quantize(self, request: ThresholdRequest) -> QuantResult:
        """Quantize ``request.values`` in ``group_size`` blocks and return ``QuantResult``.

        Args:
            request: Threshold selection request.

        Returns:
            ``QuantResult`` with exact float64 group-wise ``ErrorBreakdown``.
        """
        result, _ = quantize_groupwise(
            request.values,
            request.bits,
            self.group_size,
            alphas=self.alphas,
            scale_dtype=self.scale_dtype,
        )
        return result


class Group128Clip(Group128Quant):
    """Group-wise ``G=128`` quantization with a per-group MSE-optimal clipping ratio.

    Owner:
        ThanhVien4 (variant of ``Group128Quant``).

    Every group tries ``c_k = alpha * max|x_g|`` for ``alpha`` on a uniform grid in
    ``[alpha_min, 1]`` and keeps the value with the smallest group SSE. ``alpha = 1``
    is always on the grid, so the result is never worse than ``Group128Quant`` in MSE.
    Unlike ``Group128Quant``, ``mse_clip`` can be positive: the clip/round U-curve
    reappears inside each group.
    """

    name: str = "group128_clip"
    theoretical_complexity: str = "O(nA)"
    granularity: str = "group_128"

    def __init__(
        self,
        group_size: int = 128,
        scale_dtype: str | None = None,
        alpha_min: float = 0.5,
        alpha_steps: int = 26,
    ) -> None:
        """Initialize the clipped group-wise quantizer.

        Args:
            group_size: Number of contiguous elements sharing one symmetric scale.
            scale_dtype: Storage dtype of the per-group scales (``None`` keeps float64).
            alpha_min: Smallest clipping ratio on the grid, in ``(0, 1]``.
            alpha_steps: Number of grid points ``A >= 2`` (inclusive of 1.0).
        """
        super().__init__(group_size=group_size, scale_dtype=scale_dtype)
        if not 0.0 < alpha_min <= 1.0 or alpha_steps < 2:
            raise ValueError(f"Need 0 < alpha_min <= 1 and alpha_steps >= 2, got {alpha_min}, {alpha_steps}.")
        self.alphas = tuple(float(a) for a in np.linspace(alpha_min, 1.0, int(alpha_steps)))


STRATEGY_NAMES = (
    MinMax.name,
    AciqLaplace.name,
    ClipWeightedHistogramMse.name,
    Group128Quant.name,
    Group128Clip.name,
)




def build_all_strategies(quant_cfg: dict[str, Any]) -> dict[str, ClipStrategy]:
    """Instantiate the four canonical A3 strategies (one per team member) plus ``Group128Clip``.

    Args:
        quant_cfg: The ``quantization`` section of ``config.yaml``.

    Returns:
        Ordered mapping from canonical method name to ``ClipStrategy`` instance.
    """
    return {
        MinMax.name: MinMax(),
        AciqLaplace.name: AciqLaplace(iterations=int(quant_cfg.get("aciq_iterations", 64))),
        ClipWeightedHistogramMse.name: ClipWeightedHistogramMse(
            bins=int(quant_cfg.get("histogram_bins", 2048)),
            clip_weight=float(quant_cfg.get("clip_weight", 5.0)),
        ),
        Group128Quant.name: Group128Quant(
            group_size=int(quant_cfg.get("group_size", 128)),
            scale_dtype=quant_cfg.get("scale_dtype"),
        ),
        Group128Clip.name: Group128Clip(
            group_size=int(quant_cfg.get("group_size", 128)),
            scale_dtype=quant_cfg.get("scale_dtype"),
            alpha_min=float(quant_cfg.get("group_clip_alpha_min", 0.5)),
            alpha_steps=int(quant_cfg.get("group_clip_alpha_steps", 26)),
        ),
    }
