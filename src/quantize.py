"""Symmetric & asymmetric uniform quantization and orthogonal MSE decomposition."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.ops import NUMPY_OPS, ArrayOps, ops_for


@dataclass(frozen=True, slots=True)
class ErrorBreakdown:
    """Orthogonal MSE decomposition accumulated in IEEE-754 float64.

    Satisfies the algebraic identity:
        ``mse_total == mse_clip + mse_round + mse_cross``
    where ``mse_cross == 0`` for unbiased symmetric clipping/rounding on
    ``[-c, c]`` because ``e_clip`` is zero on ``[-c, c]`` and ``e_round`` is
    zero on the boundary ``+-c``.
    """

    n: int
    sum_clip: float
    sum_round: float
    sum_cross: float
    sum_total: float
    clipped: int

    @classmethod
    def empty(cls) -> ErrorBreakdown:
        """Construct an empty zero-element accumulator."""
        return cls(0, 0.0, 0.0, 0.0, 0.0, 0)

    def __add__(self, other: ErrorBreakdown) -> ErrorBreakdown:
        """Combine two disjoint chunk accumulators exactly in float64."""
        return ErrorBreakdown(
            n=self.n + other.n,
            sum_clip=self.sum_clip + other.sum_clip,
            sum_round=self.sum_round + other.sum_round,
            sum_cross=self.sum_cross + other.sum_cross,
            sum_total=self.sum_total + other.sum_total,
            clipped=self.clipped + other.clipped,
        )

    @property
    def mse_clip(self) -> float:
        """Mean squared clipping error."""
        return self.sum_clip / self.n if self.n else 0.0

    @property
    def mse_round(self) -> float:
        """Mean squared rounding error."""
        return self.sum_round / self.n if self.n else 0.0

    @property
    def mse_cross(self) -> float:
        """Mean cross-error term ``2 * E[e_clip * e_round]``."""
        return self.sum_cross / self.n if self.n else 0.0

    @property
    def mse_total(self) -> float:
        """Mean squared total quantization error."""
        return self.sum_total / self.n if self.n else 0.0

    @property
    def clip_fraction(self) -> float:
        """Fraction of elements clipped outside ``[-c, c]``."""
        return self.clipped / self.n if self.n else 0.0

    @property
    def identity_residual(self) -> float:
        """Absolute algebraic residual ``|mse_total - (mse_clip + mse_round + mse_cross)|``."""
        return abs(self.mse_total - (self.mse_clip + self.mse_round + self.mse_cross))

    @property
    def dominant_source(self) -> str:
        """Return whether ``clip`` or ``round`` contributes the larger MSE share."""
        return "clip" if self.mse_clip > self.mse_round else "round"

    def to_row(self) -> dict[str, Any]:
        """Export mean squared error metrics as a flat dictionary."""
        return {
            "n": self.n,
            "mse_clip": self.mse_clip,
            "mse_round": self.mse_round,
            "mse_cross": self.mse_cross,
            "mse_total": self.mse_total,
            "clip_fraction": self.clip_fraction,
            "identity_residual": self.identity_residual,
            "dominant_source": self.dominant_source,
        }


@dataclass(frozen=True, slots=True)
class QuantResult:
    """Output bundle from symmetric or asymmetric uniform quantization of a tensor."""

    bits: int
    threshold: float
    scale: float
    codes: Any
    restored: Any
    breakdown: ErrorBreakdown


def qmax_for_bits(bits: int) -> int:
    """Return symmetric signed integer maximum code ``2^(bits - 1) - 1``."""
    if bits < 2:
        raise ValueError(f"Bit-width must be >= 2, got {bits}.")
    return (1 << (bits - 1)) - 1


def quantize_tensor(
    values: Any,
    bits: int,
    threshold: float,
    bias: float = 0.0,
    ops: ArrayOps | None = None,
) -> QuantResult:
    """Quantize a tensor symmetrically at ``threshold`` and decompose its MSE."""
    backend = ops or ops_for(values)
    qmax = qmax_for_bits(bits)
    clipped, codes, scale = backend.clip_round_int8(values, threshold, qmax, bias=bias)
    restored = backend.dequantize_codes(codes, scale)
    n, s_clip, s_round, s_cross, s_total, n_clipped = backend.chunk_error_sums(
        values, clipped, restored, threshold
    )
    breakdown = ErrorBreakdown(n, s_clip, s_round, s_cross, s_total, n_clipped)
    return QuantResult(bits, float(threshold), scale, codes, restored, breakdown)


def quantize_groupwise(
    values: Any,
    bits: int,
    group_size: int = 128,
    *,
    percentile: float = 1.0,
    thresholds: Any | None = None,
    ops: ArrayOps | None = None,
) -> tuple[QuantResult, Any]:
    """Quantize a tensor with one symmetric scale per contiguous group."""
    if group_size < 1:
        raise ValueError("Group size must be positive")
    qmax_for_bits(bits)
    backend = ops or ops_for(values)
    codes, restored, scales, mean_thresh, mean_scale, sums = backend.quantize_groupwise_sym(
        values,
        bits,
        group_size,
        percentile=percentile,
        thresholds=thresholds,
    )
    breakdown = ErrorBreakdown(*sums)
    return QuantResult(bits, mean_thresh, mean_scale, codes, restored, breakdown), scales


def quantize_groupwise_numpy(
    values: Any,
    bits: int,
    group_size: int,
    *,
    percentile: float = 1.0,
    thresholds: Any | None = None,
) -> tuple[QuantResult, Any]:
    """Quantize consecutive groups on the NumPy backend; exclude final-group padding."""
    return quantize_groupwise(
        values,
        bits,
        group_size,
        percentile=percentile,
        thresholds=thresholds,
        ops=NUMPY_OPS,
    )


def quantize_groupwise_asym(
    values: Any,
    bits: int,
    group_size: int = 128,
    *,
    percentile: float = 1.0,
    ops: ArrayOps | None = None,
) -> tuple[QuantResult, Any, Any]:
    """Quantize a tensor asymmetrically with ``(scale, zero_point)`` per contiguous group."""
    if group_size < 1:
        raise ValueError("Group size must be positive")
    backend = ops or ops_for(values)
    codes, restored, scales, zp_u8, mean_thresh, mean_scale, sums = backend.quantize_groupwise_asym(
        values,
        bits,
        group_size,
        percentile=percentile,
    )
    breakdown = ErrorBreakdown(*sums)
    return QuantResult(bits, mean_thresh, mean_scale, codes, restored, breakdown), scales, zp_u8
