"""Symmetric per-tensor quantization and weight-error decomposition."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.ops import ArrayOps, ops_for


@dataclass(frozen=True, slots=True)
class ErrorBreakdown:
    """Orthogonal MSE decomposition accumulated in IEEE-754 float64.

    Satisfies the algebraic identity:
        ``mse_total == mse_clip + mse_round + mse_cross``
    where ``mse_cross == 0`` for unbiased symmetric clipping/rounding on
    ``[-c, c]`` because ``e_clip`` is zero on ``[-c, c]`` and ``e_round`` is
    zero on the boundary ``+-c``.

    Attributes:
        n: Total number of scalar elements accumulated.
        sum_clip: Sum of squared clipping errors ``sum((x - x_clip)^2)``.
        sum_round: Sum of squared rounding errors ``sum((x_clip - x_hat)^2)``.
        sum_cross: Cross term ``2 * sum((x - x_clip) * (x_clip - x_hat))``.
        sum_total: Direct sum of squared total errors ``sum((x - x_hat)^2)``.
        clipped: Number of elements strictly outside ``[-c, c]``.
    """

    n: int
    sum_clip: float
    sum_round: float
    sum_cross: float
    sum_total: float
    clipped: int

    @classmethod
    def empty(cls) -> ErrorBreakdown:
        """Construct an empty zero-element accumulator.

        Returns:
            Zero-initialized ``ErrorBreakdown``.
        """
        return cls(0, 0.0, 0.0, 0.0, 0.0, 0)

    def __add__(self, other: ErrorBreakdown) -> ErrorBreakdown:
        """Combine two disjoint chunk accumulators exactly in float64.

        Args:
            other: Another ``ErrorBreakdown`` instance.

        Returns:
            Combined ``ErrorBreakdown``.
        """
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
        """Export mean squared error metrics as a flat dictionary.

        Returns:
            Dictionary containing decomposition fields.
        """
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
    """Output bundle from symmetric uniform quantization of a tensor.

    Attributes:
        bits: Target bit-width (e.g. 4 or 8).
        threshold: Applied clipping threshold ``c``.
        scale: Quantization step size ``c / qmax``.
        codes: Quantized signed ``int8`` codes.
        restored: Reconstructed float64 tensor.
        breakdown: Orthogonal ``ErrorBreakdown`` for the quantized tensor.
    """

    bits: int
    threshold: float
    scale: float
    codes: Any
    restored: Any
    breakdown: ErrorBreakdown


def qmax_for_bits(bits: int) -> int:
    """Return symmetric signed integer maximum code ``2^(bits - 1) - 1``.

    Args:
        bits: Integer bit-width (``bits >= 2``).

    Returns:
        Maximum positive integer code (7 for INT4, 127 for INT8).
    """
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
    """Quantize a tensor symmetrically at ``threshold`` and decompose its MSE.

    Args:
        values: Input NumPy array or PyTorch tensor.
        bits: Target integer bit-width (e.g. 4 or 8).
        threshold: Positive clipping threshold ``c``.
        bias: Optional pre-rounding bias (non-zero breaks orthogonality for testing).
        ops: Optional explicit ``ArrayOps`` backend; inferred automatically if ``None``.

    Returns:
        ``QuantResult`` containing codes, float64 reconstruction, and ``ErrorBreakdown``.
    """
    backend = ops or ops_for(values)
    qmax = qmax_for_bits(bits)
    clipped, codes, scale = backend.clip_round_int8(values, threshold, qmax, bias=bias)
    restored = backend.dequantize_codes(codes, scale)
    n, s_clip, s_round, s_cross, s_total, n_clipped = backend.chunk_error_sums(
        values, clipped, restored, threshold
    )
    breakdown = ErrorBreakdown(n, s_clip, s_round, s_cross, s_total, n_clipped)
    return QuantResult(bits, float(threshold), scale, codes, restored, breakdown)
