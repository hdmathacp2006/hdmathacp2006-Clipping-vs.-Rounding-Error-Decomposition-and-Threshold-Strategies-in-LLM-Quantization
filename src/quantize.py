"""Symmetric uniform quantization, IEEE-754 format specs, and error decomposition."""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.ops import ArrayOps, ops_for


@dataclass(frozen=True, slots=True)
class FormatSpec:
    """Numerical precision specification for floating-point and integer formats.

    Attributes:
        name: Canonical format name (e.g. ``FP32``, ``BF16``, ``INT8``, ``INT4``).
        bits: Storage bit-width per scalar element.
        mantissa_bits: Significand bits (0 for integer formats).
        eps_mach: Machine epsilon or half-step resolution indicator.
        max_representable: Maximum finite representable magnitude.
    """

    name: str
    bits: int
    exponent_bits: int
    mantissa_bits: int
    eps_mach: float
    max_representable: float

    def to_row(self) -> dict[str, Any]:
        """Serialize format metadata into a flat CSV-compatible dictionary.

        Returns:
            Dictionary of format specifications.
        """
        return {
            "format": self.name,
            "bits": self.bits,
            "exponent_bits": self.exponent_bits,
            "mantissa_bits": self.mantissa_bits,
            "eps_mach": self.eps_mach,
            "max_representable": self.max_representable,
        }


FORMAT_SPECS: tuple[FormatSpec, ...] = (
    FormatSpec("FP32", 32, 8, 23, float(np.finfo(np.float32).eps), float(np.finfo(np.float32).max)),
    FormatSpec("FP16", 16, 5, 10, float(np.finfo(np.float16).eps), float(np.finfo(np.float16).max)),
    FormatSpec("BF16", 16, 8, 7, float(2.0**-7), float(3.3895313892515355e38)),
    FormatSpec("INT8", 8, 0, 0, float(1.0 / 127.0), 127.0),
    FormatSpec("INT4", 4, 0, 0, float(1.0 / 7.0), 7.0),
)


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


def bf16_to_float64(raw_u16: np.ndarray) -> np.ndarray:
    """Decode raw ``uint16`` BF16 bit patterns into exact IEEE-754 ``float64``.

    Args:
        raw_u16: NumPy array of ``uint16`` BF16 bit patterns.

    Returns:
        Decoded ``float64`` NumPy array with identical shape.
    """
    u32 = raw_u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).astype(np.float64)


def load_fixture_tensor(fixture_dir: Any) -> np.ndarray:
    return np.load(Path(fixture_dir) / "weights.npy", allow_pickle=False).astype(np.float64)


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


def quantize_per_channel(
    matrix: np.ndarray,
    bits: int,
    thresholds: np.ndarray,
) -> ErrorBreakdown:
    """Quantize a 2D weight matrix row-by-row (per-output-channel) in float64.

    Args:
        matrix: 2D float64 matrix of shape ``(out_features, in_features)``.
        bits: Target integer bit-width.
        thresholds: 1D array of positive thresholds of length ``out_features``.

    Returns:
        Aggregated ``ErrorBreakdown`` summed across all output channels.
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or len(thresholds) != arr.shape[0]:
        raise ValueError("Per-channel quantization requires 2D matrix and one threshold per row.")
    total = ErrorBreakdown.empty()
    for row, c in zip(arr, thresholds, strict=True):
        total = total + quantize_tensor(row, bits=bits, threshold=float(c)).breakdown
    return total


def quantize_groupwise_torch(values: Any, bits: int, group_size: int) -> tuple[QuantResult, Any]:
    """Quantize a PyTorch tensor in contiguous symmetric MinMax groups in float64.

    Args:
        values: Input ``torch.Tensor``.
        bits: Target integer bit-width.
        group_size: Number of contiguous elements per quantization scale group.

    Returns:
        Tuple ``(QuantResult, group_scales_f64)``.
    """
    raise NotImplementedError("TODO (ThanhVien4): Implement quantize_groupwise_torch().")


def quantize_groupwise_numpy(values: Any, bits: int, group_size: int) -> tuple[QuantResult, np.ndarray]:
    """Quantize a NumPy array in contiguous symmetric MinMax groups in float64.

    Args:
        values: Input array-like numeric data.
        bits: Target integer bit-width.
        group_size: Number of contiguous elements per quantization scale group.

    Returns:
        Tuple ``(QuantResult, group_scales_f64)``.
    """
    raise NotImplementedError("TODO (ThanhVien4): Implement quantize_groupwise_numpy().")


def quantize_groupwise(
    values: Any,
    bits: int,
    group_size: int = 128,
) -> tuple[QuantResult, Any]:
    """Quantize a tensor in contiguous symmetric MinMax groups of ``group_size`` in float64.

    Args:
        values: Input NumPy array or PyTorch tensor.
        bits: Target integer bit-width (e.g. 4 or 8).
        group_size: Number of contiguous elements per quantization scale group.

    Returns:
        Tuple ``(QuantResult, group_scales)``.
    """
    from src.ops import is_torch_tensor

    if is_torch_tensor(values):
        return quantize_groupwise_torch(values, bits=bits, group_size=group_size)
    return quantize_groupwise_numpy(values, bits=bits, group_size=group_size)
