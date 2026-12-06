"""ThanhVien3 strategy: group-wise G=128 asymmetric quantization with integer zero-point."""
from __future__ import annotations

from typing import Any

from src.ops import ops_for
from src.quantize import QuantResult, quantize_groupwise_asym
from src.strategies import ClipStrategy, ThresholdRequest


class Group128Asym(ClipStrategy):
    """Group-wise asymmetric MinMax quantization with ``(scale, zero_point)`` per group.

    Owner:
        ThanhVien3.

    Eliminates symmetric range waste on skewed 128-element blocks, unlocks all
    ``2^b`` quantization levels (15 intervals at INT4 instead of 14), and uses
    an integer zero-point ``z_g`` so ``0.0`` is preserved exactly.
    """

    name: str = "group128_asym"
    theoretical_complexity: str = "O(n)"
    granularity: str = "group_128"

    def __init__(self, group_size: int = 128) -> None:
        """Initialize the group-wise asymmetric quantizer."""
        if group_size < 8:
            raise ValueError(f"group_size must be >= 8, got {group_size}.")
        self.group_size = int(group_size)

    def select(self, request: ThresholdRequest) -> float:
        """Return the mean group half-range ``E_g[(max(x_g) - min(x_g)) / 2]``."""
        return ops_for(request.values).group_half_range_mean(request.values, self.group_size)

    def quantize_with_scales_and_zps(
        self, request: ThresholdRequest
    ) -> tuple[QuantResult, Any, Any]:
        """Quantize ``request.values`` asymmetrically and return ``(result, scales, zero_points)``."""
        return quantize_groupwise_asym(request.values, request.bits, self.group_size)

    def quantize(self, request: ThresholdRequest) -> QuantResult:
        """Quantize ``request.values`` asymmetrically in ``group_size`` blocks."""
        result, _, _ = self.quantize_with_scales_and_zps(request)
        return result

    def __repr__(self) -> str:
        """Return an unambiguous representation including group size."""
        return f"Group128Asym(group_size={self.group_size})"
