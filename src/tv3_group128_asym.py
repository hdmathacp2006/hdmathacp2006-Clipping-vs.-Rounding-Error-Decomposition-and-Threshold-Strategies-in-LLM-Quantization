"""ThanhVien3 strategy: group-wise G=128 asymmetric quantization with integer zero-point."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.quantize import QuantResult, quantize_groupwise_asym
from src.strategy_base import ClipStrategy, ThresholdRequest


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
        """Initialize the group-wise asymmetric quantizer.

        Args:
            group_size: Number of contiguous elements sharing one ``(scale, zero_point)`` pair.
        """
        if group_size < 8:
            raise ValueError(f"group_size must be >= 8, got {group_size}.")
        self.group_size = int(group_size)

    def select(self, request: ThresholdRequest) -> float:
        """Return the mean group half-range ``E_g[(max(x_g) - min(x_g)) / 2]``."""
        values = request.values
        if type(values).__module__.startswith("torch"):
            import torch
            from torch.nn.functional import pad

            flat = values.detach().to(dtype=torch.float64).reshape(-1)
            count = flat.numel()
            if count == 0:
                return 0.0
            groups = pad(flat, (0, -count % self.group_size)).reshape(-1, self.group_size)
            x_min = groups.amin(dim=1)
            x_max = groups.amax(dim=1)
            rem = count % self.group_size
            if rem:
                x_min[-1] = groups[-1, :rem].amin()
                x_max[-1] = groups[-1, :rem].amax()
            return float((0.5 * (x_max - x_min)).mean().item())

        flat = np.asarray(values, dtype=np.float64).ravel()
        count = flat.size
        if not count:
            return 0.0
        groups = np.pad(flat, (0, -count % self.group_size)).reshape(-1, self.group_size)
        x_min = np.min(groups, axis=1)
        x_max = np.max(groups, axis=1)
        rem = count % self.group_size
        if rem:
            x_min[-1] = np.min(groups[-1, :rem])
            x_max[-1] = np.max(groups[-1, :rem])
        return float(np.mean(0.5 * (x_max - x_min)))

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
