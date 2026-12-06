"""ThanhVien4 strategy: group-wise symmetric MinMax quantization."""
from __future__ import annotations

import numpy as np

from src.quantize import QuantResult, quantize_groupwise
from src.strategy_base import ClipStrategy, ThresholdRequest


class Group128Quant(ClipStrategy):
    """Group-wise symmetric MinMax quantization with one scale per group.

    Owner:
        ThanhVien4.

    Assigns an independent symmetric scale ``max|x_g| / qmax`` to every contiguous
    block of ``group_size`` elements, eliminating clipping error (``mse_clip == 0``)
    and limiting the influence of a large weight to its own group.
    """

    name: str = "group128_quant"
    theoretical_complexity: str = "O(n)"
    granularity: str = "group_128"

    def __init__(self, group_size: int = 128) -> None:
        """Initialize the group-wise quantizer.

        Args:
            group_size: Number of contiguous elements sharing one symmetric scale.
        """
        if group_size < 8:
            raise ValueError(f"group_size must be >= 8, got {group_size}.")
        self.group_size = int(group_size)

    def select(self, request: ThresholdRequest) -> float:
        """Return the mean group clipping threshold across blocks of size ``group_size``.

        Args:
            request: Threshold selection request.

        Returns:
            Mean group threshold ``E_g[max |x_g|]``.
        """
        values = request.values
        if type(values).__module__.startswith("torch"):
            import torch
            from torch.nn.functional import pad

            flat = values.detach().to(dtype=torch.float64).reshape(-1)
            if flat.numel() == 0:
                return 0.0
            groups = pad(flat, (0, -flat.numel() % self.group_size)).reshape(-1, self.group_size)
            return float(groups.abs().amax(dim=1).mean().item())
        flat = np.asarray(values, dtype=np.float64).ravel()
        if not flat.size:
            return 0.0
        groups = np.pad(flat, (0, -flat.size % self.group_size)).reshape(-1, self.group_size)
        return float(np.max(np.abs(groups), axis=1).mean())

    def quantize(self, request: ThresholdRequest) -> QuantResult:
        """Quantize ``request.values`` in ``group_size`` blocks and return ``QuantResult``.

        Args:
            request: Threshold selection request.

        Returns:
            ``QuantResult`` with exact float64 group-wise ``ErrorBreakdown``.
        """
        result, _ = quantize_groupwise(request.values, request.bits, self.group_size)
        return result

    def __repr__(self) -> str:
        """Return an unambiguous representation including group size."""
        return f"Group128Quant(group_size={self.group_size})"
