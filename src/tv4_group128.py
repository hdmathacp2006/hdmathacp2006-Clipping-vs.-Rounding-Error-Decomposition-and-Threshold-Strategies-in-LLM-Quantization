"""ThanhVien4 strategy: group-wise symmetric MinMax quantization."""
from __future__ import annotations

from src.ops import ops_for
from src.quantize import QuantResult, quantize_groupwise
from src.strategies import ClipStrategy, ThresholdRequest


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
        """Initialize the group-wise quantizer."""
        if group_size < 8:
            raise ValueError(f"group_size must be >= 8, got {group_size}.")
        self.group_size = int(group_size)

    def select(self, request: ThresholdRequest) -> float:
        """Return the mean group clipping threshold across blocks of size ``group_size``."""
        return ops_for(request.values).group_max_abs_mean(request.values, self.group_size)

    def quantize(self, request: ThresholdRequest) -> QuantResult:
        """Quantize ``request.values`` in ``group_size`` blocks and return ``QuantResult``."""
        result, _ = quantize_groupwise(request.values, request.bits, self.group_size)
        return result

    def __repr__(self) -> str:
        """Return an unambiguous representation including group size."""
        return f"Group128Quant(group_size={self.group_size})"
