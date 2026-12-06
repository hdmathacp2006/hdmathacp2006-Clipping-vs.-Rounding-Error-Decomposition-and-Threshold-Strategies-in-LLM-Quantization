"""ThanhVien1 strategy: exact per-tensor MinMax baseline."""
from __future__ import annotations

from src.ops import ops_for
from src.strategies import ClipStrategy, ThresholdRequest


class MinMax(ClipStrategy):
    """Exact per-tensor extremum threshold ``c = max |x|`` with zero clipping error.

    Owner:
        ThanhVien1.
    """

    name: str = "minmax"
    theoretical_complexity: str = "O(n)"
    granularity: str = "per_tensor"

    def select(self, request: ThresholdRequest) -> float:
        """Return ``max |x|`` so that ``mse_clip == 0``."""
        return float(request.resolved_stats(ops_for(request.values)).max_abs)
