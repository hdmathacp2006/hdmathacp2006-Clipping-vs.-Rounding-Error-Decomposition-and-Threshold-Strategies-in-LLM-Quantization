"""ThanhVien1 strategy: exact per-tensor MinMax baseline."""
from __future__ import annotations

from src.ops import ops_for
from src.strategy_base import ClipStrategy, ThresholdRequest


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
