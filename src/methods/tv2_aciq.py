"""ThanhVien2 strategy: analytical ACIQ-Laplace clipping solver."""
from __future__ import annotations

import math

from src.core.ops import ops_for
from src.core.quantize import qmax_for_bits
from src.methods import ClipStrategy, ThresholdRequest


class AciqLaplace(ClipStrategy):
    """Analytical Clipping for Integer Quantization (ACIQ) under Laplace(0, b) prior.

    Owner:
        ThanhVien2.

    For symmetric quantization with step ``Delta = c / qmax``:
        ``MSE(c) = 2 * b^2 * exp(-c / b) + c^2 / (12 * qmax^2)``
    Setting ``dMSE/dc = 0`` with ``u = c / b`` yields the exact transcendental
    optimality condition ``u * exp(u) = 12 * qmax^2``, solved to machine precision
    via bisection without external libraries.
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
        target = math.log(12.0) + 2.0 * math.log(qmax_for_bits(bits))
        lower, upper = 0.0, max(1.0, target)
        for _ in range(self.iterations):
            middle = (lower + upper) / 2.0
            if middle + math.log(middle) < target:
                lower = middle
            else:
                upper = middle
        return (lower + upper) / 2.0

    def select(self, request: ThresholdRequest) -> float:
        """Return analytical Laplace clipping threshold ``min(u* * b, max |x|)``.

        Args:
            request: Threshold selection request.

        Returns:
            Clipping threshold ``c`` in ``[0.0, max_abs]``.
        """
        stats = request.resolved_stats(ops_for(request.values))
        return min(self.optimal_alpha_ratio(request.bits) * stats.mean_abs, stats.max_abs)

    def __repr__(self) -> str:
        """Return an unambiguous representation including bisection steps."""
        return f"AciqLaplace(iterations={self.iterations})"
