"""Abstract contract and request payload for clipping-threshold strategies."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.ops import ArrayOps, TensorStats, ops_for
from src.quantize import QuantResult, quantize_tensor


@dataclass(frozen=True, slots=True)
class ThresholdRequest:
    """Immutable input payload passed to every ``ClipStrategy``.

    Attributes:
        values: Input NumPy array (CPU) or PyTorch tensor (GPU).
        bits: Target integer bit-width (e.g. ``4`` or ``8``).
        stats: Optional precomputed ``TensorStats``.
        chunk_elements: Chunk size for streaming histogram accumulation.
    """

    values: Any
    bits: int
    stats: TensorStats | None = None
    chunk_elements: int = 4_194_304

    def resolved_stats(self, ops: ArrayOps) -> TensorStats:
        """Return cached ``TensorStats`` or compute them via ``ops``.

        Args:
            ops: Backend implementing ``ArrayOps``.

        Returns:
            ``TensorStats`` for ``self.values``.
        """
        return self.stats if self.stats is not None else ops.stats(self.values)


class ClipStrategy(ABC):
    """Abstract base class defining the unified contract for quantization strategies."""

    name: str
    theoretical_complexity: str
    granularity: str = "per_tensor"

    @abstractmethod
    def select(self, request: ThresholdRequest) -> float:
        """Select a non-negative representative clipping threshold ``c`` for ``request``.

        Args:
            request: ``ThresholdRequest`` containing tensor data and bit-width.

        Returns:
            Finite Python ``float`` threshold ``c >= 0.0``.
        """

    def quantize(self, request: ThresholdRequest) -> QuantResult:
        """Quantize ``request.values`` under this strategy and return ``QuantResult``.

        Per-tensor strategies inherit this method directly; group-wise strategies
        override it to apply per-group scales while preserving the same return type.

        Args:
            request: ``ThresholdRequest`` containing tensor data and bit-width.

        Returns:
            ``QuantResult`` containing codes, float64 reconstruction, and ``ErrorBreakdown``.
        """
        backend = ops_for(request.values)
        threshold = self.select(request)
        return quantize_tensor(request.values, bits=request.bits, threshold=threshold, ops=backend)

    def __call__(self, request: ThresholdRequest) -> float:
        """Allow a strategy instance to be called directly to select a threshold."""
        return self.select(request)

    def __repr__(self) -> str:
        """Return an unambiguous string representation of the strategy."""
        return f"{self.__class__.__name__}()"
