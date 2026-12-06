"""Canonical A3 quantization strategies: abstract contract and 4-member registry.

Each team member owns one isolated module under ``src/``:
    - ``src/tv1_minmax.py``: ``MinMax`` (ThanhVien1)
    - ``src/tv2_aciq.py``: ``AciqLaplace`` (ThanhVien2)
    - ``src/tv3_group128_asym.py``: ``Group128Asym`` (ThanhVien3)
    - ``src/tv4_group128.py``: ``Group128Quant`` (ThanhVien4)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.core.ops import ArrayOps, TensorStats, ops_for
from src.core.quantize import QuantResult, quantize_tensor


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
        """Return cached ``TensorStats`` or compute them via ``ops``."""
        return self.stats if self.stats is not None else ops.stats(self.values)


class ClipStrategy(ABC):
    """Abstract base class defining the unified contract for quantization strategies."""

    name: str
    theoretical_complexity: str
    granularity: str = "per_tensor"

    @abstractmethod
    def select(self, request: ThresholdRequest) -> float:
        """Select a non-negative representative clipping threshold ``c`` for ``request``."""

    def quantize(self, request: ThresholdRequest) -> QuantResult:
        """Quantize ``request.values`` under this strategy and return ``QuantResult``."""
        backend = ops_for(request.values)
        threshold = self.select(request)
        return quantize_tensor(request.values, bits=request.bits, threshold=threshold, ops=backend)

    def __call__(self, request: ThresholdRequest) -> float:
        """Allow a strategy instance to be called directly to select a threshold."""
        return self.select(request)

    def __repr__(self) -> str:
        """Return an unambiguous string representation of the strategy."""
        return f"{self.__class__.__name__}()"


from src.methods.tv1_minmax import MinMax  # noqa: E402
from src.methods.tv2_aciq import AciqLaplace  # noqa: E402
from src.methods.tv3_group128_asym import Group128Asym  # noqa: E402
from src.methods.tv4_group128 import Group128Quant  # noqa: E402

__all__ = [
    "AciqLaplace",
    "ClipStrategy",
    "Group128Asym",
    "Group128Quant",
    "MinMax",
    "STRATEGY_NAMES",
    "ThresholdRequest",
    "build_all_strategies",
]

STRATEGY_NAMES: tuple[str, ...] = (
    MinMax.name,
    AciqLaplace.name,
    Group128Asym.name,
    Group128Quant.name,
)


def build_all_strategies(quant_cfg: dict[str, Any]) -> dict[str, ClipStrategy]:
    """Instantiate the four canonical A3 strategies (one per team member).

    Args:
        quant_cfg: The ``quantization`` section of ``config.yaml``.

    Returns:
        Ordered mapping from canonical method name to ``ClipStrategy`` instance.
    """
    group_size = int(quant_cfg.get("group_size", 128))
    return {
        MinMax.name: MinMax(),
        AciqLaplace.name: AciqLaplace(iterations=int(quant_cfg.get("aciq_iterations", 64))),
        Group128Asym.name: Group128Asym(group_size=group_size),
        Group128Quant.name: Group128Quant(group_size=group_size),
    }


def __getattr__(name: str) -> Any:
    if name == "ClipWeightedHistogramMse":
        from src.experiments.a3_suite import ClipWeightedHistogramMse

        return ClipWeightedHistogramMse
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
