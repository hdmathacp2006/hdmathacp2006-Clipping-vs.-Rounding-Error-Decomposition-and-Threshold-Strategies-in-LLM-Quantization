"""Canonical A3 quantization strategies: abstract contract and 4-member registry.

Each team member owns one isolated module under ``src/``:
    - ``src/tv1_minmax.py``: ``MinMax`` (ThanhVien1)
    - ``src/tv2_aciq.py``: ``AciqLaplace`` (ThanhVien2)
    - ``src/tv3_group128_asym.py``: ``Group128Asym`` (ThanhVien3)
    - ``src/tv4_group128.py``: ``Group128Quant`` (ThanhVien4)
"""
from __future__ import annotations

from typing import Any

from src.strategy import ClipStrategy, ThresholdRequest
from src.tv1_minmax import MinMax
from src.tv2_aciq import AciqLaplace
from src.tv3_group128_asym import Group128Asym
from src.tv4_group128 import Group128Quant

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
        from src.legacy_histogram import ClipWeightedHistogramMse

        return ClipWeightedHistogramMse
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
