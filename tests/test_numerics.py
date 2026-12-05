"""Tests for clip-weighted histogram threshold selection."""
from __future__ import annotations

import numpy as np
import pytest

from src.ops import NUMPY_OPS
from src.quantize import qmax_for_bits, quantize_tensor
from src.strategies import ClipWeightedHistogramMse, ThresholdRequest


def test_strategy_clip_weighted_hist() -> None:
    """Verify ThanhVien3 ClipWeightedHistogramMse penalizes clipping more as clip_weight grows."""
    strat_w1 = ClipWeightedHistogramMse(bins=1024, clip_weight=1.0)
    strat_w5 = ClipWeightedHistogramMse(bins=1024, clip_weight=5.0)
    assert strat_w5.select(ThresholdRequest(np.zeros(16, dtype=np.float64), bits=4)) == 0.0

    rng = np.random.default_rng(23)
    arr = rng.laplace(0.0, 0.05, size=8192)
    r1 = strat_w1.quantize(ThresholdRequest(arr, bits=4))
    r5 = strat_w5.quantize(ThresholdRequest(arr, bits=4))
    r_mm = quantize_tensor(arr, bits=4, threshold=float(np.max(np.abs(arr))))
    assert r5.threshold >= r1.threshold
    assert r5.breakdown.mse_clip <= r1.breakdown.mse_clip
    assert r5.breakdown.mse_total < r_mm.breakdown.mse_total


@pytest.mark.parametrize("bits", (4, 8))
def test_histogram_threshold_matches_direct_tail_sum(bits: int) -> None:
    """Check suffix indexing against direct bin-by-bin evaluation."""
    weights = np.random.default_rng(23).laplace(0.0, 0.05, size=8192)
    strategy = ClipWeightedHistogramMse(bins=128)
    counts, edges = NUMPY_OPS.abs_histogram(weights, bins=strategy.bins)
    centers = (edges[:-1] + edges[1:]) * 0.5
    candidates = edges[1:]
    scores = []
    for index, threshold in enumerate(candidates, start=1):
        clip_sse = np.sum(counts[index:] * (centers[index:] - threshold)**2)
        step = threshold / qmax_for_bits(bits)
        round_sse = counts[:index].sum() * step**2 / 12.0
        scores.append(strategy.clip_weight * clip_sse + round_sse)

    expected = candidates[np.argmin(scores)]
    assert strategy.select(ThresholdRequest(weights, bits)) == expected

def test_measured_mse_uses_all_weights_as_denominator():
    values = np.array([-2.0, 0.5, 0.0, 1.0])
    errors = quantize_tensor(values, bits=2, threshold=1.0).breakdown
    assert (errors.mse_clip, errors.mse_round, errors.mse_total) == (0.25, 0.0625, 0.3125)
