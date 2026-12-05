"""Tests for quantization errors and threshold selection."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.ops import NUMPY_OPS
from src.quantize import qmax_for_bits, quantize_tensor
from src.strategies import ClipWeightedHistogramMse, MinMax, ThresholdRequest
from src.studies import generate_regime_tensors


def test_data_generator_seed_determinism() -> None:
    """The same seed produces bit-exact synthetic regimes."""
    fixture = np.ones((4, 4), dtype=np.float64)
    first = generate_regime_tensors(1024, seed=24110053, fixture_tensor=fixture)
    second = generate_regime_tensors(1024, seed=24110053, fixture_tensor=fixture)
    for (name1, values1), (name2, values2) in zip(first, second, strict=True):
        assert name1 == name2
        np.testing.assert_array_equal(values1, values2)


def test_hand_calculated_orthogonal_decomposition() -> None:
    """Verify exact hand-calculated MSE_clip, MSE_round, and zero cross term."""
    values = np.array([-3.0, -1.0, 0.25, 1.0, 3.0], dtype=np.float64)
    res = quantize_tensor(values, bits=4, threshold=1.4)
    brk = res.breakdown
    expected_clip = ((3.0 - 1.4) ** 2 * 2) / 5.0
    expected_round = ((0.25 - 0.2) ** 2) / 5.0
    assert math.isclose(brk.mse_clip, expected_clip, rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(brk.mse_round, expected_round, rel_tol=1e-12, abs_tol=1e-15)
    assert abs(brk.mse_cross) < 1e-15
    assert brk.identity_residual < 1e-15


def test_dequantized_within_half_step_for_in_range_values() -> None:
    """Verify Section 5.5 #3: |x_clip - Q(x)| <= Delta / 2 for all in-range elements."""
    rng = np.random.default_rng(77)
    arr = rng.normal(0.0, 0.2, size=4096)
    for bits in (4, 8):
        c = 0.4
        res = quantize_tensor(arr, bits=bits, threshold=c)
        clipped = np.clip(arr, -c, c)
        max_err = float(np.max(np.abs(clipped - res.restored)))
        assert max_err <= 0.5 * res.scale + 1e-14


def test_strategy_minmax() -> None:
    """Verify ThanhVien1 MinMax: exact max|x|, zero clip error, zero-tensor safe."""
    assert MinMax().select(ThresholdRequest(np.zeros(16, dtype=np.float64), bits=4)) == 0.0
    arr = np.array([-3.5, -1.0, 0.2, 2.0], dtype=np.float64)
    res = MinMax().quantize(ThresholdRequest(arr, bits=4))
    assert math.isclose(res.threshold, 3.5, rel_tol=1e-12)
    assert res.breakdown.mse_clip == 0.0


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
