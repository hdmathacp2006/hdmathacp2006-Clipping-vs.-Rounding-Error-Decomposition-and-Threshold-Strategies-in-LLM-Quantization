"""Clip-only and round-only variants must each carry exactly one error source."""
import numpy as np
import pytest

from src.decompose import SPECS, source_variants


@pytest.mark.parametrize("bits", (4, 8))
@pytest.mark.parametrize(("method", "percentile"), [(spec[1], spec[2]) for spec in SPECS])
def test_single_source_variants_match_decomposition(bits, method, percentile):
    values = np.random.default_rng(11).standard_t(3, size=(7, 61))
    variants, breakdown = source_variants(values, bits, method, percentile, group_size=32)
    sse = {kind: float(((restored - values) ** 2).sum()) for kind, restored in variants.items()}
    # abs: the bound scale * qmax may differ from the threshold by one ulp.
    tol = dict(rel=1e-12, abs=1e-12 * breakdown.sum_total)
    assert sse["full"] == pytest.approx(breakdown.sum_total, **tol)
    assert sse["clip_only"] == pytest.approx(breakdown.sum_clip, **tol)
    assert sse["round_only"] == pytest.approx(breakdown.sum_round, **tol)
    if method == "aciq" or percentile < 1:
        assert breakdown.sum_clip > 0 or bits == 8
