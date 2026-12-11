"""Checks for the block studies, the float64/float32 bounds, the k rule and the coverage simulation."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src import block_studies as studies
from src.config import Config
from src.ops import NUMPY_OPS
from src.quantize import ErrorBreakdown, quantize_groupwise_numpy, quantize_tensor

ROOT = Path(__file__).resolve().parents[1]


def _rows(name: str) -> list[dict]:
    path = ROOT / "results" / "a3" / name
    if not path.exists():
        pytest.skip(f"{name} not generated yet; run scripts/run_all.py")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_identity_residual_within_float64_bound_for_every_sweep_row():
    rows = _rows("identity_bound.csv")
    assert {r["source"] for r in rows} == {"fixture", "blocks"}
    assert max(float(r["residual_over_bound"]) for r in rows) <= 1.0


def test_fp32_restore_stays_within_two_unit_roundoffs():
    rows = _rows("fp32_dequant_bound.csv")
    assert all(int(r["violations"]) == 0 for r in rows)
    assert max(float(r["max_diff_over_bound"]) for r in rows) <= 1.0


def _mutation_case():
    rng = np.random.default_rng(5)
    values = rng.laplace(size=4096)
    result, _ = quantize_groupwise_numpy(values, 4, 128, percentile=0.99)
    bound = np.repeat(np.quantile(np.abs(values).reshape(-1, 128), 0.99, axis=1), 128)
    return values, np.clip(values, -bound, bound), np.asarray(result.restored)


def test_mutation_swapped_roles_breaks_the_clip_only_check():
    """Swap clipped/restored inside the sums: the identity still closes, but sum_clip no longer equals
    the SSE of the clip-only variant, which is the check the decomposition relies on."""
    values, clipped, restored = _mutation_case()
    clip_only_sse = float(np.sum((values - clipped) ** 2))
    good = NUMPY_OPS._group_error_sums(values, clipped, restored)
    mutated = NUMPY_OPS._group_error_sums(values, restored, clipped)
    assert good[1] == pytest.approx(clip_only_sse, rel=1e-12)
    assert abs(mutated[1] - clip_only_sse) > 0.1 * clip_only_sse


def test_mutation_wrong_total_breaks_the_identity_bound():
    """A total error taken against the clipped weights instead of the original ones violates the bound."""
    values, clipped, restored = _mutation_case()
    n, s_clip, s_round, s_cross, _, count = NUMPY_OPS._group_error_sums(values, clipped, restored)
    wrong_total = float(np.sum((clipped - restored) ** 2))
    good = ErrorBreakdown(*NUMPY_OPS._group_error_sums(values, clipped, restored)).to_row()
    bad = ErrorBreakdown(n, s_clip, s_round, s_cross, wrong_total, count).to_row()
    assert good["identity_residual"] <= studies.identity_bound(good)
    assert bad["identity_residual"] > 1e6 * studies.identity_bound(bad)


def test_identity_bound_holds_on_hand_checked_case():
    values = np.array([0.0, 0.25, 0.5, 1.0])
    row = quantize_tensor(values, 2, 0.5).breakdown.to_row()
    assert row["mse_clip"] == pytest.approx(0.0625)
    assert row["identity_residual"] <= studies.identity_bound(row)


@pytest.mark.parametrize(("amplitude", "pg4", "expected"), [
    (52.0, 0.1, "group128_asym"), (8.0, 3.0, "group128_asym"), (6.0, 0.4, "group128_quant"),
    (6.0, 1.0, "uncertain"), (6.0, 2.5, "aciq_laplace"),
])
def test_table_choice_follows_decision_rows(amplitude, pg4, expected):
    assert studies.table_choice(amplitude, pg4) == expected


def test_k_rule_with_k_one_is_the_plain_mse_minimum():
    config = Config.load(ROOT / "config.yaml")
    curves = [dict(tensor="t", bits=4, granularity="group", percentile=p, mse_clip=c, mse_round=r, mse_cross=0.0)
              for p, c, r in ((0.99, 4e-6, 1e-5), (0.999, 1e-6, 1.5e-5), (1.0, 0.0, 2e-5))]
    contrasts = [dict(contrast="group128_p9975 INT4: k_clip/k_round", point=5.0, low=4.0, high=6.0),
                 dict(contrast="group128_p9975 INT4: dnll(full) - dnll(clip) - dnll(round)", point=0.01)]
    rows = {r["k_choice"]: r for r in studies.k_rule(config, curves, contrasts)}
    assert rows["mse_min"]["median_p"] == 0.99  # 1.4e-5 < 1.6e-5 < 2e-5
    assert rows["k_point"]["median_p"] == 0.999  # 5e-6 + 1.5e-5 beats 2e-5 + 1e-5 and 2e-5


def test_plasmode_coverage_detects_dependent_documents():
    from src.uncertainty import plasmode_coverage

    rng = np.random.default_rng(0)
    tokens = rng.integers(50, 500, size=40)
    differences = tokens * (0.1 + rng.normal(0, 0.05, size=40))
    settings = dict(bootstrap_seed=1, coverage_trials=200, coverage_bootstrap_samples=300, confidence=0.95,
                    coverage_sizes=[40], coverage_cluster_sizes=[4])
    rows = {r["scenario"]: r for r in plasmode_coverage(settings, differences, tokens)}
    assert rows["independent"]["coverage"] > 0.85
    assert rows["clustered"]["coverage"] < rows["independent"]["coverage"] - 0.15


def test_signal_correlation_sees_clipping_shrink_the_output():
    config = Config.load(ROOT / "config.yaml")
    rng = np.random.default_rng(3)
    values = rng.laplace(scale=0.02, size=32 * 256)
    meta = dict(tensor="t", rows=32)
    rows = list(studies.signal_correlation(config, [(meta, values)]))
    group = next(r for r in rows if (r["method"], r["bits"]) == ("group128_p9975", 4))
    assert group["corr_output_clip"] > 0.05  # clipping pulls large weights toward zero, along the signal
    assert abs(group["corr_output_round"]) < group["corr_output_clip"]


def test_next_gpu_run_uses_the_k_rule_percentile():
    """config.yaml decompose_run must test the P*_k that k_rule.csv picks for Group128 INT4."""
    config = Config.load(ROOT / "config.yaml")
    picked = {s[0]: float(s[2]) for s in config["decompose_run"]["specs"]}
    row = next(r for r in _rows("k_rule.csv")
               if (r["granularity"], r["bits"], r["k_choice"]) == ("group", "4", "k_point"))
    assert picked["group128_pk"] == pytest.approx(float(row["median_p"]))
    assert picked["group128_p100"] == 1.0
