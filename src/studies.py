"""CPU studies for threshold selection and statistical uncertainty."""

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.config import Config
from src.ops import NUMPY_OPS
from src.quantize import quantize_tensor
from src.strategies import MinMax, ThresholdRequest


def generate_regime_tensors(
    size: int,
    seed: int,
    fixture_tensor: np.ndarray,
) -> list[tuple[str, np.ndarray]]:
    """Construct controlled synthetic regimes plus the configured Qwen3 fixture."""
    rng = np.random.default_rng(seed)
    gaussian = rng.normal(0.0, 0.05, size=size)
    laplace = rng.laplace(0.0, 0.035, size=size)
    heavy_outlier = rng.normal(0.0, 0.05, size=size)
    outlier_count = min(size, max(4, size // 1000))
    heavy_outlier[:outlier_count] = rng.choice([-1.0, 1.0], size=outlier_count) * 2.5
    return [
        ("gaussian_light_tail", gaussian),
        ("laplace_heavy_tail", laplace),
        ("gaussian_with_outliers", heavy_outlier),
        ("qwen3_k_proj_fixture", fixture_tensor),
    ]


def run_minmax_study(config: Config, fixture_tensor: np.ndarray) -> list[dict[str, Any]]:
    """Measure the MinMax error decomposition for every regime and bit-width."""
    strategy = MinMax()
    regimes = generate_regime_tensors(
        config["analysis"]["synthetic_size"], config["seed"], fixture_tensor
    )
    owner = config.owner_for(strategy.name)
    rows = []
    for regime, values in regimes:
        for bits in config["quantization"]["bits"]:
            result = strategy.quantize(ThresholdRequest(values, bits))
            rows.append(
                {
                    "method": strategy.name,
                    "owner": owner,
                    "regime": regime,
                    "bits": bits,
                    "threshold": result.threshold,
                    **result.breakdown.to_row(),
                }
            )
    return rows


def run_percentile_sweep_study(
    config: Config, fixture_tensor: np.ndarray
) -> list[dict[str, Any]]:
    """Sweep the configured fixture percentiles and flag the minimum MSE per bit-width."""
    percentiles = tuple(float(p) for p in config["quantization"]["percentiles"])
    thresholds = NUMPY_OPS.abs_quantiles(fixture_tensor, percentiles)
    rows = []
    for bits in config["quantization"]["bits"]:
        bit_rows = []
        for percentile, threshold in zip(percentiles, thresholds, strict=True):
            result = quantize_tensor(fixture_tensor, bits=bits, threshold=threshold)
            bit_rows.append(
                {
                    "bits": bits,
                    "percentile": percentile,
                    "threshold": threshold,
                    **result.breakdown.to_row(),
                    "is_minimum": False,
                }
            )
        min(bit_rows, key=lambda row: row["mse_total"])["is_minimum"] = True
        rows.extend(bit_rows)
    return rows


@dataclass(frozen=True, slots=True)
class BootstrapInterval:
    """Confidence interval estimate produced by paired document-level bootstrap.

    Attributes:
        point: Point estimate of ``delta_ppl`` (or target statistic).
        low: Lower confidence bound.
        high: Upper confidence bound.
        width: Interval width ``high - low``.
    """

    point: float
    low: float
    high: float
    width: float


def paired_document_bootstrap(
    doc_nll_ref: Sequence[float],
    doc_nll_q: Sequence[float],
    doc_tokens: Sequence[int],
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> BootstrapInterval:
    """Compute a paired document-level bootstrap CI for ``delta_ppl``.

    Args:
        doc_nll_ref: Per-document NLL sums under FP32 reference.
        doc_nll_q: Per-document NLL sums under quantized variant.
        doc_tokens: Per-document scored token counts.
        n_bootstrap: Number of bootstrap resamples ``B``.
        confidence: Nominal confidence level (e.g. ``0.95``).
        seed: Fixed integer RNG seed.

    Returns:
        ``BootstrapInterval`` for ``exp(NLL_q/T) - exp(NLL_ref/T)``.
    """
    ref = np.asarray(doc_nll_ref, dtype=np.float64)
    q = np.asarray(doc_nll_q, dtype=np.float64)
    tok = np.asarray(doc_tokens, dtype=np.float64)
    n_docs = len(tok)
    point = float(math.exp(np.sum(q) / np.sum(tok)) - math.exp(np.sum(ref) / np.sum(tok)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_docs, size=(n_bootstrap, n_docs))
    tok_sum = np.sum(tok[idx], axis=1)
    ppl_q = np.exp(np.sum(q[idx], axis=1) / tok_sum)
    ppl_r = np.exp(np.sum(ref[idx], axis=1) / tok_sum)
    deltas = ppl_q - ppl_r
    alpha = 1.0 - confidence
    low = float(np.quantile(deltas, alpha / 2.0))
    high = float(np.quantile(deltas, 1.0 - alpha / 2.0))
    return BootstrapInterval(point=point, low=low, high=high, width=high - low)


def token_iid_bootstrap(
    token_nll_ref: np.ndarray,
    token_nll_q: np.ndarray,
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> BootstrapInterval:
    """Compute a naive token-level i.i.d. bootstrap CI (demonstrates under-coverage).

    Args:
        token_nll_ref: 1D array of per-token FP32 NLLs.
        token_nll_q: 1D array of per-token quantized NLLs.
        n_bootstrap: Number of resamples.
        confidence: Nominal confidence level.
        seed: Fixed RNG seed.

    Returns:
        ``BootstrapInterval`` that ignores within-document autocorrelation.
    """
    n_tok = len(token_nll_ref)
    point = float(math.exp(float(np.mean(token_nll_q))) - math.exp(float(np.mean(token_nll_ref))))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_tok, size=(n_bootstrap, n_tok))
    deltas = np.exp(np.mean(token_nll_q[idx], axis=1)) - np.exp(np.mean(token_nll_ref[idx], axis=1))
    alpha = 1.0 - confidence
    low = float(np.quantile(deltas, alpha / 2.0))
    high = float(np.quantile(deltas, 1.0 - alpha / 2.0))
    return BootstrapInterval(point=point, low=low, high=high, width=high - low)


def log_log_slope(sizes: Sequence[int], times_s: Sequence[float]) -> tuple[float, float]:
    """Estimate empirical complexity exponent via ordinary least squares on log-log scale.

    Args:
        sizes: Sequence of problem sizes ``N``.
        times_s: Sequence of measured wall-clock runtimes in seconds.

    Returns:
        Tuple ``(slope, r_squared)`` from ``log(t) = slope * log(N) + intercept``.
    """
    lx = np.log(np.asarray(sizes, dtype=np.float64))
    ly = np.log(np.maximum(np.asarray(times_s, dtype=np.float64), 1e-12))
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return float(slope), float(r2)


