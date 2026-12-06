"""TV3 CPU studies: paired bootstrap coverage, empirical complexity, and reversal test."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from statistics import NormalDist
from time import perf_counter
from typing import Any, Iterator

import numpy as np

from src.config import Config
from src.io import host_peak_rss_bytes, save_table
from src.quantize import quantize_groupwise_numpy, quantize_tensor
from src.strategies import ClipWeightedHistogramMse, ThresholdRequest, build_all_strategies
from src.studies import log_log_slope


def interval(
    differences: Any,
    tokens: Any,
    settings: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Compute a token-weighted paired document bootstrap confidence interval."""
    diff_arr = np.asarray(differences, dtype=np.float64)
    tok_arr = np.asarray(tokens, dtype=np.float64)
    if len(tok_arr) < 2 or diff_arr.shape != tok_arr.shape or np.any(tok_arr <= 0):
        raise ValueError("Need at least two paired documents with positive token counts")
    if not np.isfinite(diff_arr).all():
        raise ValueError("Non-finite document NLL")
    sample = rng.integers(len(tok_arr), size=(settings["bootstrap_samples"], len(tok_arr)))
    draws = diff_arr[sample].sum(axis=1) / tok_arr[sample].sum(axis=1)
    alpha = (1.0 - settings["confidence"]) / 2.0
    low, high = np.quantile(draws, [alpha, 1.0 - alpha])
    return float(diff_arr.sum() / tok_arr.sum()), float(low), float(high)


def coverage(settings: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Measure empirical Wilson coverage of the paired bootstrap across document counts."""
    rng = np.random.default_rng(settings["bootstrap_seed"])
    trials = settings["coverage_trials"]
    truth = settings["coverage_delta_nll"]
    z = NormalDist().inv_cdf((1.0 + settings["confidence"]) / 2.0)
    for n in settings["coverage_sizes"]:
        hits = 0
        for _ in range(trials):
            tokens = rng.integers(1, settings["token_block_size"] + 1, size=n)
            differences = tokens * (truth + rng.normal(0, settings["coverage_paired_halfwidth"], n))
            _, low, high = interval(differences, tokens, settings, rng)
            hits += int(low <= truth <= high)
        rate = hits / trials
        divisor = 1.0 + z * z / trials
        center = (rate + z * z / (2.0 * trials)) / divisor
        radius = z * float(np.sqrt(rate * (1.0 - rate) / trials + z * z / (4.0 * trials**2))) / divisor
        yield {
            "documents": n,
            "confidence": settings["confidence"],
            "trials": trials,
            "draws": settings["bootstrap_samples"],
            "coverage": rate,
            "wilson_low": center - radius,
            "wilson_high": center + radius,
        }


def benchmark(job: tuple[str, str, int, dict[str, Any]]) -> list[dict[str, Any]]:
    """Measure runtime and peak RSS for one ``(method, phase, size)`` benchmark job."""
    method, phase, size, settings = job
    values = np.random.default_rng(settings["seed"]).normal(size=size)
    selector = build_all_strategies(settings["quantization"])[method]
    request = ThresholdRequest(values, settings["bits"], chunk_elements=settings["chunk"])
    threshold = float(np.max(np.abs(values)))
    rows: list[dict[str, Any]] = []
    for repeat in range(settings["repeats"]):
        start = perf_counter()
        if phase == "select":
            selector.select(request)
        elif method == "group128_quant":
            quantize_groupwise_numpy(values, settings["bits"], selector.group_size)
        else:
            quantize_tensor(values, settings["bits"], threshold)
        rows.append(
            {
                "method": method,
                "phase": phase,
                "size": size,
                "repeat": repeat,
                "seconds": perf_counter() - start,
                "peak_rss_bytes": host_peak_rss_bytes(),
            }
        )
    return rows


def run_cpu_studies(config: Config) -> None:
    """Run TV3 bootstrap coverage and empirical complexity CPU benchmarks."""
    analysis = config["analysis"]
    folder = config.path("results") / "tv3"
    save_table(folder / "coverage.csv", coverage(analysis))
    q = config["quantization"]
    settings = {
        "seed": config["seed"],
        "quantization": q,
        "bits": q["bits"][0],
        "chunk": q["chunk_elements"],
        "repeats": analysis["complexity_repeats"],
    }
    rows: list[dict[str, Any]] = []
    slopes: list[dict[str, Any]] = []
    for method in build_all_strategies(q):
        for phase in ("select", "quantize"):
            medians = []
            for size in analysis["complexity_sizes"]:
                with ProcessPoolExecutor(max_workers=1) as pool:
                    samples = pool.submit(benchmark, (method, phase, size, settings)).result()
                rows.extend(samples)
                medians.append(
                    (
                        size,
                        float(np.median([r["seconds"] for r in samples])),
                        samples[-1]["peak_rss_bytes"],
                    )
                )
            for minimum in (min(analysis["complexity_sizes"]), analysis["large_n_minimum"]):
                subset = np.asarray([row for row in medians if row[0] >= minimum])
                for index, metric in enumerate(("seconds", "peak_rss_bytes"), start=1):
                    if np.any(subset[:, index] <= 0):
                        raise RuntimeError(f"Unavailable measurement: {metric}")
                    slope, r2 = log_log_slope(subset[:, 0], subset[:, index])
                    slopes.append(
                        {
                            "method": method,
                            "phase": phase,
                            "metric": metric,
                            "minimum": minimum,
                            "slope": slope,
                            "r2": r2,
                        }
                    )
    save_table(folder / "complexity_loglog.csv", rows)
    save_table(folder / "complexity_slopes.csv", slopes)


def reversal_study(config: Config) -> None:
    """Run the TV3 reversal study comparing ``hist_lambda1`` against ``P100``."""
    folder = config.path("fixture")
    original = np.load(folder / "weights.npy").astype(np.float64)
    bits = config["fixture_study"]["bits"][0]
    qmax = (1 << (bits - 1)) - 1
    maximum = float(np.max(np.abs(original)))
    aligned = np.rint(original / maximum * qmax) * (maximum / qmax)
    stressed = original.copy()
    stressed[np.argmax(np.abs(stressed))] *= config["fixture_study"]["outlier_multiplier"]
    rows: list[dict[str, Any]] = []
    for case, tensor in (("original", original), ("outlier", stressed), ("grid_aligned", aligned)):
        maximum = float(np.max(np.abs(tensor)))
        step = maximum / qmax
        distance = float(np.mean((tensor - np.rint(tensor / step) * step) ** 2))
        selector = ClipWeightedHistogramMse(config["fixture_study"]["bins"], 1)
        selected = selector.select(ThresholdRequest(tensor, bits))
        for name, threshold in (("hist_lambda1", selected), ("P100", maximum)):
            errors = quantize_tensor(tensor, bits, threshold).breakdown
            rows.append(
                {
                    "case": case,
                    "method": name,
                    "bits": bits,
                    "threshold": threshold,
                    "grid_residual_mse": distance,
                    "dynamic_range": maximum,
                    "mse_total": errors.mse_total,
                    "mse_clip": errors.mse_clip,
                    "mse_round": errors.mse_round,
                }
            )
    save_table(config.path("results") / "tv3" / "reversal.csv", rows)
