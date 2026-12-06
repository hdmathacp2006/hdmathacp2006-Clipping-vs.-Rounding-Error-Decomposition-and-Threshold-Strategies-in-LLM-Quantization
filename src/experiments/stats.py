"""Statistical uncertainty quantification, Wilson coverage, and empirical complexity studies."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
from statistics import NormalDist
from time import perf_counter
from typing import Any, Iterator, Sequence

import numpy as np

from src.core.config import Config
from src.core.io import host_peak_rss_bytes, save_table
from src.core.quantize import quantize_groupwise_numpy, quantize_tensor
from src.methods import ThresholdRequest, build_all_strategies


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


class BootstrapUQ:
    """Paired document-level bootstrap estimator and Wilson coverage validator."""

    def __init__(self, n_bootstrap: int, confidence: float, seed: int) -> None:
        """Initialize the bootstrap estimator."""
        self.n_bootstrap = int(n_bootstrap)
        self.confidence = float(confidence)
        self.seed = int(seed)

    def delta_ppl(
        self,
        doc_nll_ref: Sequence[float],
        doc_nll_q: Sequence[float],
        doc_tokens: Sequence[int],
    ) -> BootstrapInterval:
        """Compute a paired document-level bootstrap CI for ``delta_ppl``."""
        ref = np.asarray(doc_nll_ref, dtype=np.float64)
        q = np.asarray(doc_nll_q, dtype=np.float64)
        tok = np.asarray(doc_tokens, dtype=np.float64)
        n_docs = len(tok)
        point = float(math.exp(np.sum(q) / np.sum(tok)) - math.exp(np.sum(ref) / np.sum(tok)))
        rng = np.random.default_rng(self.seed)
        idx = rng.integers(0, n_docs, size=(self.n_bootstrap, n_docs))
        tok_sum = np.sum(tok[idx], axis=1)
        deltas = np.exp(np.sum(q[idx], axis=1) / tok_sum) - np.exp(np.sum(ref[idx], axis=1) / tok_sum)
        alpha = 1.0 - self.confidence
        low = float(np.quantile(deltas, alpha / 2.0))
        high = float(np.quantile(deltas, 1.0 - alpha / 2.0))
        return BootstrapInterval(point=point, low=low, high=high, width=high - low)

    def ratio_interval(
        self,
        differences: Any,
        tokens: Any,
        rng: np.random.Generator,
    ) -> tuple[float, float, float]:
        """Compute a token-weighted paired document bootstrap confidence interval."""
        diff_arr = np.asarray(differences, dtype=np.float64)
        tok_arr = np.asarray(tokens, dtype=np.float64)
        if len(tok_arr) < 2 or diff_arr.shape != tok_arr.shape or np.any(tok_arr <= 0):
            raise ValueError("Need at least two paired documents with positive token counts")
        if not np.isfinite(diff_arr).all():
            raise ValueError("Non-finite document NLL")
        sample = rng.integers(len(tok_arr), size=(self.n_bootstrap, len(tok_arr)))
        draws = diff_arr[sample].sum(axis=1) / tok_arr[sample].sum(axis=1)
        alpha = (1.0 - self.confidence) / 2.0
        low, high = np.quantile(draws, [alpha, 1.0 - alpha])
        return float(diff_arr.sum() / tok_arr.sum()), float(low), float(high)

    def __repr__(self) -> str:
        """Return an unambiguous representation of bootstrap configuration."""
        return (
            f"BootstrapUQ(n_bootstrap={self.n_bootstrap}, "
            f"confidence={self.confidence}, seed={self.seed})"
        )


class ComplexityBenchmark:
    """Empirical runtime and memory scaling benchmark suite."""

    def __init__(self, config: Config) -> None:
        """Initialize benchmark parameters from ``config``."""
        self.config = config

    def run(self) -> None:
        """Run bootstrap coverage and empirical complexity CPU benchmarks."""
        analysis = self.config["analysis"]
        folder = self.config.path("results") / "tv3"
        save_table(folder / "coverage.csv", coverage(analysis))
        q = self.config["quantization"]
        settings = {
            "seed": self.config["seed"],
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

    def __repr__(self) -> str:
        """Return a concise representation of the benchmark runner."""
        return f"ComplexityBenchmark(seed={self.config['seed']})"


def paired_document_bootstrap(
    doc_nll_ref: Sequence[float],
    doc_nll_q: Sequence[float],
    doc_tokens: Sequence[int],
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> BootstrapInterval:
    """Compatibility wrapper calling ``BootstrapUQ(...).delta_ppl(...)``."""
    return BootstrapUQ(n_bootstrap, confidence, seed).delta_ppl(doc_nll_ref, doc_nll_q, doc_tokens)


def token_iid_bootstrap(
    token_nll_ref: np.ndarray,
    token_nll_q: np.ndarray,
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> BootstrapInterval:
    """Compute a naive token-level i.i.d. bootstrap CI (demonstrates under-coverage)."""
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
    """Estimate empirical complexity exponent via ordinary least squares on log-log scale."""
    lx = np.log(np.asarray(sizes, dtype=np.float64))
    ly = np.log(np.maximum(np.asarray(times_s, dtype=np.float64), 1e-12))
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return float(slope), float(r2)


def interval(
    differences: Any,
    tokens: Any,
    settings: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Compatibility wrapper calling ``BootstrapUQ(...).ratio_interval(...)``."""
    return BootstrapUQ(
        settings["bootstrap_samples"], settings["confidence"], settings.get("bootstrap_seed", 0)
    ).ratio_interval(differences, tokens, rng)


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
    """Compatibility wrapper calling ``ComplexityBenchmark(config).run()``."""
    ComplexityBenchmark(config).run()
