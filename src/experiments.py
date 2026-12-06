"""Unified experiment orchestration, synthetic generators, UQ, benchmarks, and A3 studies."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from statistics import NormalDist
import struct
from tempfile import TemporaryDirectory
import time
from time import perf_counter
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

from src.checkpoint import Checkpoint, VariantCodec, load_wikitext_articles
from src.config import Config
from src.evaluator import (
    ModelEvaluator,
    QwenModel,
    ReferenceCache,
    WindowBuilder,
)
from src.io import (
    ensure_clean_dir,
    host_peak_rss_bytes,
    print_progress,
    read_json,
    save_table,
    sha256_file,
    verify_inventory,
    write_json,
)
from src.ops import NUMPY_OPS, ops_for
from src.quantize import (
    ErrorBreakdown,
    qmax_for_bits,
    quantize_groupwise_asym,
    quantize_groupwise_numpy,
    quantize_tensor,
)
from src.strategies import (
    ClipStrategy,
    Group128Asym,
    ThresholdRequest,
    build_all_strategies,
)


class SyntheticGenerator:
    """Deterministic synthetic tensor generator for regime, stress, and scaling studies."""

    @staticmethod
    def gaussian(seed: int, size: int) -> np.ndarray:
        """Generate standard normal float64 weights for complexity benchmarks."""
        return np.random.default_rng(seed).normal(size=size)

    @staticmethod
    def laplace_with_outliers(
        seed: int,
        size: int,
        fraction: float,
        severity: float,
    ) -> np.ndarray:
        """Generate a Laplace(0, 1) tensor with injected tail outliers at ``severity * std``."""
        rng = np.random.default_rng(seed)
        base = rng.laplace(size=size)
        order = rng.permutation(base.size)
        count = round(base.size * fraction)
        tensor = base.copy()
        tail_indices = order[:count]
        tensor[tail_indices] = np.where(base[tail_indices] < 0, -severity, severity) * base.std()
        return tensor

    @staticmethod
    def with_outlier_spike(values: np.ndarray, multiplier: float) -> dict[str, np.ndarray]:
        """Return ``{'original': values, 'outlier': stressed}`` with max-abs scaled by ``multiplier``."""
        outlier = values.copy()
        outlier[np.argmax(np.abs(outlier))] *= multiplier
        return {"original": values, "outlier": outlier}


@dataclass(frozen=True, slots=True)
class BootstrapInterval:
    """Confidence interval estimate produced by paired document-level bootstrap."""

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
    values = SyntheticGenerator.gaussian(settings["seed"], size)
    selector = build_all_strategies(settings["quantization"])[method]
    request = ThresholdRequest(values, settings["bits"], chunk_elements=settings["chunk"])
    threshold = float(np.max(np.abs(values)))
    rows: list[dict[str, Any]] = []
    def operation() -> None:
        if phase == "select":
            selector.select(request)
        elif method == "group128_quant":
            quantize_groupwise_numpy(values, settings["bits"], selector.group_size)
        elif method == "group128_asym":
            quantize_groupwise_asym(values, settings["bits"], selector.group_size, ops=NUMPY_OPS)
        else:
            quantize_tensor(values, settings["bits"], threshold)
    baseline = host_peak_rss_bytes()
    for repeat in range(settings["repeats"]):
        start = perf_counter()
        operation()
        elapsed = perf_counter() - start
        rows.append(
            {
                "method": method,
                "phase": phase,
                "size": size,
                "repeat": repeat,
                "seconds": elapsed,
                "peak_rss_bytes": host_peak_rss_bytes(),
                "baseline_rss_bytes": baseline,
            }
        )
    if settings.get("trace_allocations"):
        import tracemalloc

        tracemalloc.start()
        try:
            operation()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        for row in rows:
            row["peak_traced_bytes"] = peak
    return rows


class ComplexityBenchmark:
    """Empirical runtime and memory scaling benchmark suite."""

    def __init__(self, config: Config) -> None:
        """Initialize benchmark parameters from ``config``."""
        self.config = config

    def run(self) -> list[dict]:
        """Write scaling samples, medians and fitted slopes."""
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
            "trace_allocations": True,
        }
        summaries = []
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
                            samples[-1]["peak_traced_bytes"],
                        )
                    )
                    n, seconds, rss, traced = medians[-1]
                    summaries.append(dict(method=method, phase=phase, size=n,
                                          median_seconds=seconds, peak_rss_bytes=rss,
                                          baseline_rss_bytes=samples[-1]["baseline_rss_bytes"],
                                          peak_traced_bytes=traced))
                for minimum in (min(analysis["complexity_sizes"]), analysis["large_n_minimum"]):
                    subset = np.asarray([row for row in medians if row[0] >= minimum])
                    for index, metric in enumerate(("seconds", "peak_rss_bytes", "peak_traced_bytes"), start=1):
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
        save_table(folder / "complexity_summary.csv", summaries)
        return summaries

    def __repr__(self) -> str:
        """Return a concise representation of the benchmark runner."""
        return f"ComplexityBenchmark(seed={self.config['seed']})"


class ClipWeightedHistogramMse(ClipStrategy):
    """Historical 1-pass histogram selector retained for reversal and lambda_pair studies."""

    name: str = "clip_weighted_hist"
    theoretical_complexity: str = "O(n + B)"
    granularity: str = "per_tensor"

    def __init__(self, bins: int = 2048, clip_weight: float = 5.0) -> None:
        if bins < 16:
            raise ValueError(f"Histogram bins must be >= 16, got {bins}.")
        if clip_weight <= 0.0:
            raise ValueError(f"clip_weight must be > 0, got {clip_weight}.")
        self.bins = int(bins)
        self.clip_weight = float(clip_weight)

    def select(self, request: ThresholdRequest) -> float:
        backend = ops_for(request.values)
        if request.resolved_stats(backend).max_abs <= 0.0:
            return 0.0
        counts, edges = backend.abs_histogram(
            request.values,
            bins=self.bins,
            chunk_elements=request.chunk_elements,
        )
        total_count = counts.sum()
        if total_count <= 0.0 or edges[-1] <= 0.0:
            return 0.0
        candidates = edges[1:]
        centers = (edges[:-1] + candidates) * 0.5
        moments = np.stack((counts, counts * centers, counts * centers**2))
        suffix = np.cumsum(moments[:, ::-1], axis=1)[:, ::-1]
        tail_count, tail_sum, tail_squared_sum = np.pad(suffix[:, 1:], ((0, 0), (0, 1)))
        clip_sse = tail_squared_sum - 2.0 * candidates * tail_sum + candidates**2 * tail_count
        step = candidates / qmax_for_bits(request.bits)
        round_sse = (total_count - tail_count) * step**2 / 12.0
        score = self.clip_weight * np.maximum(clip_sse, 0.0) + round_sse
        return float(candidates[np.argmin(score)])

    def __repr__(self) -> str:
        return f"ClipWeightedHistogramMse(bins={self.bins}, clip_weight={self.clip_weight})"


def fixture(config: Config) -> np.ndarray:
    """Load and SHA-256 verify the Qwen3-1.7B-Base k_proj CPU fixture."""
    folder = config.path("fixture")
    source = read_json(folder / "parent.json")
    weights = folder / "weights.npy"
    if (
        source["revision"] != config["model"]["revision"]
        or source["model"] != config["model"]["repo"]
        or source["sample_npy_sha256"] != sha256_file(weights)
    ):
        raise ValueError("Fixture provenance mismatch")
    return np.load(weights, allow_pickle=False).astype(np.float64).ravel()


def case_arrays(values: np.ndarray, multiplier: float) -> dict[str, np.ndarray]:
    """Return original and outlier-spiked copies of ``values``."""
    return SyntheticGenerator.with_outlier_spike(values, multiplier)


def measure_fixture(config: Config, values: np.ndarray):
    settings = config["quantization"]
    methods = build_all_strategies(settings)
    problem_cases = case_arrays(values, config["fixture_study"]["outlier_multiplier"])
    for case, tensor in problem_cases.items():
        for bits in settings["bits"]:
            request = ThresholdRequest(tensor, bits)
            for name, strategy in methods.items():
                quantized = strategy.quantize(request)
                yield dict(
                    case=case,
                    bits=bits,
                    method=name,
                    threshold=quantized.threshold,
                    mean_scale=quantized.scale,
                    **quantized.breakdown.to_row(),
                )


def percentile_curves(config: Config, values: np.ndarray):
    q = config["quantization"]
    group_size = min(q["group_size"], values.size)
    for case, tensor in case_arrays(values, config["fixture_study"]["outlier_multiplier"]).items():
        for bits in q["bits"]:
            for percentile in sorted(set(q["percentiles"] + config["a3"]["refinement_percentiles"])):
                threshold = float(np.quantile(np.abs(tensor), percentile))
                per_tensor = quantize_tensor(tensor, bits, threshold)
                grouped, _ = quantize_groupwise_numpy(tensor, bits, group_size, percentile=percentile)
                asymmetric, _, _ = quantize_groupwise_asym(tensor, bits, group_size, percentile=percentile)
                for granularity, measured in (("tensor", per_tensor), ("group", grouped), ("group_asym", asymmetric)):
                    yield dict(
                        case=case,
                        bits=bits,
                        granularity=granularity,
                        percentile=percentile,
                        mean_threshold=measured.threshold,
                        mean_scale=measured.scale,
                        **measured.breakdown.to_row(),
                    )


def curve_minima(rows):
    minima = {}
    for row in rows:
        key = (row["case"], row["bits"], row["granularity"])
        if key not in minima or row["mse_total"] < minima[key]["mse_total"]:
            minima[key] = row
    return minima


def histogram_objectives(config: Config, values: np.ndarray):
    bins = config["fixture_study"]["bins"]
    for case, tensor in case_arrays(values, config["fixture_study"]["outlier_multiplier"]).items():
        counts, edges = NUMPY_OPS.abs_histogram(tensor, bins=bins)
        centers = (edges[:-1] + edges[1:]) * 0.5
        for bits in config["fixture_study"]["bits"]:
            for index, edge in enumerate(edges[1:], start=1):
                measured = quantize_tensor(tensor, bits, float(edge)).breakdown
                clip_proxy = np.dot(counts[index:], (centers[index:] - edge) ** 2) / tensor.size
                round_proxy = counts[:index].sum() * (edge / qmax_for_bits(bits)) ** 2 / (12 * tensor.size)
                for weight in config["fixture_study"]["lambdas"]:
                    yield dict(
                        case=case,
                        bits=bits,
                        bins=bins,
                        weight=weight,
                        threshold=edge,
                        clip_proxy=clip_proxy,
                        round_proxy=round_proxy,
                        clip_true=measured.mse_clip,
                        round_true=measured.mse_round,
                        objective_proxy=weight * clip_proxy + round_proxy,
                        objective_true=weight * measured.mse_clip + measured.mse_round,
                    )


def objective_summary(rows):
    groups = {}
    for row in rows:
        key = (row["case"], row["bits"], row["weight"])
        groups.setdefault(key, []).append(row)
    for (case, bits, weight), candidates in groups.items():
        chosen = min(candidates, key=lambda row: row["objective_proxy"])
        best = min(candidates, key=lambda row: row["objective_true"])
        yield dict(
            case=case,
            bits=bits,
            weight=weight,
            selected=chosen["threshold"],
            best_measured=best["threshold"],
            selected_true=chosen["objective_true"],
            best_true=best["objective_true"],
            objective_excess=chosen["objective_true"] - best["objective_true"],
        )


def group_size_sweep(config: Config, values: np.ndarray):
    for bits in config["quantization"]["bits"]:
        for size in sorted(set(config["a3"]["group_sizes"] + [values.size])):
            measured, scales = quantize_groupwise_numpy(values, bits, size)
            stored_codes = NUMPY_OPS.pack_int4(measured.codes) if bits == 4 else measured.codes
            with TemporaryDirectory() as temp:
                payload = Path(temp) / "variant.npz"
                np.savez(
                    payload,
                    codes=stored_codes,
                    scales=scales.astype(np.float32),
                    shape=np.asarray(values.shape),
                    bits=bits,
                    group_size=size,
                )
                size_bytes = payload.stat().st_size
            yield dict(
                bits=bits,
                group_size=size,
                groups=scales.size,
                mean_scale=measured.scale,
                fixture_npz_bytes=size_bytes,
                bits_per_weight=8 * size_bytes / values.size,
                bits_per_weight_fp32_scales=bits + 32 * scales.size / values.size,
                bits_per_weight_fp16_scales=bits + 16 * scales.size / values.size,
                **measured.breakdown.to_row(),
            )


def aciq_proxy(config: Config, values: np.ndarray):
    aciq = build_all_strategies(config["quantization"])["aciq_laplace"]
    for case, tensor in case_arrays(values, config["fixture_study"]["outlier_multiplier"]).items():
        for bits in config["quantization"]["bits"]:
            scale = float(np.mean(np.abs(tensor)))
            result = aciq.quantize(ThresholdRequest(tensor, bits))
            yield dict(
                case=case,
                bits=bits,
                threshold=result.threshold,
                laplace_scale=scale,
                clip_proxy=2 * scale**2 * np.exp(-result.threshold / scale) if scale else 0.0,
                round_proxy=result.scale**2 / 12 if scale else 0.0,
                **result.breakdown.to_row(),
            )


def measure_regime(raw, grouped, tensor, methods, design):
    fraction, severity, seed, bits = design
    scores = grouped.setdefault((fraction, severity), {name: [] for name in methods})
    for name, method in methods.items():
        result = method.quantize(ThresholdRequest(tensor, bits))
        raw.append(
            dict(
                seed=seed,
                bits=bits,
                outlier_fraction=fraction,
                amplitude_over_base_std=severity,
                method=name,
                **result.breakdown.to_row(),
            )
        )
        scores[name].append(result.breakdown.mse_total)


def decision_study(config: Config):
    settings = config["a3"]
    analysis = config["analysis"]
    methods = build_all_strategies(config["quantization"])
    raw, grouped, pair_summaries = [], {}, []
    for seed in range(settings["regime_seed"], settings["regime_seed"] + settings["regime_repeats"]):
        for fraction in settings["outlier_fractions"]:
            for severity in settings["outlier_severities"]:
                tensor = SyntheticGenerator.laplace_with_outliers(
                    seed, settings["regime_size"], fraction, severity
                )
                measure_regime(raw, grouped, tensor, methods, (fraction, severity, seed, settings["decision_bits"]))
    for (fraction, severity), results in grouped.items():
        for other in ("minmax", "group128_asym", "group128_quant"):
            differences = np.subtract(results["aciq_laplace"], results[other])
            point, low, high = interval(
                differences,
                np.ones_like(differences),
                analysis,
                np.random.default_rng(analysis["bootstrap_seed"]),
            )
            pair_summaries.append(
                dict(
                    bits=settings["decision_bits"],
                    outlier_fraction=fraction,
                    amplitude_over_base_std=severity,
                    first="aciq_laplace",
                    second=other,
                    delta_mse=point,
                    ci_low=low,
                    ci_high=high,
                    winner="aciq_laplace" if high < 0 else other if low > 0 else "uncertain",
                )
            )
    return raw, pair_summaries


def threshold_uncertainty(config: Config, values: np.ndarray, curves):
    """Resample source rows and minimize again on a fixed candidate threshold grid."""
    design = read_json(config.path("fixture") / "parent.json")
    width = design["shape"][-1]
    stride = design["sample_stride"]
    if width % stride or values.size != design["shape"][0] * (width // stride):
        raise ValueError("Fixture does not contain the same number of samples per source row")
    values_per_row = width // stride
    analysis = config["analysis"]
    rng = np.random.default_rng(analysis["bootstrap_seed"])
    row_count = values.size // values_per_row
    weights = rng.multinomial(
        row_count, np.full(row_count, 1 / row_count), size=analysis["bootstrap_samples"]
    )
    alpha = (1 - analysis["confidence"]) / 2
    for bits in config["quantization"]["bits"]:
        thresholds = sorted(
            {
                r["mean_threshold"]
                for r in curves
                if (r["case"], r["bits"], r["granularity"]) == ("original", bits, "tensor")
            }
        )
        row_mse = []
        for threshold in thresholds:
            measured = quantize_tensor(values, bits, threshold)
            squared = (values - measured.restored) ** 2
            row_mse.append(squared.reshape(row_count, values_per_row).mean(axis=1))
        matrix = np.asarray(row_mse).T
        selections = np.asarray(thresholds)[(weights @ matrix).argmin(axis=1)]
        low, high = np.quantile(selections, [alpha, 1 - alpha])
        yield dict(
            bits=bits,
            rows=row_count,
            draws=weights.shape[0],
            confidence=analysis["confidence"],
            best_threshold=thresholds[int(matrix.mean(axis=0).argmin())],
            ci_low=low,
            ci_high=high,
            candidate_count=len(thresholds),
        )


def plot_a3(folder: Path, curves, method_rows) -> None:
    """Render INT4/INT8 per-tensor and group-wise threshold curves into ``folder``."""
    from matplotlib import pyplot as plt

    cases = sorted({row["bits"] for row in curves})
    fig, axes = plt.subplots(3, len(cases), figsize=(5 * len(cases), 11), squeeze=False)
    for index, bits in enumerate(cases):
        for axis, granularity in zip(axes[:, index], ("tensor", "group", "group_asym")):
            rows = [
                r
                for r in curves
                if (r["case"], r["bits"], r["granularity"]) == ("original", bits, granularity)
            ]
            best = min(rows, key=lambda r: r["mse_total"])
            coordinate = "mean_threshold" if granularity == "tensor" else "percentile"
            scale = 1 if granularity == "tensor" else 100
            xs = [scale * r[coordinate] for r in rows]
            for metric, label in (("mse_clip", "Clipping"), ("mse_round", "Rounding"), ("mse_total", "Total")):
                axis.plot(xs, [r[metric] for r in rows], ".-", label=label)
            axis.scatter(
                scale * best[coordinate],
                best["mse_total"],
                marker="*",
                color="black",
                label=f'Grid min P{100 * best["percentile"]:g}',
                zorder=5,
            )
            for row in method_rows:
                if row["case"] != "original" or row["bits"] != bits:
                    continue
                method_granularity = {"group128_quant": "group", "group128_asym": "group_asym"}.get(
                    row["method"], "tensor"
                )
                if method_granularity == granularity:
                    axis.scatter(100 if granularity != "tensor" else row["threshold"], row["mse_total"], label=row["method"])
            axis.set(
                xlabel="Within-group percentile" if granularity != "tensor" else "Threshold",
                ylabel="Measured MSE",
                title=f"INT{bits} | {granularity}",
            )
            axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "threshold_curves.png", dpi=150)
    plt.close(fig)


def run_a3(config: Config) -> list[dict]:
    """Run all CPU A3 threshold-decomposition sweeps, decision tables, and plots."""
    folder = config.path("results") / "a3"
    values = fixture(config)
    curves = list(percentile_curves(config, values))
    methods = list(measure_fixture(config, values))
    hist = list(histogram_objectives(config, values))
    regime, decisions = decision_study(config)
    tables = {
        "percentile_sweep": curves,
        "threshold_minima": list(curve_minima(curves).values()),
        "threshold_uncertainty": list(threshold_uncertainty(config, values, curves)),
        "method_comparison": methods,
        "histogram_objectives": hist,
        "histogram_objective_summary": list(objective_summary(hist)),
        "group_size_sweep": list(group_size_sweep(config, values)),
        "aciq_proxy": list(aciq_proxy(config, values)),
        "regime_runs": regime,
        "decision_table": decisions,
    }
    for name, rows in tables.items():
        save_table(folder / f"{name}.csv", rows)
    plot_a3(folder, curves, methods)
    from src.controlled_studies import write_controlled_studies

    write_controlled_studies(config, values, tables["group_size_sweep"])
    return methods


def reversal_study(config: Config) -> None:
    """Run the reversal study comparing ``hist_lambda1`` against ``P100``."""
    folder = config.path("fixture")
    original = np.load(folder / "weights.npy").astype(np.float64)
    bits = config["fixture_study"]["bits"][0]
    qmax = (1 << (bits - 1)) - 1
    maximum = float(np.max(np.abs(original)))
    aligned = np.rint(original / maximum * qmax) * (maximum / qmax)
    stressed = original.copy()
    stressed[np.argmax(np.abs(stressed))] *= config["fixture_study"]["outlier_multiplier"]
    rows = []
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


def _lambda_thresholds(request: ThresholdRequest, design: dict[str, Any]):
    values = request.values
    for percentile in design["percentiles"]:
        yield "percentile", percentile, np.percentile(np.abs(values), percentile)
    for weight in design["lambdas"]:
        selector = ClipWeightedHistogramMse(design["bins"], weight)
        yield "lambda", weight, selector.select(request)
    _, edges = NUMPY_OPS.abs_histogram(values, bins=design["bins"])
    for index, edge in enumerate(edges[1:], start=1):
        yield "bin_edge", index, edge


def _lambda_measurements(values: np.ndarray, design: dict[str, Any]):
    stressed = values.copy()
    stressed[np.argmax(np.abs(values))] *= design["outlier_multiplier"]
    for case, tensor in (("original", values), ("outlier", stressed)):
        for bits in design["bits"]:
            request = ThresholdRequest(tensor, bits)
            for method, parameter, threshold in _lambda_thresholds(request, design):
                result = quantize_tensor(tensor, bits, float(threshold))
                yield dict(
                    case=case,
                    bits=bits,
                    method=method,
                    parameter=parameter,
                    threshold=result.threshold,
                    step=result.scale,
                    rounding_proxy_mse=(1 - result.breakdown.clip_fraction) * result.scale**2 / 12
                    if result.threshold > 0
                    else 0.0,
                    **result.breakdown.to_row(),
                )


def run_lambda_study(config: Config) -> list[dict[str, Any]]:
    """Run the CPU lambda/percentile fixture sweep and save ``results/tv3/lambda_sweep.csv``."""
    import csv

    data = config.path("fixture")
    fixture_path = data / "weights.npy"
    metadata = read_json(data / "parent.json")
    if metadata["model"] != config["model"]["repo"] or metadata["revision"] != config["model"]["revision"]:
        raise ValueError("Fixture belongs to a different model revision")
    if sha256_file(fixture_path) != metadata["sample_npy_sha256"]:
        raise ValueError("Fixture checksum mismatch")
    values = np.load(fixture_path, allow_pickle=False).astype(np.float64)
    rows = list(_lambda_measurements(values, config["fixture_study"]))
    output = config.path("results") / "tv3"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "lambda_sweep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _document_rows(run: dict[str, Any]) -> dict[int, dict[str, Any]]:
    result = run["evaluation"]["clip_weighted_hist_int4"]
    rows = result["doc_stats"]
    documents = {r["doc_index"]: r for r in rows}
    if len(documents) != len(rows) or not rows:
        raise ValueError("Missing or duplicate document IDs")
    return documents


def compare_lambda_pair(pair: Sequence[dict[str, Any]], settings: dict[str, Any]) -> dict[str, Any]:
    """Compare a paired ``(lambda=1, lambda=5)`` GPU evaluation and compute bootstrap CI."""
    first, second = pair
    if [first["weight"], second["weight"]] != [1, 5]:
        raise ValueError("Expected lambda 1 then lambda 5")
    for field in (
        "base_fingerprint",
        "source_sha256",
        "run_id",
        "assets",
        "gpu",
        "cuda",
        "packages",
        "bins",
        "bits",
        "pilot",
        "launcher_sha256",
        "checkout_commit",
    ):
        if first[field] != second[field]:
            raise ValueError(f"Unmatched {field}")
    for run in pair:
        if run["bits"] != 4:
            raise ValueError("Expected INT4")
    ref1, ref5 = [run["evaluation"]["fp32_reference"] for run in pair]
    if ref1["windows_sha256"] != ref5["windows_sha256"]:
        raise ValueError("Unmatched evaluation windows")
    ref_docs1, ref_docs5 = [{d["doc_index"]: d for d in ref["doc_stats"]} for ref in (ref1, ref5)]
    if ref_docs1.keys() != ref_docs5.keys():
        raise ValueError("Unmatched FP32 documents")
    for key, row in ref_docs1.items():
        other = ref_docs5[key]
        if row["tokens"] != other["tokens"] or not np.isclose(row["nll"], other["nll"], rtol=1e-6, atol=1e-8):
            raise ValueError("Inconsistent FP32 baseline")
    docs1, docs5 = map(_document_rows, pair)
    if docs1.keys() != docs5.keys() or docs1.keys() != ref_docs1.keys():
        raise ValueError("Unmatched document IDs")
    differences, tokens = [], []
    for key in sorted(docs1):
        a, b = docs1[key], docs5[key]
        if a["tokens"] != b["tokens"] or a["tokens"] != ref_docs1[key]["tokens"]:
            raise ValueError("Unmatched token counts")
        differences.append(b["nll"] - a["nll"])
        tokens.append(a["tokens"])
    point, low, high = interval(
        differences,
        tokens,
        settings,
        np.random.default_rng(settings["bootstrap_seed"]),
    )
    return dict(
        run_id=first["run_id"],
        pilot=first["pilot"],
        documents=len(tokens),
        tokens=sum(tokens),
        delta_nll_per_token=point,
        ci_low=low,
        ci_high=high,
        confidence=settings["confidence"],
        draws=settings["bootstrap_samples"],
    )


def analyze_lambda_pair(directory: Path, stage: str, config: Config) -> dict[str, Any]:
    """Verify and analyze a saved ``lambda_pair`` snapshot directory, writing CSV tables."""
    names = [f"{stage}-lambda{w}.json" for w in (1, 5)]
    inventory = read_json(directory / f"{stage}-manifest.json")["files"]
    if set(inventory) != set(names):
        raise ValueError("Incomplete pair manifest")
    verify_inventory(directory, inventory)
    pair = [read_json(directory / n) for n in names]
    if any(run["pilot"] != (stage == "pilot") for run in pair):
        raise ValueError("Unexpected evaluation stage")
    row = compare_lambda_pair(pair, config["analysis"])
    output = config.path("results") / "tv3" / directory.name / stage
    save_table(output / "uncertainty_ci.csv", [row])
    save_table(
        output / "sensitivity_and_budget.csv",
        (
            dict(
                weight=run["weight"],
                gpu_function_hours=run["elapsed_gpu_function_s"] / 3600,
                ppl=run["evaluation"]["clip_weighted_hist_int4"]["ppl"],
                model_weight_bytes=run["evaluation"]["clip_weighted_hist_int4"]["model_weight_bytes"],
                inference_seconds_median=np.median(
                    run["evaluation"]["clip_weighted_hist_int4"]["inference_timing"]["seconds"]
                ),
            )
            for run in pair
        ),
    )
    measured = []
    for run in pair:
        sweep = run["sweep"]["clip_weighted_hist_int4"]
        result = run["evaluation"]["clip_weighted_hist_int4"]
        reference = run["evaluation"]["fp32_reference"]
        measured.append(
            dict(
                weight=run["weight"],
                bits=run["bits"],
                bins=run["bins"],
                documents=len(result["doc_stats"]),
                tokens=result["total_tokens"],
                mse_clip=sweep["mse_clip"],
                mse_round=sweep["mse_round"],
                mse_cross=sweep["mse_cross"],
                mse_total=sweep["mse_total"],
                logits_l2=result["logits_l2"],
                nll_per_token=result["total_nll"] / result["total_tokens"],
                ppl=result["ppl"],
                fp32_ppl=reference["ppl"],
                inference_seconds=np.median(result["inference_timing"]["seconds"]),
                gpu_function_seconds=run["elapsed_gpu_function_s"],
                bytes=result["model_weight_bytes"],
            )
        )
    save_table(output / "paired_metrics.csv", measured)
    return row


class A3Suite:
    """OOP orchestrator for CPU A3 threshold sweeps, lambda study, and reversal study."""

    def __init__(self, config: Config) -> None:
        """Initialize the suite with a validated ``Config``."""
        self.config = config

    def run_sweeps(self) -> list[dict]:
        """Run all A3 threshold-decomposition sweeps, decision tables, and plots."""
        return run_a3(self.config)

    def run_reversal(self) -> None:
        """Run the reversal study comparing ``hist_lambda1`` against ``P100``."""
        reversal_study(self.config)

    def run_lambda(self) -> list[dict[str, Any]]:
        """Run the CPU lambda/percentile fixture sweep."""
        return run_lambda_study(self.config)

    def run_all(self) -> list[dict]:
        """Execute both A3 sweeps and reversal study."""
        methods = self.run_sweeps()
        self.run_reversal()
        return methods

    def __repr__(self) -> str:
        """Return a concise representation of the A3 suite."""
        return f"A3Suite(seed={self.config['seed']})"


A3ExperimentSuite = A3Suite


def run_directory(base_dir: str | Path, run_id: str) -> Path:
    """Return the validated run directory for ``run_id`` under ``base_dir``."""
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    return Path(base_dir) / run_id


class SnapshotStore:
    """Manage atomic persistence and SHA-256 verification of run snapshots."""

    def __init__(self, root: str | Path) -> None:
        """Initialize the snapshot store at ``root``."""
        self.root = ensure_clean_dir(root)
        self.snapshot_dir = ensure_clean_dir(self.root / "snapshot")

    def save_artifact(self, name: str, payload: Any) -> Path:
        """Write a JSON artifact inside the snapshot directory."""
        return write_json(self.snapshot_dir / name, payload)

    def finalize_manifest(self, config_fingerprint: str) -> Path:
        """Compute SHA-256 hashes of all snapshot JSON files and write ``manifest.json``."""
        files: dict[str, str] = {}
        for path in sorted(self.snapshot_dir.glob("*.json")):
            if path.name == "manifest.json":
                continue
            files[path.name] = sha256_file(path)
        manifest = {
            "config_fingerprint": config_fingerprint,
            "files": files,
        }
        return write_json(self.snapshot_dir / "manifest.json", manifest)


class WeightSweeper:
    """Sweep all clipping strategies across a stream of weight tensors in float64."""

    def __init__(
        self,
        strategies: dict[str, ClipStrategy],
        bits_list: tuple[int, ...],
        chunk_elements: int = 1_048_576,
    ) -> None:
        """Initialize the weight sweeper."""
        self.strategies = strategies
        self.bits_list = bits_list
        self.chunk_elements = int(chunk_elements)

    def run(self, tensors: Iterable[tuple[str, Any]]) -> dict[str, Any]:
        """Run all strategies over ``tensors`` and aggregate exact float64 MSE breakdowns."""
        totals: dict[tuple[str, int], ErrorBreakdown] = {
            (m, b): ErrorBreakdown.empty()
            for m in self.strategies
            for b in self.bits_list
        }
        thresholds: dict[tuple[str, int], dict[str, float]] = {
            (m, b): {} for m in self.strategies for b in self.bits_list
        }
        elapsed: dict[tuple[str, int], float] = {
            (m, b): 0.0 for m in self.strategies for b in self.bits_list
        }

        for name, tensor in tensors:
            backend = ops_for(tensor)
            st = backend.stats(tensor)
            for bits in self.bits_list:
                req = ThresholdRequest(
                    values=tensor,
                    bits=bits,
                    stats=st,
                    chunk_elements=self.chunk_elements,
                )
                for m_name, strategy in self.strategies.items():
                    t0 = time.perf_counter()
                    res = strategy.quantize(req)
                    elapsed[(m_name, bits)] += time.perf_counter() - t0
                    totals[(m_name, bits)] = totals[(m_name, bits)] + res.breakdown
                    thresholds[(m_name, bits)][name] = res.threshold

        summary: dict[str, Any] = {}
        for (m_name, bits), brk in totals.items():
            key = f"{m_name}_int{bits}"
            strat = self.strategies[m_name]
            summary[key] = {
                "method": m_name,
                "bits": bits,
                "granularity": strat.granularity,
                "group_size": getattr(strat, "group_size", None),
                "elapsed_s": elapsed[(m_name, bits)],
                "peak_rss_bytes": host_peak_rss_bytes(),
                **brk.to_row(),
                "thresholds": thresholds[(m_name, bits)],
            }
        return summary


def clear_cuda_cache(device: str) -> None:
    """Release unused CUDA allocator blocks when running on GPU."""
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def no_grad_context() -> Any:
    """Return ``torch.no_grad()`` context manager lazily."""
    import torch

    return torch.no_grad()


class EvaluationStage:
    """Coordinate FP32 reference and quantized variant evaluations on WikiText-2."""

    def __init__(self, config: Config, assets_root: Path, run_root: Path) -> None:
        """Initialize the evaluation stage."""
        self.config = config
        self.assets_root = assets_root
        self.run_root = run_root

    def load_eval_windows(self, pilot: bool) -> tuple[Any, ...]:
        """Tokenize WikiText-2 articles locally and build non-overlapping sliding windows."""
        from transformers import AutoTokenizer

        manifest = read_json(self.assets_root / "manifest.json")
        articles = load_wikitext_articles(
            self.assets_root / manifest["dataset_parquet"],
            self.config["dataset"]["article_heading"],
        )
        eval_cfg = self.config["evaluation"]
        if pilot:
            articles = articles[: int(eval_cfg["pilot_articles"])]
        tokenizer = AutoTokenizer.from_pretrained(
            str(self.assets_root / "model"), local_files_only=True
        )
        doc_tokens = [tokenizer.encode(text, add_special_tokens=False) for text in articles]
        builder = WindowBuilder(context=int(eval_cfg["context"]), stride=int(eval_cfg["stride"]))
        windows = builder.build(doc_tokens)
        builder.verify_no_duplicates(windows, [len(tokens) for tokens in doc_tokens])
        if not pilot:
            return windows
        by_doc: dict[int, list[Any]] = {}
        for window in windows:
            by_doc.setdefault(window.doc_index, []).append(window)
        selected: list[Any] = []
        for column in range(max((len(group) for group in by_doc.values()), default=0)):
            selected.extend(group[column] for group in by_doc.values() if column < len(group))
            if len(selected) >= int(eval_cfg["pilot_windows"]):
                break
        return tuple(selected[: int(eval_cfg["pilot_windows"])])

    def ensure_variant_file(
        self,
        checkpoint: Checkpoint,
        codec: VariantCodec,
        tensor_names: tuple[str, ...],
        key: str,
        entry: dict[str, Any],
        device: str,
    ) -> tuple[Path, int]:
        """Reuse an existing compressed variant file or create it on ``device``."""
        variant_file = self.run_root / "variants" / f"{key}.safetensors"
        if variant_file.exists():
            return variant_file, variant_file.stat().st_size
        group_quant_fn = None
        if entry.get("method") == Group128Asym.name:
            group_asym = Group128Asym(group_size=int(entry["group_size"]))
            group_quant_fn = lambda t, b, _g: group_asym.quantize_with_scales_and_zps(
                ThresholdRequest(t, b)
            )
        saved = codec.save_variant(
            checkpoint=checkpoint,
            tensor_names=tensor_names,
            thresholds=entry["thresholds"],
            bits=int(entry["bits"]),
            output_path=variant_file,
            device=device,
            group_size=entry.get("group_size"),
            group_quant_fn=group_quant_fn,
        )
        return variant_file, int(saved["bytes"])

    def restore_original_weights(
        self,
        state_dict: dict[str, Any],
        backup_weights: dict[str, Any] | None,
        checkpoint: Checkpoint,
        tensor_names: tuple[str, ...],
        device: str,
    ) -> None:
        """Restore original FP32 model weights from VRAM backup or disk shards."""
        with no_grad_context():
            if backup_weights is not None:
                for name, orig in backup_weights.items():
                    state_dict[name].copy_(orig)
            else:
                for name, orig in checkpoint.iter_tensors(tensor_names, device="cpu"):
                    state_dict[name].copy_(orig.to(device=device, dtype=state_dict[name].dtype))

    def _score_variant(self, evaluator: ModelEvaluator, label: str) -> dict:
        import torch

        device = evaluator.model.device
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        score = evaluator.evaluate(reference=False, label=label, batch_size=int(self.config["evaluation"]["batch_size"]))
        if str(device).startswith("cuda"):
            score["forward_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        return score

    @staticmethod
    def _load_storage_weights(state_dict: dict, path: Path) -> None:
        import torch

        stored = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        with no_grad_context():
            for name, value in stored.items():
                state_dict[name].copy_(value)

    def run(self, sweep_summary: dict[str, Any], pilot: bool, device: str) -> dict[str, Any]:
        """Evaluate FP32 baseline and quantized variants on WikiText-2 windows."""
        eval_cfg = self.config["evaluation"]
        batch_size = int(eval_cfg.get("batch_size", 128))
        windows = self.load_eval_windows(pilot=pilot)

        window_hash = hashlib.sha256()
        for window in windows:
            window_hash.update(
                struct.pack(
                    "<4Q",
                    window.doc_index,
                    window.window_index,
                    window.scored_start,
                    len(window.token_ids),
                )
            )
            window_hash.update(struct.pack(f"<{len(window.token_ids)}I", *window.token_ids))

        qwen = QwenModel(self.assets_root / "model", device=device)
        evaluator = ModelEvaluator(
            model=qwen,
            windows=windows,
            cache=ReferenceCache(cache_dir=None),
            logits_positions_per_window=int(eval_cfg["logits_positions_per_window"]),
        )
        ref = evaluator.evaluate(reference=True, label="fp32_ref", batch_size=batch_size)
        ref["inference_timing"] = qwen.inference_seconds(windows, eval_cfg)
        ref["windows_sha256"] = window_hash.hexdigest()
        if eval_cfg.get("repeat_fp32_reference", False):
            repeat = self._score_variant(evaluator, "fp32_reference_repeat")
            if "forward_peak_allocated_bytes" in repeat:
                ref["forward_peak_allocated_bytes"] = repeat["forward_peak_allocated_bytes"]
            ref["fp32_repeat_max_doc_nll_per_token_delta"] = max(
                abs(a["nll"] - b["nll"]) / a["tokens"]
                for a, b in zip(ref["doc_stats"], repeat["doc_stats"], strict=True)
            )
        results: dict[str, Any] = {"fp32_reference": ref}
        print_progress(
            0, len(sweep_summary), "fp32_reference", f"PPL={ref['ppl']:.4f} | {ref['elapsed_s']:.1f}s"
        )

        checkpoint = Checkpoint(self.assets_root / "model")
        codec = VariantCodec()
        tensor_names = self.config.target_tensor_names()
        state_dict = qwen.model.state_dict()
        import torch

        weight_dir = self.run_root / "weight_sizes"
        weight_dir.mkdir(parents=True, exist_ok=True)
        reference_path = weight_dir / "fp32.pt"
        torch.save(state_dict, reference_path)
        ref["model_weight_bytes"] = reference_path.stat().st_size
        target_set = set(tensor_names)
        shared_path = weight_dir / "unquantized.pt"
        torch.save({k: v for k, v in state_dict.items() if k not in target_set}, shared_path)
        shared_bytes = shared_path.stat().st_size
        backup = (
            {k: state_dict[k].detach().clone() for k in tensor_names}
            if int(self.config["model"]["layers"]) <= 32
            else None
        )
        for idx, (key, entry) in enumerate(sweep_summary.items(), start=1):
            variant_file, variant_bytes = self.ensure_variant_file(
                checkpoint, codec, tensor_names, key, entry, device
            )
            qwen.synchronize()
            restore_start = perf_counter()
            restored = codec.restore_variant(variant_file, device="cpu")
            with no_grad_context():
                for k, v in restored.items():
                    state_dict[k].copy_(v.to(device=device, dtype=state_dict[k].dtype))
            del restored
            qwen.synchronize()
            restore_seconds = perf_counter() - restore_start
            eval_res = self._score_variant(evaluator, key)
            eval_res["restore_seconds"] = restore_seconds
            eval_res["inference_timing"] = qwen.inference_seconds(windows, eval_cfg)
            eval_res["delta_ppl"] = eval_res["ppl"] - ref["ppl"]
            eval_res["variant_bytes"] = variant_bytes
            eval_res["unquantized_weight_bytes"] = shared_bytes
            eval_res["model_weight_bytes"] = shared_bytes + variant_bytes
            results[key] = eval_res
            print_progress(
                idx,
                len(sweep_summary),
                key,
                f"PPL={eval_res['ppl']:.4f} | dPPL={eval_res['delta_ppl']:+.4f} | {eval_res['elapsed_s']:.1f}s",
            )
            self.restore_original_weights(state_dict, backup, checkpoint, tensor_names, device)
            clear_cuda_cache(device)
        float_modes = [
            ("float16_storage", torch.float16, "include_fp16_storage"),
            ("bfloat16_storage", torch.bfloat16, "include_bfloat16_storage"),
        ]
        for index, (label, dtype, _) in enumerate(mode for mode in float_modes if eval_cfg.get(mode[2])):
            if index:
                self._load_storage_weights(state_dict, reference_path)
            path = weight_dir / f"{label}.pt"
            torch.save({k: v.to(device="cpu", dtype=dtype) if v.is_floating_point() else v.cpu()
                        for k, v in state_dict.items()}, path)
            qwen.synchronize()
            restore_start = perf_counter()
            self._load_storage_weights(state_dict, path)
            qwen.synchronize()
            restore_seconds = perf_counter() - restore_start
            result = self._score_variant(evaluator, label)
            result["inference_timing"] = qwen.inference_seconds(windows, eval_cfg)
            result["model_weight_bytes"] = path.stat().st_size
            result["delta_ppl"] = result["ppl"] - ref["ppl"]
            result["restore_seconds"] = restore_seconds
            results[label] = result
            path.unlink()
        reference_path.unlink()
        return results


class ExperimentRunner:
    """Top-level orchestrator for GPU A100 Modal runs and snapshot export."""

    def __init__(
        self,
        config: Config,
        assets_root: str | Path,
        runs_root: str | Path,
        run_id: str,
        commit_hook: Callable[[], None] | None = None,
    ) -> None:
        """Initialize the experiment runner."""
        self.config = config
        self.assets_root = Path(assets_root)
        self.root = run_directory(runs_root, run_id)
        self.store = SnapshotStore(self.root)
        self.commit_hook = commit_hook

    def sweep(self, device: str = "cuda:0", strategy: str = "") -> dict[str, Any]:
        """Sweep all target linear projections for the requested strategies."""
        q_cfg = self.config["quantization"]
        strategies = build_all_strategies(q_cfg)
        if strategy == Group128Asym.name:
            strategies = {
                Group128Asym.name: Group128Asym(
                    group_size=int(q_cfg["group_size"]),
                )
            }
        elif strategy:
            if strategy not in strategies:
                raise ValueError(f"Unknown strategy {strategy!r}. Choose from {list(strategies)}.")
            strategies = {strategy: strategies[strategy]}
        checkpoint = Checkpoint(self.assets_root / "model")
        bits_list = tuple(int(b) for b in self.config["quantization"]["bits"])
        sweeper = WeightSweeper(
            strategies=strategies,
            bits_list=bits_list,
            chunk_elements=int(self.config["quantization"]["chunk_elements"]),
        )
        summary = sweeper.run(
            checkpoint.iter_tensors(self.config.target_tensor_names(), device=device)
        )
        self.store.save_artifact("sweep_summary.json", summary)
        if self.commit_hook is not None:
            self.commit_hook()
        return summary

    def evaluate(self, pilot: bool = False, device: str = "cuda:0") -> dict[str, Any]:
        """Run FP32 reference and quantized variant evaluations on WikiText-2."""
        sweep_summary = read_json(self.store.snapshot_dir / "sweep_summary.json")
        stage = EvaluationStage(self.config, self.assets_root, self.root)
        results = stage.run(sweep_summary, pilot=pilot, device=device)
        filename = "pilot_eval.json" if pilot else "eval_summary.json"
        self.store.save_artifact(filename, results)
        if self.commit_hook is not None:
            self.commit_hook()
        return results

    def export(self) -> Path:
        """Finalize the SHA-256 snapshot manifest for local CPU reporting."""
        manifest_path = self.store.finalize_manifest(self.config.fingerprint)
        if self.commit_hook is not None:
            self.commit_hook()
        return manifest_path
