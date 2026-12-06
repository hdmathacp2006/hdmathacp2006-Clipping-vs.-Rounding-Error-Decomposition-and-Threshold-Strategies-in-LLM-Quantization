"""Shared threshold sweeps and comparisons for the four A3 strategies."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.core.config import Config
from src.core.io import read_json, save_table, sha256_file
from src.core.ops import NUMPY_OPS, ops_for
from src.core.quantize import quantize_groupwise_numpy, quantize_tensor, qmax_for_bits
from src.methods import ClipStrategy, ThresholdRequest, build_all_strategies
from src.experiments.stats import interval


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
    folder = config.path("fixture")
    source = read_json(folder / "parent.json")
    weights = folder / "weights.npy"
    if (source["revision"] != config["model"]["revision"]
            or source["model"] != config["model"]["repo"]
            or source["sample_npy_sha256"] != sha256_file(weights)):
        raise ValueError("Fixture provenance mismatch")
    return np.load(weights, allow_pickle=False).astype(np.float64).ravel()


def measure_fixture(config: Config, values: np.ndarray):
    settings = config["quantization"]
    methods = build_all_strategies(settings)
    problem_cases = case_arrays(values, config["fixture_study"]["outlier_multiplier"])
    for case, tensor in problem_cases.items():
        for bits in settings["bits"]:
            request = ThresholdRequest(tensor, bits)
            for name, strategy in methods.items():
                quantized = strategy.quantize(request)
                yield dict(case=case, bits=bits, method=name, threshold=quantized.threshold,
                           mean_scale=quantized.scale, **quantized.breakdown.to_row())


def case_arrays(values, multiplier):
    outlier = values.copy()
    outlier[np.argmax(np.abs(outlier))] *= multiplier
    return {"original": values, "outlier": outlier}


def percentile_curves(config: Config, values: np.ndarray):
    q = config["quantization"]
    group_size = min(q["group_size"], values.size)
    for case, tensor in case_arrays(values, config["fixture_study"]["outlier_multiplier"]).items():
        for bits in q["bits"]:
            for percentile in sorted(set(q["percentiles"] + config["a3"]["refinement_percentiles"])):
                threshold = float(np.quantile(np.abs(tensor), percentile))
                per_tensor = quantize_tensor(tensor, bits, threshold)
                grouped, _ = quantize_groupwise_numpy(tensor, bits, group_size, percentile=percentile)
                for granularity, measured in (("tensor", per_tensor), ("group", grouped)):
                    yield dict(case=case, bits=bits, granularity=granularity, percentile=percentile,
                               mean_threshold=measured.threshold, mean_scale=measured.scale,
                               **measured.breakdown.to_row())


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
                clip_proxy = np.dot(counts[index:], (centers[index:]-edge)**2) / tensor.size
                round_proxy = counts[:index].sum() * (edge/qmax_for_bits(bits))**2 / (12*tensor.size)
                for weight in config["fixture_study"]["lambdas"]:
                    yield dict(case=case, bits=bits, bins=bins, weight=weight, threshold=edge,
                               clip_proxy=clip_proxy, round_proxy=round_proxy,
                               clip_true=measured.mse_clip, round_true=measured.mse_round,
                               objective_proxy=weight*clip_proxy+round_proxy,
                               objective_true=weight*measured.mse_clip+measured.mse_round)


def objective_summary(rows):
    groups = {}
    for row in rows:
        key = (row["case"], row["bits"], row["weight"])
        groups.setdefault(key, []).append(row)
    for (case, bits, weight), candidates in groups.items():
        chosen = min(candidates, key=lambda row: row["objective_proxy"])
        best = min(candidates, key=lambda row: row["objective_true"])
        yield dict(case=case, bits=bits, weight=weight, selected=chosen["threshold"],
                   best_measured=best["threshold"], selected_true=chosen["objective_true"],
                   best_true=best["objective_true"],
                   objective_excess=chosen["objective_true"]-best["objective_true"])


def group_size_sweep(config: Config, values: np.ndarray):
    for bits in config["quantization"]["bits"]:
        for size in sorted(set(config["a3"]["group_sizes"] + [values.size])):
            measured, scales = quantize_groupwise_numpy(values, bits, size)
            stored_codes = NUMPY_OPS.pack_int4(measured.codes) if bits == 4 else measured.codes
            with TemporaryDirectory() as temp:
                payload = Path(temp) / "variant.npz"
                np.savez(payload, codes=stored_codes, scales=scales.astype(np.float32),
                         shape=np.asarray(values.shape), bits=bits, group_size=size)
                size_bytes = payload.stat().st_size
            yield dict(bits=bits, group_size=size, groups=scales.size,
                       mean_scale=measured.scale, fixture_npz_bytes=size_bytes,
                       bits_per_weight=8*size_bytes/values.size, **measured.breakdown.to_row())


def aciq_proxy(config: Config, values: np.ndarray):
    aciq = build_all_strategies(config["quantization"])["aciq_laplace"]
    for case, tensor in case_arrays(values, config["fixture_study"]["outlier_multiplier"]).items():
        for bits in config["quantization"]["bits"]:
            scale = float(np.mean(np.abs(tensor)))
            result = aciq.quantize(ThresholdRequest(tensor, bits))
            yield dict(case=case, bits=bits, threshold=result.threshold, laplace_scale=scale,
                       clip_proxy=2*scale**2*np.exp(-result.threshold/scale) if scale else 0.0,
                       round_proxy=result.scale**2/12 if scale else 0.0,
                       **result.breakdown.to_row())


def decision_study(config: Config):
    settings = config["a3"]
    analysis = config["analysis"]
    methods = build_all_strategies(config["quantization"])
    raw, grouped, pair_summaries = [], {}, []
    for seed in settings["regime_seeds"]:
        rng = np.random.default_rng(seed)
        base = rng.laplace(size=settings["regime_size"])
        order = rng.permutation(base.size)
        for fraction in settings["outlier_fractions"]:
            count = round(base.size * fraction)
            for severity in settings["outlier_severities"]:
                tensor = base.copy()
                tail_indices = order[:count]
                tensor[tail_indices] = np.where(base[tail_indices] < 0, -severity, severity) * base.std()
                measure_regime(raw, grouped, tensor, methods, (fraction, severity, seed, settings["decision_bits"]))
    for (fraction, severity), results in grouped.items():
        for other in ("minmax", "group128_asym", "group128_quant"):
            differences = np.subtract(results["aciq_laplace"], results[other])
            point, low, high = interval(differences, np.ones_like(differences), analysis,
                                         np.random.default_rng(analysis["bootstrap_seed"]))
            pair_summaries.append(dict(bits=settings["decision_bits"], outlier_fraction=fraction,
                amplitude_over_base_std=severity, first="aciq_laplace", second=other,
                delta_mse=point, ci_low=low, ci_high=high,
                winner="aciq_laplace" if high < 0 else other if low > 0 else "uncertain"))
    return raw, pair_summaries


def measure_regime(raw, grouped, tensor, methods, design):
    fraction, severity, seed, bits = design
    scores = grouped.setdefault((fraction, severity), {name: [] for name in methods})
    for name, method in methods.items():
        result = method.quantize(ThresholdRequest(tensor, bits))
        raw.append(dict(seed=seed, bits=bits, outlier_fraction=fraction,
                        amplitude_over_base_std=severity, method=name, **result.breakdown.to_row()))
        scores[name].append(result.breakdown.mse_total)


def plot_a3(folder: Path, curves, method_rows):
    from matplotlib import pyplot as plt

    cases = sorted({row["bits"] for row in curves})
    fig, axes = plt.subplots(2, len(cases), figsize=(5*len(cases), 8), squeeze=False)
    for index, bits in enumerate(cases):
        for axis, granularity in zip(axes[:, index], ("tensor", "group")):
            rows = [r for r in curves if (r["case"], r["bits"], r["granularity"]) ==
                    ("original", bits, granularity)]
            best = min(rows, key=lambda r: r["mse_total"])
            coordinate = "mean_threshold" if granularity == "tensor" else "percentile"
            scale = 1 if granularity == "tensor" else 100
            xs = [scale*r[coordinate] for r in rows]
            for metric, label in (("mse_clip", "Clipping"), ("mse_round", "Rounding"), ("mse_total", "Total")):
                axis.plot(xs, [r[metric] for r in rows], ".-", label=label)
            axis.scatter(scale*best[coordinate], best["mse_total"], marker="*", color="black",
                         label=f'Grid min P{100*best["percentile"]:g}', zorder=5)
            for row in method_rows:
                if row["case"] != "original" or row["bits"] != bits:
                    continue
                grouped = row["method"] in ("group128_quant", "group128_asym")
                if grouped == (granularity == "group"):
                    axis.scatter(100 if grouped else row["threshold"], row["mse_total"], label=row["method"])
            axis.set(xlabel="Within-group percentile" if granularity == "group" else "Threshold",
                     ylabel="Measured MSE", title=f"INT{bits} | {granularity}")
            axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "threshold_curves.png", dpi=150)
    plt.close(fig)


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
    weights = rng.multinomial(row_count, np.full(row_count, 1/row_count),
                              size=analysis["bootstrap_samples"])
    alpha = (1-analysis["confidence"])/2
    for bits in config["quantization"]["bits"]:
        thresholds = sorted({r["mean_threshold"] for r in curves
                             if (r["case"], r["bits"], r["granularity"]) == ("original", bits, "tensor")})
        row_mse = []
        for threshold in thresholds:
            measured = quantize_tensor(values, bits, threshold)
            squared = (values - measured.restored)**2
            row_mse.append(squared.reshape(row_count, values_per_row).mean(axis=1))
        matrix = np.asarray(row_mse).T
        selections = np.asarray(thresholds)[(weights @ matrix).argmin(axis=1)]
        low, high = np.quantile(selections, [alpha, 1-alpha])
        yield dict(bits=bits, rows=row_count, draws=weights.shape[0], confidence=analysis["confidence"],
                   best_threshold=thresholds[int(matrix.mean(axis=0).argmin())],
                   ci_low=low, ci_high=high, candidate_count=len(thresholds))


def run_a3(config: Config):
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


class A3ExperimentSuite:
    """OOP orchestrator for CPU A3 threshold sweeps, decision tables, and reversal study."""

    def __init__(self, config: Config) -> None:
        """Initialize the suite with a validated ``Config``."""
        self.config = config

    def run_sweeps(self) -> list[dict]:
        """Run all A3 threshold-decomposition sweeps, decision tables, and plots."""
        return run_a3(self.config)

    def run_reversal(self) -> None:
        """Run the reversal study comparing ``hist_lambda1`` against ``P100``."""
        reversal_study(self.config)

    def run_all(self) -> list[dict]:
        """Execute both A3 sweeps and reversal study."""
        methods = self.run_sweeps()
        self.run_reversal()
        return methods

    def __repr__(self) -> str:
        """Return a concise representation of the A3 suite."""
        return f"A3ExperimentSuite(seed={self.config['seed']})"
