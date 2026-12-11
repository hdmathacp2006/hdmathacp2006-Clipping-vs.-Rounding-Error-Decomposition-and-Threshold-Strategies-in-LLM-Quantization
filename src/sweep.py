"""Fixture threshold sweeps, error decomposition tables and the main figure."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.config import Config
from src.io import read_json, save_table, sha256_file
from src.ops import NUMPY_OPS
from src.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.strategies import ThresholdRequest, build_all_strategies
from src.synthetic import SyntheticGenerator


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
                    zero_code_fraction=float(np.mean(quantized.restored == 0)),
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


def tensor_traits(name: str, values: np.ndarray, group_size: int, severities) -> dict:
    """Measurable data traits used by the decision table: amplitude, tails, outlier density."""
    sigma = float(values.std())
    centered = values - values.mean()
    row = dict(tensor=name, n=values.size, sigma=sigma,
               max_abs_over_sigma=float(np.abs(values).max()) / sigma,
               # same ratio with sigma estimated as sqrt(2)*mean|w| (Laplace), as done for the Qwen snapshot
               max_abs_over_laplace_sigma=float(np.abs(values).max() / (np.sqrt(2) * np.abs(values).mean())),
               kurtosis=float(np.mean(centered**4) / np.mean(centered**2) ** 2))
    for severity in severities:
        fraction = float(np.mean(np.abs(values) >= severity * sigma))
        row[f"fraction_ge_{severity}sigma"] = fraction
        row[f"pG_ge_{severity}sigma"] = fraction * group_size
    return row


def qwen_tensor_traits(config: Config):
    """Per-tensor amplitude of the 196 real Qwen projections, recovered from a verified matrix snapshot.

    MinMax stores c = max|w|; ACIQ stores c = min(u*beta, max|w|) with beta = mean|w|, so
    beta = c/u whenever c < max|w|. For a Laplace law sigma = sqrt(2)*beta (assumption).
    """
    from src.io import verify_inventory
    from src.tv2_aciq import AciqLaplace

    folder = config.path("snapshots") / config["a3"]["trait_snapshot"]
    verify_inventory(folder, read_json(folder / "manifest.json")["files"])
    sweep = read_json(folder / "matrix.json")["sweep"]
    bits = config["a3"]["decision_bits"]
    u = AciqLaplace(config["quantization"]["aciq_iterations"]).optimal_alpha_ratio(bits)
    maxima = sweep[f"minmax_int{bits}"]["thresholds"]
    aciq = sweep[f"aciq_laplace_int{bits}"]["thresholds"]
    group_max = sweep[f"group128_quant_int{bits}"]["thresholds"]
    for name in sorted(maxima):
        capped = aciq[name] >= maxima[name]
        beta = aciq[name] / u
        yield dict(tensor=name, max_abs=maxima[name], aciq_threshold=aciq[name], aciq_capped=capped,
                   laplace_beta=beta if not capped else "",
                   max_abs_over_sigma=maxima[name] / (np.sqrt(2) * beta) if not capped else "",
                   max_over_mean_group_max=maxima[name] / group_max[name])


def plot_a3(folder: Path, curves, method_rows) -> None:
    """Render INT4/INT8 threshold curves on log axes so both error sources stay visible."""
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
            # x = 100(1 - p): P100 sits at 0, the 99-100 region is spread out on a symlog axis.
            xs = [100 * (1 - r["percentile"]) for r in rows]
            for metric, label in (("mse_clip", "Clipping"), ("mse_round", "Rounding"), ("mse_total", "Total")):
                axis.plot(xs, [r[metric] for r in rows], ".-", label=label)
            axis.scatter(
                100 * (1 - best["percentile"]),
                best["mse_total"],
                marker="*",
                s=120,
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
                    x = 100 * row["clip_fraction"] if granularity == "tensor" else 0.0
                    axis.scatter(x, row["mse_total"], label=row["method"], zorder=4)
            axis.set_xscale("symlog", linthresh=0.01)
            axis.set_yscale("log", nonpositive="mask")
            axis.invert_xaxis()
            axis.set(
                xlabel="100·(1 − p), percent of |w| above the threshold (symlog)",
                ylabel="Measured MSE (log)",
                title=f"INT{bits} | {granularity}",
            )
            axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "threshold_curves.png", dpi=150)
    plt.close(fig)


def run_a3(config: Config) -> list[dict]:
    """Run all CPU A3 threshold-decomposition sweeps, decision tables, and plots."""
    from src.controlled_studies import write_controlled_studies
    from src.reversal import decision_study

    folder = config.path("results") / "a3"
    values = fixture(config)
    curves = list(percentile_curves(config, values))
    methods = list(measure_fixture(config, values))
    regime, decisions = decision_study(config)
    group_size = config["quantization"]["group_size"]
    tables = {
        "percentile_sweep": curves,
        "threshold_minima": list(curve_minima(curves).values()),
        "threshold_uncertainty": list(threshold_uncertainty(config, values, curves)),
        "method_comparison": methods,
        "group_size_sweep": list(group_size_sweep(config, values)),
        "aciq_proxy": list(aciq_proxy(config, values)),
        "regime_runs": regime,
        "decision_table": decisions,
        "fixture_traits": [tensor_traits(case, tensor, group_size, config["a3"]["reversal_severities"])
                           for case, tensor in case_arrays(values, config["fixture_study"]["outlier_multiplier"]).items()],
    }
    if config["a3"].get("trait_snapshot"):
        tables["qwen_tensor_traits"] = list(qwen_tensor_traits(config))
    for name, rows in tables.items():
        save_table(folder / f"{name}.csv", rows)
    plot_a3(folder, curves, methods)
    write_controlled_studies(config, values, tables["group_size_sweep"])
    return methods
