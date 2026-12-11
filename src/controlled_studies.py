"""Controlled A3 experiments for outlier density, zero-point offset and float storage."""
from __future__ import annotations

import math

import numpy as np

from src.config import Config
from src.uncertainty import interval
from src.io import save_table
from src.quantize import quantize_groupwise_asym, quantize_groupwise_numpy
from src.strategies import ThresholdRequest, build_all_strategies


def outlier_density(config: Config) -> tuple[list[dict], list[dict]]:
    """Measure paired methods under a fixed amplitude and an exact outlier count."""
    settings = config["a3"]
    methods = build_all_strategies(config["quantization"])
    n, bits = settings["regime_size"], settings["decision_bits"]
    seeds = range(settings["regime_seed"], settings["regime_seed"] + settings["regime_repeats"])
    samples = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        clean = rng.laplace(0.0, 1 / math.sqrt(2), n)
        order, signs = rng.permutation(n), rng.choice([-1, 1], n)
        sigma = clean.std()
        for severity in settings["reversal_severities"]:
            for fraction in settings["reversal_fractions"]:
                indices = order[:round(n * fraction)]
                data = clean.copy()
                data[indices] = severity * sigma * signs[:indices.size]
                flags = np.zeros(n, dtype=bool)
                flags[indices] = True
                request = ThresholdRequest(data, bits)
                baseline = {m: methods[m].quantize(request).breakdown.mse_total for m in ("minmax", "aciq_laplace")}
                for group_size in settings["reversal_group_sizes"]:
                    symmetric, _ = quantize_groupwise_numpy(data, bits, group_size)
                    asymmetric, _, _ = quantize_groupwise_asym(data, bits, group_size)
                    occupied_fraction = float(np.logical_or.reduceat(flags, np.arange(0, n, group_size)).mean())
                    samples.append(dict(seed=seed, bits=bits, group_size=group_size, severity=severity,
                                        p=indices.size / n, p_times_group=indices.size * group_size / n,
                                        groups_hit=occupied_fraction, minmax=baseline["minmax"],
                                        aciq_laplace=baseline["aciq_laplace"], group128_quant=symmetric.breakdown.mse_total,
                                        group128_asym=asymmetric.breakdown.mse_total,
                                        sym_clip=symmetric.breakdown.mse_clip, sym_round=symmetric.breakdown.mse_round,
                                        asym_clip=asymmetric.breakdown.mse_clip, asym_round=asymmetric.breakdown.mse_round))

    by_design: dict[tuple[float, float, int], list[dict]] = {}
    for row in samples:
        by_design.setdefault((row["severity"], row["p"], row["group_size"]), []).append(row)
    summaries = []
    analysis = config["analysis"]
    for (severity, p, size), runs in sorted(by_design.items()):
        for method in ("group128_quant", "group128_asym"):
            first = np.array([r[method] for r in runs])
            aciq = np.array([r["aciq_laplace"] for r in runs])
            point, low, high = interval(
                first - aciq, np.ones(first.size), analysis, np.random.default_rng(analysis["bootstrap_seed"])
            )
            summaries.append(dict(severity=severity, p=p, group_size=size, p_times_group=p * size,
                                  groups_hit=np.mean([r["groups_hit"] for r in runs]), seeds=len(runs),
                                  method=method, method_mse=first.mean(), aciq_mse=aciq.mean(),
                                  minmax_mse=np.mean([r["minmax"] for r in runs]),
                                  delta_vs_aciq=point, ci_low=low, ci_high=high,
                                  winner=method if high < 0 else "aciq_laplace" if low > 0 else "uncertain"))
    return samples, summaries


def midpoint_study(config: Config) -> list[dict]:
    """Shift an exact INT4 grid while keeping its width and weights per level fixed."""
    size = config["quantization"]["group_size"]
    center_offsets = config["a3"]["center_shifts"]
    values = np.resize(np.arange(-7, 8), size) / 7
    rows = []
    for shift in center_offsets:
        shifted = values + shift
        sym, _ = quantize_groupwise_numpy(shifted, 4, size)
        asym, _, zps = quantize_groupwise_asym(shifted, 4, size)
        lo, hi = float(shifted.min()), float(shifted.max())
        affine_mse = {}
        for intervals in (14, 15):
            step = (hi - lo) / intervals
            restored = lo + np.rint((shifted - lo) / step) * step
            affine_mse[intervals] = np.mean((shifted - restored) ** 2)
        rows.append(dict(shift=shift, group_size=size, midrange_over_span=abs(shift) / np.ptp(shifted),
                         zero_point=int(zps[0]), affine_mse_15_codes=affine_mse[14],
                         affine_mse_16_codes=affine_mse[15], symmetric_mse=sym.breakdown.mse_total,
                         asymmetric_mse=asym.breakdown.mse_total, delta_mse=asym.breakdown.mse_total - sym.breakdown.mse_total,
                         asymmetric_clip=asym.breakdown.mse_clip, asymmetric_round=asym.breakdown.mse_round))
    return rows


def format_study(values: np.ndarray) -> list[dict]:
    """Check exact FP32 reconstructions against per-weight rounding bounds."""
    fixture = values.astype("<f4")
    with np.errstate(over="ignore"):
        stress = np.array([2**-25, 2**-24, 2**-14, 1 + 2**-11, 1 + 2**-8, 65504, 65536], dtype="<f4")
    rows = []
    for case, data in (("fixture", fixture), ("stress", stress)):
        floats = data.view("<u4")
        bfloat16 = ((floats + 0x7FFF + ((floats >> 16) & 1)) & 0xFFFF0000).view("<f4")
        with np.errstate(over="ignore"):
            float16 = data.astype(np.float16).astype(np.float32)
        for label, restored, significand, min_exp, max_finite in (
            ("float16_storage", float16, 11, -14, 65504.0),
            ("bfloat16_storage", bfloat16, 8, -126, (2.0 - 2.0 ** -7) * 2.0**127),
        ):
            finite = np.isfinite(restored)
            error = np.abs(data.astype(np.float64) - restored.astype(np.float64))
            unit = 2.0 ** -significand
            abs_bound = np.maximum(unit * np.abs(data.astype(np.float64)), 2.0 ** (min_exp - significand))
            rows.append(dict(case=case, method=label, n=data.size, unit_roundoff=unit, machine_epsilon=2 * unit,
                             max_finite=max_finite, max_abs_input=float(np.abs(data).max()),
                             total_overflow=int((~finite).sum()), changed=int(np.count_nonzero(restored != data)),
                             mse_finite=np.mean(error[finite] ** 2), max_abs_error_finite=error[finite].max(),
                             max_bound_fraction=(error[finite] / abs_bound[finite]).max(),
                             bound_violations=int(np.count_nonzero(error[finite] > abs_bound[finite]))))
    return rows


def plot_reversal(folder, summaries):
    """Plot Δ MSE with its paired-bootstrap CI per amplitude; each panel keeps its own y-axis."""
    from matplotlib import pyplot as plt

    severities = sorted({row["severity"] for row in summaries})
    figure, axes = plt.subplots(1, len(severities), figsize=(5 * len(severities), 4), squeeze=False)
    for axis, severity in zip(axes[0], severities):
        for size in sorted({row["group_size"] for row in summaries}):
            rows = [r for r in summaries if (r["severity"], r["group_size"], r["method"]) == (severity, size, "group128_quant")]
            delta = np.array([r["delta_vs_aciq"] for r in rows])
            errors = [delta - [r["ci_low"] for r in rows], [r["ci_high"] for r in rows] - delta]
            axis.errorbar([r["p_times_group"] for r in rows], delta, yerr=errors, fmt="o-", capsize=3, label=f"G={size}")
        axis.axhline(0, color="black", linewidth=0.7)
        axis.set_xscale("symlog", linthresh=0.1)
        # pG >= 0: drop the empty negative symlog half and leave room for the largest pG.
        axis.set_xlim(0, 1.6 * max(r["p_times_group"] for r in summaries))
        axis.set(title=f"Outlier amplitude {severity}σ (95% CI)", xlabel="pG (symlog)", ylabel="MSE(Group) − MSE(ACIQ)")
        axis.legend()
    figure.tight_layout()
    figure.savefig(folder / "outlier_reversal.png", dpi=160)
    plt.close(figure)


def plot_group_size_tradeoff(folder, group_rows):
    """Plot measured storage versus error for the INT4 symmetric group sweep."""
    from matplotlib import pyplot as plt

    rows = [row for row in group_rows if row["bits"] == 4]
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.semilogy([row["bits_per_weight"] for row in rows], [row["mse_total"] for row in rows], "o-")
    for row in rows:
        axis.annotate(f'G={row["group_size"]}', (row["bits_per_weight"], row["mse_total"]),
                      textcoords="offset points", xytext=(4, 4))
    axis.set(xlabel="Measured NPZ bits per weight", ylabel="Weight MSE")
    axis.margins(x=0.12)
    figure.tight_layout()
    figure.savefig(folder / "group_size_tradeoff.png", dpi=160)
    plt.close(figure)


def write_controlled_studies(config: Config, values: np.ndarray, group_rows: list[dict]) -> None:
    folder = config.path("results") / "a3"
    samples, summaries = outlier_density(config)
    save_table(folder / "outlier_reversal_runs.csv", samples)
    save_table(folder / "outlier_reversal_summary.csv", summaries)
    save_table(folder / "midpoint_shift.csv", midpoint_study(config))
    save_table(folder / "float_storage.csv", format_study(values))
    plot_reversal(folder, summaries)

    plot_group_size_tradeoff(folder, group_rows)
