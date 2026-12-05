"""TV4 studies: group size G, per-group clipping, scale storage dtype, outlier density."""
import math
from time import perf_counter

import numpy as np

from src.io import host_peak_rss_bytes, write_csv_rows
from src.quantize import SCALE_DTYPE_BITS, qmax_for_bits, quantize_groupwise, quantize_tensor
from src.strategies import ClipWeightedHistogramMse, Group128Clip, Group128Quant, ThresholdRequest

OWNER = "ThanhVien4"


def regimes(config):
    """Return ``(name, float64 array)`` pairs: 3 synthetic regimes and the real k_proj sample."""
    size = int(config["analysis"]["synthetic_size"])
    rng = np.random.default_rng(config["seed"])
    outliers = rng.normal(0.0, 0.05, size)
    count = max(4, size // 1000)
    outliers[:count] = rng.choice([-1.0, 1.0], size=count) * 2.5
    real = np.load(config.path("fixture") / "weights.npy", allow_pickle=False).astype(np.float64)
    return [
        ("gaussian_light_tail", rng.normal(0.0, 0.05, size)),
        ("laplace_heavy_tail", rng.laplace(0.0, 0.035, size)),
        ("gaussian_with_outliers", outliers),
        ("qwen3_1p7b_k_proj_sample", real.ravel()),
    ]


def group_max_abs(values, group_size):
    """Return per-group ``max|x|`` and true group sizes ``n_k`` (last group may be short)."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    n = flat.size
    groups = np.pad(np.abs(flat), (0, -n % group_size)).reshape(-1, group_size)
    sizes = np.full(groups.shape[0], group_size, dtype=np.float64)
    sizes[-1] = n - group_size * (groups.shape[0] - 1)
    return groups.max(axis=1), sizes


def group_size_sweep(config):
    """Measure clip/round/cross MSE for every G in ``tv4_study.group_sizes`` plus G = n.

    Scales stay float64 so only G changes; the storage dtype enters only
    ``b_eff = b + scale_bits * K / n``. G = n reproduces per-tensor MinMax.
    """
    study = config["tv4_study"]
    scale_bits = SCALE_DTYPE_BITS[config["quantization"].get("scale_dtype") or "float64"]
    rows = []
    for regime, values in regimes(config):
        n = values.size
        sizes = sorted({int(g) for g in study["group_sizes"] if 1 <= int(g) < n} | {n})
        for bits in study["bits"]:
            qmax = qmax_for_bits(bits)
            for g in sizes:
                start = perf_counter()
                result, _ = quantize_groupwise(values, bits, g)
                seconds = perf_counter() - start
                c_k, n_k = group_max_abs(values, g)
                theory = float(np.sum((n_k - 1.0) * c_k**2) / (12.0 * qmax**2 * n))
                errors = result.breakdown
                rows.append(dict(
                    regime=regime, bits=bits, group_size=g, n_groups=c_k.size,
                    b_eff=bits + scale_bits * c_k.size / n, mean_threshold=result.threshold,
                    **errors.to_row(), mse_theory_uniform=theory,
                    theory_ratio=errors.mse_round / theory if theory > 0 else float("nan"),
                    seconds=seconds, peak_rss_bytes=host_peak_rss_bytes(),
                ))
    return rows


def group_size_knee(rows, regime):
    """Smallest G whose halving still beats one extra integer bit in log2-MSE gain per bit."""
    knees = []
    for bits in sorted({r["bits"] for r in rows}):
        sub = sorted((r for r in rows if r["regime"] == regime and r["bits"] == bits and r["mse_total"] > 0),
                     key=lambda r: r["group_size"])
        reference = 2.0 * math.log2(qmax_for_bits(bits + 1) / qmax_for_bits(bits))
        best = sub[-1]
        for small, large in zip(sub[-2::-1], sub[:0:-1]):
            cost = small["b_eff"] - large["b_eff"]
            gain = math.log2(large["mse_total"] / small["mse_total"]) / cost if cost > 0 else 0.0
            if gain < reference:
                break
            best = small
        knees.append(dict(regime=regime, bits=bits, reference_gain_per_bit=reference,
                          recommended_group_size=best["group_size"], b_eff=best["b_eff"],
                          mse_total=best["mse_total"], per_tensor_mse=sub[-1]["mse_total"]))
    return knees


def scale_precision(config):
    """Round group scales to float64/32/16/bfloat16 and measure the MSE change on the real sample."""
    real = regimes(config)[-1][1]
    g = int(config["quantization"]["group_size"])
    eps = {"float64": 2.0**-52, "float32": 2.0**-23, "float16": 2.0**-10, "bfloat16": 2.0**-7}
    rows = []
    for bits in config["tv4_study"]["bits"]:
        base = quantize_groupwise(real, bits, g)[0].breakdown.mse_total
        for dtype in config["tv4_study"]["scale_dtypes"]:
            errors = quantize_groupwise(real, bits, g, scale_dtype=dtype)[0].breakdown
            rows.append(dict(scale_dtype=dtype, bits=bits, group_size=g, scale_bits=SCALE_DTYPE_BITS[dtype],
                             scale_eps_mach=eps[dtype], overhead_bits_per_weight=SCALE_DTYPE_BITS[dtype] / g,
                             **errors.to_row(), rel_change_vs_float64=errors.mse_total / base - 1.0))
    return rows


def compare_methods(values, bits, config):
    """INT-``bits`` breakdowns of per-tensor MinMax, histogram, Group128Quant and Group128Clip."""
    q = config["quantization"]
    request = ThresholdRequest(values, bits)
    histogram = ClipWeightedHistogramMse(int(q["histogram_bins"]), float(q["clip_weight"]))
    return {
        "minmax_per_tensor": quantize_tensor(values, bits, float(np.max(np.abs(values)))),
        "clip_weighted_hist": histogram.quantize(request),
        "group128_quant": Group128Quant(int(q["group_size"]), q.get("scale_dtype")).quantize(request),
        "group128_clip": Group128Clip(int(q["group_size"]), q.get("scale_dtype"),
                                      float(q["group_clip_alpha_min"]),
                                      int(q["group_clip_alpha_steps"])).quantize(request),
    }


def group_vs_clip(config):
    """Compare the four methods on every regime and bit-width (clip/round split per method)."""
    rows = []
    for regime, values in regimes(config):
        for bits in config["tv4_study"]["bits"]:
            for method, result in compare_methods(values, bits, config).items():
                rows.append(dict(regime=regime, bits=bits, method=method, threshold=result.threshold,
                                 **result.breakdown.to_row()))
    return rows


def outlier_density(config):
    """One ``outlier_sigma``-sigma spike every P weights: where does Group128Quant lose its edge?"""
    study = config["tv4_study"]
    size = int(config["analysis"]["synthetic_size"])
    g = int(config["quantization"]["group_size"])
    rows = []
    for period in study["outlier_periods"]:
        values = np.random.default_rng(config["seed"]).normal(0.0, 0.05, size)
        values[0::int(period)] = 0.05 * float(study["outlier_sigma"])
        for method, result in compare_methods(values, 4, config).items():
            rows.append(dict(outlier_period=period, outliers_per_group=g / period, bits=4, method=method,
                             threshold=result.threshold, **result.breakdown.to_row()))
    return rows


def density_switch(rows):
    """Smallest outliers-per-group density at which Group128Quant stops beating the histogram."""
    def mse(density, method):
        return next(r["mse_total"] for r in rows if r["outliers_per_group"] == density and r["method"] == method)

    lost = [d for d in sorted({r["outliers_per_group"] for r in rows})
            if mse(d, "group128_quant") >= mse(d, "clip_weighted_hist")]
    return min(lost) if lost else None


def plot_group_size(rows, path):
    """Plot measured MSE and the uniform-noise model against G for every regime."""
    from matplotlib import pyplot as plt

    names = list(dict.fromkeys(r["regime"] for r in rows))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    for ax, name in zip(axes.flat, names):
        for bits, color in ((4, "#2b6cb0"), (8, "#dd6b20")):
            sub = [r for r in rows if r["regime"] == name and r["bits"] == bits and r["group_size"] > 1]
            g = [r["group_size"] for r in sub]
            ax.loglog(g, [r["mse_total"] for r in sub], "-o", color=color, ms=3.5, label=f"INT{bits} measured")
            ax.loglog(g, [r["mse_theory_uniform"] for r in sub], "--", color=color, lw=1,
                      label=f"INT{bits} uniform-noise model")
        ax.axvline(128, color="k", ls=":", lw=1)
        ax.set_xscale("log", base=2)
        ax.set(title=name, xlabel="Group size G (last point G = n is per-tensor)", ylabel="MSE total")
        ax.grid(True, alpha=0.3)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Group-G sweep: MSE_clip = MSE_cross = 0 for every G (dotted: G = 128)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_table(path, rows):
    """Write rows to CSV with the column order of the first row."""
    write_csv_rows(path, tuple(rows[0]), rows)


def run_tv4_studies(config):
    """Run all TV4 CPU studies, write ``results/tv4/`` and return rows for ``ket_qua.csv``."""
    folder = config.path("results") / "tv4"
    sweep = group_size_sweep(config)
    save_table(folder / "group_size_sweep.csv", sweep)
    save_table(folder / "group_size_knee.csv", group_size_knee(sweep, "qwen3_1p7b_k_proj_sample"))
    plot_group_size(sweep, folder / "group_size.png")
    save_table(folder / "scale_precision.csv", scale_precision(config))
    methods = group_vs_clip(config)
    save_table(folder / "group_vs_clip.csv", methods)
    density = outlier_density(config)
    save_table(folder / "outlier_density.csv", density)
    switch = density_switch(density)
    save_table(folder / "outlier_density_switch.csv", [dict(
        group_size=config["quantization"]["group_size"], outlier_sigma=config["tv4_study"]["outlier_sigma"],
        group128_loses_from_outliers_per_group="" if switch is None else switch)])

    rows = [dict(phuong_an=f'group{r["group_size"]}/INT{r["bits"]}', bai_toan=f'G-sweep/{r["regime"]}',
                 kich_co=r["group_size"], sai_so=r["mse_total"], thoi_gian_s=r["seconds"],
                 bo_nho_byte=r["peak_rss_bytes"],
                 ghi_chu=f'{OWNER}; b_eff={r["b_eff"]:.4f}; mse_clip={r["mse_clip"]:.3e}; '
                         f'mse_round={r["mse_round"]:.3e}; mse_cross={r["mse_cross"]:.1e}; weight MSE')
            for r in sweep]
    rows += [dict(phuong_an=f'{r["method"]}/INT{r["bits"]}', bai_toan=f'methods/{r["regime"]}',
                  kich_co=r["n"], sai_so=r["mse_total"], thoi_gian_s="", bo_nho_byte="",
                  ghi_chu=f'{OWNER}; mse_clip={r["mse_clip"]:.3e}; mse_round={r["mse_round"]:.3e}; weight MSE')
             for r in methods if r["method"].startswith("group")]
    return rows
