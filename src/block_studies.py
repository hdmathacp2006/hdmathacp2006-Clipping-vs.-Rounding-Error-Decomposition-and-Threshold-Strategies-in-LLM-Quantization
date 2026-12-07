"""A3 sweeps on aligned, contiguous blocks from the pinned Qwen checkpoint."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from src.config import Config
from src.io import read_json, save_table, sha256_file
from src.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.strategies import ThresholdRequest, build_all_strategies


def load_blocks(config: Config) -> tuple[list[dict], np.ndarray]:
    folder = config.path("block_fixture")
    path = folder / "samples_bf16.npy"
    metadata = read_json(folder / "parent.json")
    model = config["model"]
    design = config["block_study"]
    records = metadata["tensors"]
    names = [name for name in config.target_tensor_names() if int(name.split(".")[2]) in design["layers"]]
    if (metadata["model"], metadata["revision"], metadata["seed"], metadata["width"]) != (
        model["repo"], model["revision"], design["seed"], design["width"],
    ) or metadata["samples_sha256"] != sha256_file(path) or [r["tensor"] for r in records] != names:
        raise ValueError("Aligned fixture provenance does not match the configuration")
    codes = np.load(path, allow_pickle=False)
    rows = design["row_strata"] * design["rows_per_stratum"]
    if codes.dtype != np.dtype("<u2") or codes.shape != (len(records), rows, design["width"]):
        raise ValueError("Unexpected aligned fixture dtype or shape")
    for record, sample in zip(records, codes, strict=True):
        validate_locations(record, design["width"], rows)
        if hashlib.sha256(sample.tobytes()).hexdigest() != record["sample_sha256"]:
            raise ValueError(f"Block digest mismatch: {record['tensor']}")
    return records, (codes.astype("<u4") << 16).view("<f4")


def validate_locations(record: dict, width: int, sample_rows: int) -> None:
    rows, columns = record["shape"]
    locations = record["locations"]
    if len(locations) != sample_rows or len({item["row"] for item in locations}) != sample_rows:
        raise ValueError(f"Wrong number of distinct source rows for {record['tensor']}")
    for item in locations:
        row, column = item["row"], item["column"]
        if not (0 <= row < rows and 0 <= column <= columns - width and column % width == 0):
            raise ValueError(f"Sample crosses a group or row boundary: {record['tensor']}")
        if item["start_byte"] != record["tensor_first_byte"] + 2 * (row * columns + column):
            raise ValueError(f"Incorrect sample byte offset: {record['tensor']}")


def threshold_sweep(samples: np.ndarray, design: tuple):
    name, layer, case, bits_list, grid, group = design
    power = float(np.mean(samples * samples, dtype=np.float64))
    for bits in bits_list:
        for percentile in grid:
            threshold = float(np.quantile(np.abs(samples), percentile))
            tensor = quantize_tensor(samples, bits, threshold)
            symmetric, _ = quantize_groupwise_numpy(samples, bits, group, percentile=percentile)
            asymmetric, _, _ = quantize_groupwise_asym(samples, bits, group, percentile=percentile)
            for mode, result in (("tensor", tensor), ("group", symmetric), ("group_asym", asymmetric)):
                errors = result.breakdown.to_row()
                yield dict(tensor=name, layer=layer, case=case, bits=bits, granularity=mode,
                           percentile=percentile, mean_threshold=result.threshold, **errors,
                           mean_weight_square=power, normalized_mse=errors["mse_total"] / power if power else 0.0)


def calibration_and_intervals(rows: list[dict], config: Config) -> tuple[list[dict], list[dict], list[dict]]:
    measurements: dict[tuple, dict[float, dict]] = {}
    for row in rows:
        key = row["tensor"], row["layer"], row["case"], row["bits"], row["granularity"]
        measurements.setdefault(key, {})[row["percentile"]] = row

    curves: dict[tuple, dict[int, list[np.ndarray]]] = {}
    minima = []
    for (tensor, layer, case, bits, granularity), points in measurements.items():
        grid = sorted(points)
        losses = np.array([points[p]["normalized_mse"] for p in grid])
        best = int(np.argmin(losses))
        minima.append(dict(tensor=tensor, layer=layer, case=case, bits=bits, granularity=granularity,
                           percentile=grid[best], normalized_mse=losses[best], hits_p100=grid[best] == 1.0))
        curves.setdefault((case, bits, granularity), {}).setdefault(layer, []).append(losses)

    calibration = set(config["block_study"]["calibration_layers"])
    analysis = config["analysis"]
    rng = np.random.default_rng(analysis["bootstrap_seed"])
    summaries, intervals = [], []
    for (case, bits, granularity), groups in sorted(curves.items()):
        grid = np.asarray(sorted({r["percentile"] for r in rows if r["case"] == case and r["bits"] == bits}))
        cal = [np.mean(group, axis=0) for layer, group in groups.items() if layer in calibration]
        held = [np.mean(group, axis=0) for layer, group in groups.items() if layer not in calibration]
        if not cal or not held:
            raise ValueError("Aligned study needs both calibration and held-out layers")
        index = int(np.argmin(np.mean(cal, axis=0)))
        held = np.asarray(held)
        held_mean = held.mean(axis=0)
        summaries.append(dict(case=case, bits=bits, granularity=granularity, calibration_layers=len(cal),
                              heldout_layers=len(held), percentile=grid[index],
                              heldout_normalized_mse=held_mean[index], p100_normalized_mse=held_mean[-1],
                              improvement_vs_p100=1 - held_mean[index] / held_mean[-1] if held_mean[-1] else 0.0))
        draw = rng.integers(0, len(held), size=(analysis["bootstrap_samples"], len(held)))
        best = grid[held[draw].mean(axis=1).argmin(axis=1)]
        alpha = (1 - analysis["confidence"]) / 2
        low, high = np.quantile(best, [alpha, 1 - alpha], method="nearest")
        intervals.append(dict(case=case, bits=bits, granularity=granularity, layers=len(held),
                              candidates=len(grid), confidence=analysis["confidence"],
                              draws=len(best), heldout_best=grid[held_mean.argmin()],
                              ci_low=low, ci_high=high, p100_frequency=float(np.mean(best == 1.0))))
    return minima, summaries, intervals


def model_block_statistics(name: str, weights: np.ndarray, config: Config):
    quant = config["quantization"]
    values = weights.astype(np.float64).ravel()
    groups = values.reshape(-1, quant["group_size"])
    std = values.std()
    scaled = np.abs(values) / std if std else np.zeros_like(values)
    centered = (values - values.mean()) / std if std else np.zeros_like(values)
    group_span = groups.max(axis=1) - groups.min(axis=1)
    midpoint = 0.5 * (groups.max(axis=1) + groups.min(axis=1))
    skew = np.divide(np.abs(midpoint), group_span, out=np.zeros_like(midpoint), where=group_span > 0)
    for bits in quant["bits"]:
        for method in build_all_strategies(quant).values():
            measured = method.quantize(ThresholdRequest(values, bits))
            yield dict(tensor=name, bits=bits, method=method.name, max_over_std=scaled.max(),
                       excess_kurtosis=np.mean(centered**4) - 3 if std else 0.0,
                       p_above_4s=np.mean(scaled > 4), p_above_8s=np.mean(scaled > 8),
                       group_hit_above_4s=np.mean((scaled > 4).reshape(groups.shape).any(axis=1)),
                       group_hit_above_8s=np.mean((scaled > 8).reshape(groups.shape).any(axis=1)),
                       group_midpoint_over_span=np.mean(skew), zero_restored_fraction=np.mean(measured.restored == 0),
                       mse_total=measured.breakdown.mse_total)


def group_tradeoff(name: str, weights: np.ndarray, groups: list[int]):
    power = float(np.mean(weights.astype(np.float64) ** 2))
    for group in groups:
        if weights.shape[-1] % group:
            raise ValueError("Group size would cross a sampled row boundary")
        for asym in (False, True):
            if asym:
                measured, scales, points = quantize_groupwise_asym(weights, 4, group)
                point_bytes = points.nbytes
            else:
                measured, scales = quantize_groupwise_numpy(weights, 4, group)
                point_bytes = 0
            payload = (weights.size + 1) // 2 + 4 * scales.size + point_bytes
            yield dict(tensor=name, method="group128_asym" if asym else "group128_quant",
                       bits=4, group_size=group, weights=weights.size, payload_bytes=payload,
                       bits_per_weight=8 * payload / weights.size,
                       normalized_mse=measured.breakdown.mse_total / power if power else 0,
                       **measured.breakdown.to_row())


def weight_profile(rows: list[dict], group_size: int) -> list[dict]:
    samples = [r for r in rows if r["method"] == "minmax" and r["bits"] == 4]
    ranges = ((0, 4), (4, 8), (8, 32), (32, float("inf")))
    result = []
    for lower, upper in ranges:
        for crowded in (False, True):
            matches = [r for r in samples if lower <= r["max_over_std"] < upper and
                       (r["p_above_4s"] * group_size >= 1) == crowded]
            result.append(dict(max_sigma_low=lower, max_sigma_high=upper, p4_times_group_ge_one=crowded,
                               tensors=len(matches), total_tensors=len(samples),
                               tensor_fraction=len(matches) / len(samples)))
    return result


def plot_block_curves(folder: Path, rows: list[dict], config: Config) -> None:
    from matplotlib import pyplot as plt

    calibration = set(config["block_study"]["calibration_layers"])
    figure, axes = plt.subplots(3, 2, figsize=(10, 10), squeeze=False)
    for line, mode in enumerate(("tensor", "group", "group_asym")):
        for column, bits in enumerate((4, 8)):
            axis = axes[line, column]
            selected = [r for r in rows if r["layer"] not in calibration and
                        (r["case"], r["bits"], r["granularity"]) == ("clean", bits, mode)]
            grid = sorted({r["percentile"] for r in selected})
            best_point = None
            for field, label in (("mse_clip", "Clip"), ("mse_round", "Round"), ("mse_total", "Total")):
                points = np.array([np.mean([r[field] / r["mean_weight_square"] for r in selected
                                           if r["percentile"] == p]) for p in grid])
                zeros = points == 0
                tail = 1.0 - np.asarray(grid)
                series, = axis.plot(tail, np.where(zeros, np.nan, points), ".-", label=label)
                if field == "mse_total":
                    best_point = (tail[points.argmin()], points.min())
                for x in tail[zeros]:
                    axis.plot(x, 0.03, "v", color=series.get_color(), transform=axis.get_xaxis_transform(), clip_on=False)
            if best_point and best_point[1] > 0:
                axis.scatter(*best_point, color="black", marker="*", zorder=4)
            axis.set(xscale="symlog", yscale="log", title=f"{mode} · INT{bits}",
                     xlabel="Tail probability (0 = P100)", ylabel="Normalized MSE")
            axis.legend(fontsize=8)
    figure.suptitle("Held-out Qwen weight blocks · triangles at the axis denote exact zero")
    figure.tight_layout()
    figure.savefig(folder / "block_threshold_curves.png", dpi=160)
    plt.close(figure)


def run_block_study(config: Config) -> list[dict]:
    records, blocks = load_blocks(config)
    quant = config["quantization"]
    settings = config["a3"]
    grid = sorted(set(quant["percentiles"] + settings["refinement_percentiles"]))
    curves, stats, group_values = [], [], []
    for record, weights in zip(records, blocks, strict=True):
        name = record["tensor"]
        layer = int(name.split(".")[2])
        stress = weights.copy()
        stress[np.mean(stress**2, axis=1).argmax()] *= config["fixture_study"]["outlier_multiplier"]
        for case, values in (("clean", weights), ("one_block_x10", stress)):
            curves.extend(threshold_sweep(values.astype(np.float64),
                (name, layer, case, quant["bits"], grid, quant["group_size"])))
        stats.extend(model_block_statistics(name, weights, config))
        group_values.extend(group_tradeoff(name, weights, settings["group_sizes"]))

    minima, calibration, intervals = calibration_and_intervals(curves, config)
    folder = config.path("results") / "a3"
    for filename, rows in (
        ("block_percentile_sweep", curves), ("block_threshold_minima", minima),
        ("block_calibration", calibration), ("block_threshold_ci", intervals),
        ("block_tensor_statistics", stats), ("block_group_tradeoff", group_values),
        ("block_weight_profile", weight_profile(stats, quant["group_size"])),
    ):
        save_table(folder / f"{filename}.csv", rows)
    plot_block_curves(folder, curves, config)
    return calibration
