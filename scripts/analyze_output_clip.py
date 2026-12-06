"""Validate output-clipping snapshots and export reproducible A3 tables."""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.config import Config, compute_fingerprint
from src.io import read_json, verify_inventory
from src.output_clip import METHODS
from src.tv3_studies import interval, save_table


def load_snapshot(folder):
    inventory = read_json(folder / "manifest.json")["files"]
    if set(inventory) != {"output_clip.json"}:
        raise ValueError("Invalid output-clipping snapshot inventory")
    verify_inventory(folder, inventory)
    run = read_json(folder / "output_clip.json")
    if compute_fingerprint(run["config"]) != run["config_fingerprint"]:
        raise ValueError("Snapshot configuration fingerprint mismatch")
    if folder.name != ("pilot" if run["pilot"] else "full") or folder.parent.name != run["run_id"]:
        raise ValueError("Snapshot stage or run ID does not match its location")
    if run["calibration"]["sha256"] == run["assets"]["dataset_sha256"]:
        raise ValueError("Calibration and test parquet must differ")
    return run


def validated_selections(run):
    bits = run["config"]["output_clip"]["bits"]
    keys = {method: f"{method}_int{bits}" for method in METHODS}
    if set(run["sweep"]) != set(keys.values()):
        raise ValueError("Missing or unexpected sweep variants")
    if set(run["evaluation"]) != (set(keys.values()) | {"fp32_reference"}):
        raise ValueError("Missing or unexpected evaluation variants")
    by_tensor = defaultdict(list)
    for row in run["curve"]:
        if not math.isclose(row["sse_overall"], row["sse_clip"] + row["sse_round"] + row["sse_cross"],
                            rel_tol=1e-12, abs_tol=1e-20):
            raise ValueError(f"Invalid weight SSE decomposition for {row['tensor']}")
        output_components = [row[k] for k in ("sse_clip_y", "sse_round_y", "sse_cross_y")]
        output_tolerance = 1e-12 * sum(abs(val) for val in output_components)
        if abs(row["sse_overall_y"] - sum(output_components)) > output_tolerance:
            raise ValueError(f"Invalid output SSE decomposition for {row['tensor']}")
        by_tensor[row["tensor"]].append(row)
    if not by_tensor:
        raise ValueError("Snapshot has no measured tensors")
    selections = {}
    for method, key in keys.items():
        thresholds = run["sweep"][key]["thresholds"]
        if set(thresholds) != set(by_tensor):
            raise ValueError(f"Incomplete thresholds for {key}")
        rows = []
        for tensor, candidates in by_tensor.items():
            matches = [row for row in candidates if row["threshold"] == thresholds[tensor]]
            if len(matches) != 1:
                raise ValueError(f"Missing or duplicate selected candidate for {key}/{tensor}")
            rows.append(matches[0])
            metric = {"weight_sse": "sse_overall", "output_sse": "sse_overall_y"}.get(method)
            if metric and rows[-1][metric] != min(row[metric] for row in candidates):
                raise ValueError(f"Threshold for {key}/{tensor} does not minimize {metric}")
        selections[key] = rows
    return selections


def evaluation_summary(run, selections):
    stage = "pilot" if run["pilot"] else "full"
    reference = run["evaluation"]["fp32_reference"]
    doc_tokens = [(doc["doc_index"], doc["tokens"]) for doc in reference["doc_stats"]]
    for key, evaluation in run["evaluation"].items():
        documents = evaluation["doc_stats"]
        if [(doc["doc_index"], doc["tokens"]) for doc in documents] != doc_tokens:
            raise ValueError(f"Unmatched evaluation documents for {key}")
        tokens = sum(doc["tokens"] for doc in documents)
        nll = math.fsum(doc["nll"] for doc in documents)
        if not tokens or tokens != evaluation["total_tokens"] or not math.isclose(
                nll, evaluation["total_nll"], rel_tol=1e-12):
            raise ValueError(f"Inconsistent evaluation totals for {key}")
        nll_per_token = nll/tokens
        if not math.isclose(math.exp(nll_per_token), evaluation["ppl"], rel_tol=1e-12):
            raise ValueError(f"Inconsistent perplexity for {key}")
        selected = selections.get(key, [])
        row = dict(method=key, run_id=run["run_id"], stage=stage,
                   documents=len(documents), tokens=tokens, nll_per_token=nll_per_token,
                   ppl=evaluation["ppl"], logits_l2=evaluation["logits_l2"],
                   inference_seconds=np.median(evaluation["inference_timing"]["seconds"]),
                   model_weight_bytes=evaluation["model_weight_bytes"],
                   weights=sum(candidate["n"] for candidate in selected))
        for name in ("sse_clip", "sse_round", "sse_cross", "sse_overall",
                     "sse_clip_y", "sse_round_y", "sse_cross_y", "sse_overall_y"):
            row[name] = math.fsum(candidate[name] for candidate in selected) if selected else 0.0
        yield row


def paired_rows(run, settings):
    bits = run["config"]["output_clip"]["bits"]
    test = run["evaluation"][f"output_sse_int{bits}"]["doc_stats"]
    for baseline in ("histogram", "weight_sse"):
        compare = run["evaluation"][f"{baseline}_int{bits}"]["doc_stats"]
        differences = [a["nll"]-b["nll"] for a, b in zip(test, compare, strict=True)]
        point, low, high = interval(differences, [a["tokens"] for a in test], settings,
                                    np.random.default_rng(settings["bootstrap_seed"]))
        yield dict(comparison=f"output_sse_minus_{baseline}", documents=len(test),
                   delta_nll_per_token=point, ci_low=low, ci_high=high,
                   confidence=settings["confidence"], draws=settings["bootstrap_samples"])


def plot_curve(output, run):
    from matplotlib import pyplot as plt

    tensor = "model.layers.0.self_attn.k_proj.weight"
    rows = [row for row in run["curve"] if row["tensor"] == tensor]
    if not rows:
        return
    c = [row["threshold"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, suffix, title in zip(axes, ("", "_y"), ("Weight SSE", "Layer output SSE")):
        for part in ("clip", "round", "overall"):
            axis.plot(c, [row[f"sse_{part}{suffix}"] for row in rows], ".-", label=part)
        if suffix:
            axis.plot(c, [row["sse_cross_y"] for row in rows], ".:", label="cross term")
        styles = zip(METHODS, ("o", "^", "s"), ("#111111", "#762a83", "#b35806"))
        for method, marker, color in styles:
            row = next(row for row in rows if method in row["selected"].split(","))
            axis.scatter(row["threshold"], row[f"sse_overall{suffix}"], marker=marker,
                         facecolors="none", edgecolors=color, s=65, linewidths=1.6,
                         label=method, zorder=4)
        axis.set(xlabel="Threshold c", ylabel="SSE", title=title)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "k_proj_threshold_curve.png", dpi=160)
    plt.close(fig)


def export_snapshot(folder, config):
    run = load_snapshot(folder)
    selections = validated_selections(run)
    rows = list(evaluation_summary(run, selections))
    stage = folder.name
    output = config.path("results") / "output_clip" / run["run_id"] / stage
    save_table(output / "comparison.csv", rows)
    save_table(output / "threshold_sweep.csv", run["curve"])
    save_table(output / "selected_thresholds.csv",
               ({"method": key, **row} for key, candidates in selections.items() for row in candidates))
    save_table(output / "calibration.csv", [{
        **run["calibration"], "matrices": len(selections[next(iter(selections))]),
        "gpu": run["gpu"], "gpu_function_seconds": run["gpu_function_seconds"],
    }])
    if not run["pilot"]:
        save_table(output / "paired_ci.csv", paired_rows(run, config["analysis"]))
    plot_curve(output, run)
    return rows


def snapshot_rows(config):
    for manifest in sorted(config.path("snapshots").glob("output_clip/*/*/manifest.json")):
        for row in export_snapshot(manifest.parent, config):
            yield dict(phuong_an=row["method"],
                       bai_toan=f'WikiText-2/output_clip/{row["run_id"]}/{row["stage"]}',
                       kich_co=row["tokens"], sai_so=row["logits_l2"], thoi_gian_s=row["inference_seconds"],
                       bo_nho_byte=row["model_weight_bytes"],
                       ghi_chu=f'ThanhVien3; PPL={row["ppl"]:.12g}; sampled logits L2')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot_dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    for row in export_snapshot(args.snapshot_dir, Config.load(args.config)):
        print(f"{row['method']}: PPL={row['ppl']:.6f}, tokens={row['tokens']}")
