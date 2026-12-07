"""Replay optional A3 Modal interventions and native timings from verified snapshots."""

from __future__ import annotations

from statistics import median

from src.interventions import analyze_arms
from src.io import read_json, save_table, verify_inventory


def replay_gpu_studies(config) -> None:
    snapshots, output = config.path("snapshots"), config.path("results")
    budget = []
    for kind in ("matrix", "ablation", "native"):
        for manifest in sorted((snapshots / kind).glob("*/*/manifest.json")):
            names = read_json(manifest)["files"]
            verify_inventory(manifest.parent, names)
            if set(names) != {f"{kind}.json"}:
                raise ValueError(f"Unexpected files in {manifest}")
            run = read_json(manifest.parent / f"{kind}.json")
            stage = "pilot" if run["pilot"] else "full"
            if (run["run_id"], stage) != (manifest.parent.parent.name, manifest.parent.name):
                raise ValueError(f"Snapshot identity does not match {manifest}")
            elapsed = run.get("gpu_function_seconds", run.get("elapsed_seconds"))
            if elapsed is not None:
                budget.append(dict(study=kind, run_id=run["run_id"], stage=stage, gpu=run["gpu"],
                                   gpu_function_seconds=elapsed,
                                   tenth_seconds=config["analysis"]["budget_subsample_ratio"] * elapsed))
            folder = output / kind / run["run_id"] / stage
            if kind == "ablation":
                save_table(folder / "paired_ci.csv", analyze_arms(run, config["analysis"]))
                rows = []
                for arm, evaluation in run["evaluation"].items():
                    errors = run["weight_errors"].get(arm, {})
                    rows.append(dict(arm=arm, documents=len(evaluation["doc_stats"]), tokens=evaluation["total_tokens"],
                                     nll_per_token=evaluation["total_nll"] / evaluation["total_tokens"],
                                     ppl=evaluation["ppl"], logits_l2=evaluation["logits_l2"],
                                     **{field: errors.get(field, "") for field in
                                        ("weights", "mse_clip", "mse_round", "mse_cross", "mse_total", "fp32_install_residual")}))
                save_table(folder / "model_error.csv", rows)
            elif kind == "native":
                rows = []
                for mode in run["modes"]:
                    timing = mode["timing"]
                    seconds = median(timing["seconds"])
                    control = mode.get("control_timing")
                    rows.append(dict(mode=mode["mode"], activation_dtype=mode["activation_dtype"], compute=mode["compute"],
                                     windows=timing["windows"], batch_size=timing["batch_size"], repeats=len(timing["seconds"]),
                                     median_seconds=seconds, mad_seconds=median(abs(x - seconds) for x in timing["seconds"]),
                                     seconds_per_window=seconds / timing["windows"],
                                     dense_control_seconds=median(control["seconds"]) if control else "",
                                     max_linear_relative_rms=mode.get("max_linear_relative_rms", ""),
                                     logits_relative_rms=mode.get("logits_relative_rms", ""),
                                     packed_projection_bytes=mode.get("packed_projection_bytes", "")))
                save_table(folder / "inference.csv", rows)
    if budget:
        save_table(output / "a3" / "gpu_budget.csv", budget)
