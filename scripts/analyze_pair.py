"""Paired lambda-1 vs lambda-5 GPU evaluation analyzer."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import Config
from src.core.io import read_json, save_table, verify_inventory
from src.experiments.stats import interval


def document_rows(run):
    result = run["evaluation"]["clip_weighted_hist_int4"]
    rows = result["doc_stats"]
    documents = {r["doc_index"]: r for r in rows}
    if len(documents) != len(rows) or not rows:
        raise ValueError("Missing or duplicate document IDs")
    return documents


def compare(pair, settings):
    first, second = pair
    if [first["weight"], second["weight"]] != [1, 5]:
        raise ValueError("Expected lambda 1 then lambda 5")
    for field in ("base_fingerprint", "source_sha256", "run_id", "assets", "gpu", "cuda",
                  "packages", "bins", "bits", "pilot", "launcher_sha256", "checkout_commit"):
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
    docs1, docs5 = map(document_rows, pair)
    if docs1.keys() != docs5.keys() or docs1.keys() != ref_docs1.keys():
        raise ValueError("Unmatched document IDs")
    differences, tokens = [], []
    for key in sorted(docs1):
        a, b = docs1[key], docs5[key]
        if a["tokens"] != b["tokens"] or a["tokens"] != ref_docs1[key]["tokens"]:
            raise ValueError("Unmatched token counts")
        differences.append(b["nll"] - a["nll"])
        tokens.append(a["tokens"])
    point, low, high = interval(differences, tokens, settings,
                                np.random.default_rng(settings["bootstrap_seed"]))
    return dict(run_id=first["run_id"], pilot=first["pilot"], documents=len(tokens),
                tokens=sum(tokens), delta_nll_per_token=point, ci_low=low, ci_high=high,
                confidence=settings["confidence"], draws=settings["bootstrap_samples"])


def analyze(directory, stage, config):
    names = [f"{stage}-lambda{w}.json" for w in (1, 5)]
    inventory = read_json(directory / f"{stage}-manifest.json")["files"]
    if set(inventory) != set(names):
        raise ValueError("Incomplete pair manifest")
    verify_inventory(directory, inventory)
    pair = [read_json(directory / n) for n in names]
    if any(run["pilot"] != (stage == "pilot") for run in pair):
        raise ValueError("Unexpected evaluation stage")
    row = compare(pair, config["analysis"])
    output = config.path("results") / "tv3" / directory.name / stage
    save_table(output / "uncertainty_ci.csv", [row])
    save_table(output / "sensitivity_and_budget.csv", (
        dict(weight=run["weight"], gpu_function_hours=run["elapsed_gpu_function_s"]/3600,
             ppl=run["evaluation"]["clip_weighted_hist_int4"]["ppl"],
             model_weight_bytes=run["evaluation"]["clip_weighted_hist_int4"]["model_weight_bytes"],
             inference_seconds_median=np.median(run["evaluation"]["clip_weighted_hist_int4"]["inference_timing"]["seconds"]))
        for run in pair))
    measured = []
    for run in pair:
        sweep = run["sweep"]["clip_weighted_hist_int4"]
        result = run["evaluation"]["clip_weighted_hist_int4"]
        reference = run["evaluation"]["fp32_reference"]
        measured.append(dict(weight=run["weight"], bits=run["bits"], bins=run["bins"],
            documents=len(result["doc_stats"]), tokens=result["total_tokens"],
            mse_clip=sweep["mse_clip"], mse_round=sweep["mse_round"], mse_cross=sweep["mse_cross"],
            mse_total=sweep["mse_total"], logits_l2=result["logits_l2"],
            nll_per_token=result["total_nll"]/result["total_tokens"], ppl=result["ppl"],
            fp32_ppl=reference["ppl"], inference_seconds=np.median(result["inference_timing"]["seconds"]),
            gpu_function_seconds=run["elapsed_gpu_function_s"], bytes=result["model_weight_bytes"]))
    save_table(output / "paired_metrics.csv", measured)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--stage", choices=["pilot", "full"], required=True)
    args = parser.parse_args()
    print(analyze(args.directory, args.stage, Config.load(Path("config.yaml"))))
