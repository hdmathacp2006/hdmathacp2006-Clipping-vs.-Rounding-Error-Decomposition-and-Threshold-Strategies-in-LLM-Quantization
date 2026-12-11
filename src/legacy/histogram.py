"""Historical clip-weighted histogram selector (lambda study) kept only to replay archived runs.

Not one of the four compared methods; see report/lambda.md."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.config import Config
from src.io import read_json, save_table, sha256_file, verify_inventory
from src.ops import NUMPY_OPS, ops_for
from src.quantize import qmax_for_bits, quantize_tensor
from src.strategy import ClipStrategy, ThresholdRequest
from src.sweep import case_arrays
from src.uncertainty import interval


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
    save_table(config.path("results") / "legacy" / "reversal.csv", rows)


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
    """Run the CPU lambda/percentile fixture sweep and save ``results/legacy/lambda_sweep.csv``."""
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
    output = config.path("results") / "legacy"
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
    output = config.path("results") / "legacy" / directory.name / stage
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


def run_legacy(config: Config, values: np.ndarray) -> None:
    """Regenerate every legacy histogram/lambda output under ``results/legacy``."""
    folder = config.path("results") / "legacy"
    run_lambda_study(config)
    reversal_study(config)
    rows = list(histogram_objectives(config, values))
    save_table(folder / "histogram_objectives.csv", rows)
    save_table(folder / "histogram_objective_summary.csv", objective_summary(rows))

