"""Summary table builders and matplotlib figure generators for A3 deliverables."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np

from src.config import Config
from src.legacy.histogram import analyze_lambda_pair
from src.io import read_csv_rows, read_json, save_table, verify_inventory
from src.model_comparisons import matrix_intervals, paired_row, reference_matches
from src.strategies import STRATEGY_NAMES

# Every ``ket_qua.csv`` row states which error measure ``sai_so`` holds ("none" for pure cost rows).
METRICS = ("weight_mse", "logits_l2", "delta_nll", "delta_ppl", "none")
_ALIASES = {"float16_storage": "float16", "bfloat16_storage": "bfloat16",
            "int4_group": "group128_quant_int4", "int8_group": "group128_quant_int8"}


def method_label(name: str, variant: str = "") -> str:
    """Canonical ``phuong_an``: ``<method>[/INT<b>][/<variant>]`` (e.g. ``minmax_int4`` -> ``minmax/INT4``)."""
    base = _ALIASES.get(name, name)
    for bits in (4, 8):
        if base.endswith(f"_int{bits}"):
            base = f"{base[:-5]}/INT{bits}"
    return f"{base}/{variant}" if variant else base


def result_row(config: Config, label: str, bai_toan: str, kich_co: Any, metric: str, sai_so: Any = "",
               thoi_gian_s: Any = "", bo_nho_byte: Any = "", note: str = "") -> dict[str, Any]:
    """One ``ket_qua.csv`` row; ``ghi_chu`` always starts with the owner and ``metric=<kind>``."""
    if metric not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}")
    return dict(phuong_an=label, bai_toan=bai_toan, kich_co=kich_co, sai_so=sai_so, thoi_gian_s=thoi_gian_s,
                bo_nho_byte=bo_nho_byte,
                ghi_chu=f"{config.owner_for(label)}; metric={metric}" + (f"; {note}" if note else ""))


class ResultReporter:
    """Validate verified GPU/CPU snapshots and format A3 summary tables and plots."""

    def __init__(self, config: Config) -> None:
        """Initialize the reporter with a validated ``Config``."""
        self.config = config

    def collect_archived(self) -> Iterator[dict[str, Any]]:
        """Yield main-table rows from the verified archived Qwen3-1.7B-Base snapshot."""
        directory = self.config.path("snapshots") / self.config["analysis"]["archived_run"] / "snapshot"
        manifest = read_json(directory / "manifest.json")
        verify_inventory(directory, manifest["files"])
        for method, result in read_json(directory / "eval_summary.json").items():
            yield result_row(self.config, method_label(method), "WikiText-2/archived/qwen1p7b-b2",
                             result["total_tokens"], "logits_l2", result["logits_l2"], result["elapsed_s"],
                             result.get("variant_bytes", ""),
                             f"PPL={result['ppl']}; elapsed evaluation seconds; saved variant bytes")

    def _emit_eval_table(self, run: dict[str, Any], stage: str, subdir: str) -> Iterator[dict[str, Any]]:
        """Save per-run ``format_comparison.csv`` and yield ``ket_qua.csv`` rows."""
        rows: list[dict[str, Any]] = []
        for name, evaluation in run["evaluation"].items():
            errors = run["sweep"].get(name, {})
            row = {
                "method": name,
                "run_id": run["run_id"],
                "stage": stage,
                "tokens": evaluation["total_tokens"],
                "ppl": evaluation["ppl"],
                "nll_per_token": evaluation["total_nll"] / evaluation["total_tokens"],
                "logits_l2": evaluation["logits_l2"],
                "logits_relative_l2": evaluation.get("logits_relative_l2", ""),
                "logits_kl": evaluation.get("logits_kl", ""),
                "inference_seconds": float(np.median(evaluation["inference_timing"]["seconds"])),
                "model_weight_bytes": evaluation["model_weight_bytes"],
                "mse_clip": errors.get("mse_clip", ""),
                "mse_round": errors.get("mse_round", ""),
                "mse_total": errors.get("mse_total", ""),
                "mse_cross": errors.get("mse_cross", ""),
                "clip_fraction": errors.get("clip_fraction", ""),
                "gpu": run["gpu"],
                "restore_seconds": evaluation.get("restore_seconds", ""),
                "forward_peak_allocated_bytes": evaluation.get("forward_peak_allocated_bytes", ""),
                "fp32_repeat_max_doc_nll_per_token_delta": evaluation.get("fp32_repeat_max_doc_nll_per_token_delta", ""),
            }
            rows.append(row)
            yield result_row(self.config, method_label(name), f"WikiText-2/{subdir}/{row['run_id']}/{stage}",
                             row["tokens"], "logits_l2", row["logits_l2"], row["inference_seconds"],
                             row["model_weight_bytes"], f"PPL={row['ppl']}; sampled logits L2; median forward seconds")
        save_table(
            self.config.path("results") / subdir / run["run_id"] / stage / "format_comparison.csv",
            rows,
        )

    def matrix_runs(self) -> Iterator[tuple[dict, str]]:
        """Load validated matrix snapshots in deterministic run order."""
        for manifest_path in sorted(self.config.path("snapshots").glob("matrix/*/*/manifest.json")):
            folder = manifest_path.parent
            files = read_json(manifest_path)["files"]
            if set(files) != {"matrix.json"}:
                raise ValueError(f"Invalid matrix manifest: {manifest_path}")
            verify_inventory(folder, files)
            run = read_json(folder / "matrix.json")
            stage = "pilot" if run["pilot"] else "full"
            if folder.name != stage or folder.parent.name != run["run_id"]:
                raise ValueError(f"Matrix path disagrees with metadata: {folder}")

            evaluations = run["evaluation"]
            sweep = run["sweep"]
            methods = {entry["method"] for entry in sweep.values()}
            declared = run.get("strategy_names")
            canonical = set(STRATEGY_NAMES)
            historical = (canonical - {"group128_asym"}) | {"clip_weighted_hist"}
            if methods not in (canonical, historical):
                raise ValueError(f"Unexpected matrix strategy roster: {sorted(methods)}")
            if declared is not None and (set(declared) != methods or len(declared) != len(methods)):
                raise ValueError(f"Declared matrix strategies differ from sweep: {declared}")

            expected_sweep = {
                f"{method}_int{bits}"
                for method in methods
                for bits in run["config"]["quantization"]["bits"]
            }
            if set(sweep) != expected_sweep or any(
                key != f'{entry["method"]}_int{entry["bits"]}' for key, entry in sweep.items()
            ):
                raise ValueError(f"Incomplete or mislabeled sweep: {folder}")
            expected = expected_sweep | {"float16_storage", "fp32_reference"}
            if run["config"]["evaluation"].get("include_bfloat16_storage"):
                expected.add("bfloat16_storage")
            if set(evaluations) != expected:
                raise ValueError(f"Missing or unexpected matrix modes: {set(evaluations) ^ expected}")

            doc_tokens = [(d["doc_index"], d["tokens"]) for d in evaluations["fp32_reference"]["doc_stats"]]
            for name, evaluation in evaluations.items():
                if [(d["doc_index"], d["tokens"]) for d in evaluation["doc_stats"]] != doc_tokens:
                    raise ValueError(f"Unmatched document tokens for {name}")
            yield run, stage

    def collect_matrix(self) -> Iterator[dict[str, Any]]:
        for run, stage in self.matrix_runs():
            yield from self._emit_eval_table(run, stage, "matrix")
            output = self.config.path("results") / "matrix" / run["run_id"] / stage
            save_table(output / "paired_ci.csv", matrix_intervals(run, self.config["analysis"]))

    def collect_group_asym(self) -> Iterator[dict[str, Any]]:
        """Validate GPU Group128Asym snapshots and emit ``ket_qua.csv`` & per-run CSV rows."""
        matrix_runs = list(self.matrix_runs())
        for manifest_path in sorted(self.config.path("snapshots").glob("group_asym/*/*-manifest.json")):
            folder = manifest_path.parent
            files = read_json(manifest_path)["files"]
            verify_inventory(folder, files)
            for filename in sorted(files):
                run = read_json(folder / filename)
                stage = "pilot" if run["pilot"] else "full"
                yield from self._emit_eval_table(run, stage, "group_asym")
                rows = matrix_intervals(run, self.config["analysis"])
                for matrix, matrix_stage in matrix_runs:
                    if stage != matrix_stage or not reference_matches(matrix, run):
                        continue
                    for name in ("group128_asym_int4", "group128_asym_int8"):
                        comparator = name.replace("asym", "quant")
                        if name in run["evaluation"] and comparator in matrix["evaluation"]:
                            rows.append(paired_row((matrix, comparator), (run, name), self.config["analysis"]))
                output = self.config.path("results") / "group_asym" / run["run_id"] / stage
                save_table(output / "paired_ci.csv", rows)

    def collect_lambda_pairs(self) -> Iterator[dict[str, Any]]:
        """Validate ``lambda_pair`` snapshots, emit TV3 CSVs, and yield ``ket_qua.csv`` rows."""
        pairs = self.config.path("snapshots") / "lambda_pair"
        for manifest in sorted(pairs.glob("*/*-manifest.json")):
            stage = manifest.name.split("-")[0]
            if stage not in ("pilot", "full"):
                continue
            row = analyze_lambda_pair(manifest.parent, stage, self.config)
            yield result_row(self.config, method_label("clip_weighted_hist_int4", "lambda5_vs_lambda1"),
                             f"WikiText-2/lambda_pair/{row['run_id']}/{stage}", row["tokens"], "delta_nll",
                             row["delta_nll_per_token"],
                             note=f"paired NLL/token CI [{row['ci_low']}, {row['ci_high']}]")

    @staticmethod
    def plot_lambda_curve(output: Path) -> None:
        """Render the INT4 percentile threshold curve from ``lambda_sweep.csv``."""
        from matplotlib import pyplot as plt

        rows = [
            row
            for row in read_csv_rows(output / "lambda_sweep.csv")
            if (row["case"], row["bits"], row["method"]) == ("original", "4", "percentile")
        ]
        thresholds = [float(row["threshold"]) for row in rows]
        fig, ax = plt.subplots()
        for metric in ("mse_total", "mse_clip", "mse_round"):
            ax.plot(thresholds, [float(row[metric]) for row in rows], marker=".", label=metric)
        best = min(rows, key=lambda row: float(row["mse_total"]))
        ax.axvline(
            float(best["threshold"]),
            linestyle=":",
            label=f"Minimum on grid: P{best['parameter']}",
        )
        ax.set(
            xlabel="Clipping threshold c",
            ylabel="Measured MSE",
            title="Qwen3-1.7B-Base layer 0 k_proj sample, INT4",
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "threshold_curve.png", dpi=150)
        plt.close(fig)

    @staticmethod
    def write_figures(folder: Path) -> None:
        """Render the complexity log-log fits, ns/weight against cache sizes and CI coverage into ``folder``."""
        from matplotlib import pyplot as plt

        raw = read_csv_rows(folder / "complexity_loglog.csv")
        slopes = read_csv_rows(folder / "complexity_slopes.csv")
        fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
        for index, phase in enumerate(("select", "quantize")):
            for method in sorted({row["method"] for row in raw}):
                rows = [r for r in raw if r["phase"] == phase and r["method"] == method]
                sizes = sorted({int(r["size"]) for r in rows})
                for axis, metric in zip(axes[index], ("seconds", "peak_rss_bytes", "peak_traced_bytes")):
                    medians = np.array([
                        float(np.median([float(r[metric]) for r in rows if int(r["size"]) == n])) for n in sizes
                    ])
                    fit = next(r for r in slopes if (r["method"], r["phase"], r["metric"], int(r["minimum"]))
                               == (method, phase, metric, min(sizes)))
                    ci = f' [{float(fit["ci_low"]):.2f}; {float(fit["ci_high"]):.2f}]' if fit.get("ci_low") else ""
                    line, = axis.loglog(sizes, medians, ".", label=f'{method}: slope {float(fit["slope"]):.2f}{ci}')
                    lx = np.log(sizes)
                    coef = np.polyfit(lx, np.log(np.maximum(medians, 1e-12)), 1)
                    axis.loglog(sizes, np.exp(np.polyval(coef, lx)), "-", color=line.get_color(), linewidth=1)
                    axis.set(xlabel="Weights N", ylabel=metric, title=f"{phase} (lines: OLS fit)")
            for axis in axes[index]:
                lo, hi = axis.get_ylim()
                n0, n1 = 4096, 4194304
                y0 = np.sqrt(lo * hi) / 30
                axis.loglog([n0, n1], [y0, y0 * n1 / n0], "k:", linewidth=1, label="slope 1 reference")
                axis.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(folder / "complexity.png", dpi=130)
        plt.close(fig)

        summary = read_csv_rows(folder / "complexity_summary.csv")
        caches = read_csv_rows(folder / "cache_levels.csv") if (folder / "cache_levels.csv").exists() else []
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for axis, phase in zip(axes, ("select", "quantize")):
            for method in sorted({r["method"] for r in summary}):
                rows = sorted((r for r in summary if (r["method"], r["phase"]) == (method, phase)), key=lambda r: int(r["size"]))
                line, = axis.semilogx([int(r["size"]) for r in rows], [float(r["ns_per_element"]) for r in rows], "o-", label=method)
                for cache in caches:
                    if (cache["method"], cache["phase"]) == (method, phase):
                        axis.axvline(float(cache["crossing_n"]), color=line.get_color(),
                                     linestyle="--" if cache["level"] == "L2" else ":", linewidth=0.8)
            axis.set(xlabel="Weights N (dashed: working set = L2, dotted: = L3)", ylabel="ns per weight", title=phase)
            axis.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(folder / "ns_per_weight.png", dpi=130)
        plt.close(fig)

        coverage_rows = read_csv_rows(folder / "coverage.csv")
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for scenario, marker in (("gaussian", "s"), ("independent", "o"), ("clustered", "x")):
            rows = [r for r in coverage_rows if r["scenario"] == scenario]
            if not rows:
                continue
            xs = [int(r["documents"]) + (0.6 * int(r["cluster_size"]) if scenario == "clustered" else 0) for r in rows]
            rates = [float(r["coverage"]) for r in rows]
            err = [[rate - float(r["wilson_low"]) for rate, r in zip(rates, rows)],
                   [float(r["wilson_high"]) - rate for rate, r in zip(rates, rows)]]
            label = {"gaussian": "Gaussian i.i.d. documents", "independent": "plasmode: real 62 documents",
                     "clustered": "plasmode, clusters m = " + ", ".join(r["cluster_size"] for r in rows)}[scenario]
            ax.errorbar(xs, rates, yerr=err, fmt=marker, capsize=3, label=label)
        ax.axhline(float(coverage_rows[0]["confidence"]), linestyle=":", color="black")
        ax.set(xlabel="Documents n", ylabel="Empirical coverage (Wilson 95%)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(folder / "coverage.png", dpi=130)
        plt.close(fig)

    def __repr__(self) -> str:
        """Return a concise representation of the reporter."""
        return f"ResultReporter(root={self.config.root.name!r})"


def write_figures(folder: Path) -> None:
    """Compatibility wrapper calling ``ResultReporter.write_figures(folder)``."""
    ResultReporter.write_figures(folder)
