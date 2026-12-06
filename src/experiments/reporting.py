"""Summary table builders and matplotlib figure generators for A3 deliverables."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np

from src.core.config import Config
from src.core.io import read_csv_rows, read_json, save_table, verify_inventory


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
            owner = (
                self.config.owner_for(method)
                if method.startswith(tuple(self.config["owners"]))
                else "ThanhVien1"
            )
            yield {
                "phuong_an": method,
                "bai_toan": "WikiText-2 / archived qwen1p7b-b2",
                "kich_co": result["total_tokens"],
                "sai_so": result["logits_l2"],
                "thoi_gian_s": result["elapsed_s"],
                "bo_nho_byte": result.get("variant_bytes", ""),
                "ghi_chu": (
                    f"{owner} (current owner); PPL={result['ppl']}; "
                    "elapsed evaluation seconds; saved variant bytes"
                ),
            }

    def collect_matrix(self) -> Iterator[dict[str, Any]]:
        """Validate GPU matrix snapshots and emit ``ket_qua.csv`` & per-run CSV rows."""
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
            run_owners = run["config"].get("owners", self.config["owners"])
            checks = {
                f"{method}_int{bits}"
                for method in run_owners
                for bits in run["config"]["quantization"]["bits"]
            }
            expected = checks | {"float16_storage", "fp32_reference"}
            if set(evaluations) != expected:
                raise ValueError(f"Missing or unexpected matrix modes: {set(evaluations) ^ expected}")

            reference = evaluations["fp32_reference"]
            doc_tokens = [(d["doc_index"], d["tokens"]) for d in reference["doc_stats"]]
            rows: list[dict[str, Any]] = []
            for name, evaluation in evaluations.items():
                if [(d["doc_index"], d["tokens"]) for d in evaluation["doc_stats"]] != doc_tokens:
                    raise ValueError(f"Unmatched document tokens for {name}")
                errors = run["sweep"].get(name, {})
                row = {
                    "method": name,
                    "run_id": run["run_id"],
                    "stage": stage,
                    "tokens": evaluation["total_tokens"],
                    "ppl": evaluation["ppl"],
                    "nll_per_token": evaluation["total_nll"] / evaluation["total_tokens"],
                    "logits_l2": evaluation["logits_l2"],
                    "inference_seconds": float(np.median(evaluation["inference_timing"]["seconds"])),
                    "model_weight_bytes": evaluation["model_weight_bytes"],
                    "mse_clip": errors.get("mse_clip", ""),
                    "mse_round": errors.get("mse_round", ""),
                    "mse_total": errors.get("mse_total", ""),
                }
                rows.append(row)
                yield {
                    "phuong_an": name,
                    "bai_toan": f"WikiText-2/matrix/{row['run_id']}/{stage}",
                    "kich_co": row["tokens"],
                    "sai_so": row["logits_l2"],
                    "thoi_gian_s": row["inference_seconds"],
                    "bo_nho_byte": row["model_weight_bytes"],
                    "ghi_chu": f"{self.config.owner_for(name)}; PPL={row['ppl']}; sampled logits L2",
                }
            save_table(
                self.config.path("results") / "matrix" / run["run_id"] / stage / "format_comparison.csv",
                rows,
            )

    def collect_group_asym(self) -> Iterator[dict[str, Any]]:
        """Validate GPU Group128Asym snapshots and emit ``ket_qua.csv`` & per-run CSV rows."""
        for manifest_path in sorted(self.config.path("snapshots").glob("group_asym/*/*-manifest.json")):
            folder = manifest_path.parent
            files = read_json(manifest_path)["files"]
            verify_inventory(folder, files)
            for filename in sorted(files):
                run = read_json(folder / filename)
                stage = "pilot" if run["pilot"] else "full"
                evaluations = run["evaluation"]
                rows: list[dict[str, Any]] = []
                for name, evaluation in evaluations.items():
                    errors = run["sweep"].get(name, {})
                    row = {
                        "method": name,
                        "run_id": run["run_id"],
                        "stage": stage,
                        "tokens": evaluation["total_tokens"],
                        "ppl": evaluation["ppl"],
                        "nll_per_token": evaluation["total_nll"] / evaluation["total_tokens"],
                        "logits_l2": evaluation["logits_l2"],
                        "inference_seconds": float(np.median(evaluation["inference_timing"]["seconds"])),
                        "model_weight_bytes": evaluation["model_weight_bytes"],
                        "mse_clip": errors.get("mse_clip", ""),
                        "mse_round": errors.get("mse_round", ""),
                        "mse_total": errors.get("mse_total", ""),
                    }
                    rows.append(row)
                    yield {
                        "phuong_an": name,
                        "bai_toan": f"WikiText-2/group_asym/{row['run_id']}/{stage}",
                        "kich_co": row["tokens"],
                        "sai_so": row["logits_l2"],
                        "thoi_gian_s": row["inference_seconds"],
                        "bo_nho_byte": row["model_weight_bytes"],
                        "ghi_chu": f"{self.config.owner_for(name)}; PPL={row['ppl']}; sampled logits L2",
                    }
                save_table(
                    self.config.path("results") / "group_asym" / run["run_id"] / stage / "format_comparison.csv",
                    rows,
                )

    @staticmethod
    def write_figures(folder: Path) -> None:
        """Render complexity log-log and empirical bootstrap coverage plots into ``folder``."""
        from matplotlib import pyplot as plt

        raw = read_csv_rows(folder / "complexity_loglog.csv")
        fig, axes = plt.subplots(2, 2, figsize=(12, 7))
        for index, phase in enumerate(("select", "quantize")):
            for method in sorted({row["method"] for row in raw}):
                rows = [r for r in raw if r["phase"] == phase and r["method"] == method]
                sizes = sorted({int(r["size"]) for r in rows})
                for axis, metric in zip(axes[index], ("seconds", "peak_rss_bytes")):
                    medians = [
                        float(np.median([float(r[metric]) for r in rows if int(r["size"]) == n]))
                        for n in sizes
                    ]
                    axis.loglog(sizes, medians, ".-", label=method)
                    axis.set(xlabel="Weights", ylabel=metric, title=phase)
                    axis.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / "complexity.png")
        plt.close(fig)

        coverage_rows = read_csv_rows(folder / "coverage.csv")
        fig, ax = plt.subplots()
        for row in coverage_rows:
            rate = float(row["coverage"])
            ax.errorbar(
                int(row["documents"]),
                rate,
                yerr=[[rate - float(row["wilson_low"])], [float(row["wilson_high"]) - rate]],
                fmt="o",
            )
        ax.axhline(float(coverage_rows[0]["confidence"]), linestyle=":")
        ax.set(xlabel="Independent documents", ylabel="Empirical coverage (Wilson interval)")
        fig.savefig(folder / "coverage.png")
        plt.close(fig)

    def __repr__(self) -> str:
        """Return a concise representation of the reporter."""
        return f"ResultReporter(root={self.config.root.name!r})"


def archived_formats(config: Config) -> Iterator[dict[str, Any]]:
    """Compatibility wrapper calling ``ResultReporter(config).collect_archived()``."""
    return ResultReporter(config).collect_archived()


def matrix_results(config: Config) -> Iterator[dict[str, Any]]:
    """Compatibility wrapper calling ``ResultReporter(config).collect_matrix()``."""
    return ResultReporter(config).collect_matrix()


def group_asym_results(config: Config) -> Iterator[dict[str, Any]]:
    """Compatibility wrapper calling ``ResultReporter(config).collect_group_asym()``."""
    return ResultReporter(config).collect_group_asym()


def write_figures(folder: Path) -> None:
    """Compatibility wrapper calling ``ResultReporter.write_figures(folder)``."""
    ResultReporter.write_figures(folder)
