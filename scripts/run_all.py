"""Single CPU entrypoint running all local A3 sweeps, benchmarks, and reporting."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.block_studies import k_rule
from src.blocks import run_blocks
from src.complexity import ComplexityBenchmark, dequant_benchmark, matmul_benchmark
from src.config import Config
from src.decompose import analyze_sources
from src.io import save_table
from src.legacy.histogram import run_legacy
from src.reporting import ResultReporter, method_label, result_row
from src.report_tables import write_report_tables
from src.sweep import fixture, run_a3
from src.uncertainty import coverage, plasmode_coverage


MATMUL_LABELS = {"float32": ("fp32_reference",), "float16_native": ("float16", "native"), "float16": ("float16",),
                 "bfloat16": ("bfloat16",), "int8_group": ("int8_group",), "int4_group": ("int4_group",),
                 "int4_group_blockwise": ("int4_group", "blockwise")}


def source_label(method: str, bits: int, kind: str) -> str:
    """``group128_p9975`` -> ``group128_quant/INT4/p9975_<kind>``; other decompose labels keep their method."""
    if method.startswith("group128_p"):
        return method_label(f"group128_quant_int{bits}", f'{method.removeprefix("group128_")}_{kind}')
    return method_label(f"{method}_int{bits}", kind)


def coverage_rows(config: Config) -> list[dict]:
    """Gaussian coverage check plus the plasmode check on real per-document NLL differences."""
    from src.io import read_json, verify_inventory

    analysis = config["analysis"]
    folder = config.path("snapshots") / analysis["coverage_snapshot"]
    verify_inventory(folder, read_json(folder / "manifest.json")["files"])
    evaluation = read_json(folder / "matrix.json")["evaluation"]
    first, second = (evaluation[name]["doc_stats"] for name in analysis["coverage_pair"])
    differences = [b["nll"] - a["nll"] for a, b in zip(first, second, strict=True)]
    tokens = [a["tokens"] for a in first]
    return [*coverage(analysis), *plasmode_coverage(analysis, differences, tokens)]


def gpu_runs(config: Config) -> list[dict]:
    """GPU-function seconds and hardware of every verified snapshot, so report timings are traceable."""
    from src.io import read_json, verify_inventory

    rows = []
    for manifest in sorted(config.path("snapshots").rglob("*manifest.json")):
        verify_inventory(manifest.parent, read_json(manifest)["files"])
        for name in read_json(manifest)["files"]:
            run = read_json(manifest.parent / name)
            seconds = run.get("gpu_function_seconds", run.get("elapsed_gpu_function_s"))
            if seconds is not None:
                rows.append(dict(snapshot=(manifest.parent / name).relative_to(config.path("snapshots")).as_posix(),
                                 run_id=run.get("run_id", ""), pilot=run.get("pilot", ""), gpu=run.get("gpu", ""),
                                 gpu_function_seconds=seconds))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    config = Config.load(parser.parse_args().config)
    folder = config.path("results")

    start = perf_counter()

    def phase(label: str) -> None:
        print(f"[{perf_counter() - start:7.1f} s] {label}", flush=True)

    reporter = ResultReporter(config)
    run_legacy(config, fixture(config))
    reporter.plot_lambda_curve(folder / "legacy")
    phase("legacy lambda study")
    methods = run_a3(config)
    phase("A3 sweeps, reversal and controlled studies")
    block_tables = run_blocks(config)
    phase("21-tensor block sweep, bounds and block studies")
    complexity = ComplexityBenchmark(config).run()
    phase("complexity benchmark")
    save_table(folder / "tv3" / "coverage.csv", coverage_rows(config))
    phase("CI coverage (Gaussian and plasmode)")
    dequant, _ = dequant_benchmark(config)
    matmul = matmul_benchmark(config)
    reporter.write_figures(folder / "tv3")
    phase("dequantization benchmark and figures")

    bits = config["quantization"]["bits"][0]
    main_rows = [
        result_row(config, method_label(f'{r["method"]}_int{r["bits"]}'), f'Qwen3-1.7B-Base/k_proj fixture/{r["case"]}',
                   r["n"], "weight_mse", r["mse_total"], note=f'c={r["threshold"]}')
        for r in methods
    ]
    main_rows.extend(
        result_row(config, method_label(f'{r["method"]}_int{bits}'), f'CPU benchmark/{r["phase"]}', r["size"],
                   "none", thoi_gian_s=r["median_seconds"], bo_nho_byte=r["peak_rss_bytes"],
                   note="median runtime; peak RSS")
        for r in complexity
    )
    main_rows.extend(
        result_row(config, method_label(r["format"]), "CPU benchmark/dequantize to FP32", r["size"], "none",
                   thoi_gian_s=r["median_seconds"], bo_nho_byte=r["stored_bytes"],
                   note="median runtime; stored payload bytes")
        for r in dequant
    )
    main_rows.extend(
        result_row(config, method_label(*MATMUL_LABELS[r["format"]]),
                   f'CPU benchmark/matmul {r["out_features"]}x{r["in_features"]} @ {r["tokens"]} tokens',
                   r["out_features"] * r["in_features"], "none", thoi_gian_s=r["median_seconds"],
                   bo_nho_byte=r["stored_bytes"], note=f'decode + W @ X; relative output error {r["relative_output_error"]:.3g}')
        for r in matmul
    )
    main_rows.extend(reporter.collect_archived())
    main_rows.extend(reporter.collect_matrix())
    main_rows.extend(reporter.collect_group_asym())
    main_rows.extend(reporter.collect_lambda_pairs())
    harm, contrasts = analyze_sources(config)
    save_table(folder / "a3" / "source_harm.csv", harm)
    save_table(folder / "a3" / "source_contrasts.csv", contrasts)
    save_table(folder / "a3" / "k_rule.csv", list(k_rule(config, block_tables["blocks_curves"], contrasts)))
    main_rows.extend(
        result_row(config, source_label(r["method"], r["bits"], r["kind"]),
                   f'Qwen3-1.7B-Base/WikiText-2 GPU/error source/{r["run_id"]}', r["n"], "delta_ppl", r["delta_ppl"],
                   note=f'weight MSE {r["mse"]:.4g}; dNLL/token {r["dnll"]:.4g} [{r["dnll_low"]:.4g}, {r["dnll_high"]:.4g}]')
        for r in harm
    )
    save_table(folder / "ket_qua.csv", main_rows)
    save_table(folder / "gpu_runs.csv", gpu_runs(config))
    write_report_tables(folder)
    phase("snapshot replay, ket_qua.csv and report tables")


if __name__ == "__main__":
    main()
