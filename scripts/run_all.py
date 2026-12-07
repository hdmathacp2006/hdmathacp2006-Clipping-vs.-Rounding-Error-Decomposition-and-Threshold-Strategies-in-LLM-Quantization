"""Single CPU entrypoint running all local A3 sweeps, benchmarks, and reporting."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.benchmark_host import record_restore_host
from src.block_studies import run_block_study
from src.config import Config
from src.experiments import A3Suite, ComplexityBenchmark
from src.io import save_table
from src.reporting import ResultReporter
from src.report_tables import write_report_tables
from src.restoration_benchmark import run_restoration_benchmark
from src.study_reporting import replay_gpu_studies


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    config = Config.load(parser.parse_args().config)
    folder = config.path("results")

    suite = A3Suite(config)
    suite.run_lambda()
    reporter = ResultReporter(config)
    reporter.plot_lambda_curve(folder / "tv3")
    methods = suite.run_all()
    aligned = run_block_study(config)
    restores = run_restoration_benchmark(config)
    record_restore_host(folder)
    complexity = ComplexityBenchmark(config).run()
    reporter.write_figures(folder / "tv3")

    main_rows = [
        dict(
            phuong_an=f'{r["method"]}/INT{r["bits"]}',
            bai_toan=f'Qwen3-1.7B-Base/k_proj/{r["case"]}',
            kich_co=r["n"],
            sai_so=r["mse_total"],
            thoi_gian_s="",
            bo_nho_byte="",
            ghi_chu=f'{config.owner_for(r["method"])}; c={r["threshold"]}; weight MSE',
        )
        for r in methods
    ]
    main_rows.extend(
        dict(
            phuong_an=r["method"],
            bai_toan=f'CPU benchmark/{r["phase"]}',
            kich_co=r["size"],
            sai_so="",
            thoi_gian_s=r["median_seconds"],
            bo_nho_byte=r["peak_rss_bytes"],
            ghi_chu=f'{config.owner_for(r["method"])}; median runtime; peak RSS',
        )
        for r in complexity
    )
    block_methods = {"tensor": "minmax", "group": "group128_quant", "group_asym": "group128_asym"}
    main_rows.extend(
        dict(phuong_an=f'{block_methods[r["granularity"]]}/INT{r["bits"]}',
             bai_toan=f'aligned blocks/{r["case"]}/held-out layers',
             kich_co=r["heldout_layers"], sai_so=r["heldout_normalized_mse"],
             thoi_gian_s="", bo_nho_byte="",
             ghi_chu=f'{config.owner_for(block_methods[r["granularity"]])}; '
                     f'normalized weight MSE at calibration percentile {r["percentile"]}')
        for r in aligned
    )
    main_rows.extend(
        dict(phuong_an=r["mode"], bai_toan="CPU benchmark/restore",
             kich_co=r["weights"], sai_so="", thoi_gian_s=r["median_seconds"],
             bo_nho_byte=r["peak_traced_bytes"],
             ghi_chu="ThanhVien3; restoration median runtime; peak traced bytes")
        for r in restores
    )
    main_rows.extend(reporter.collect_archived())
    main_rows.extend(reporter.collect_matrix())
    main_rows.extend(reporter.collect_group_asym())
    main_rows.extend(reporter.collect_lambda_pairs())
    save_table(folder / "ket_qua.csv", main_rows)
    replay_gpu_studies(config)
    write_report_tables(folder)


if __name__ == "__main__":
    main()
