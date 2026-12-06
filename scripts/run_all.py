import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.plot_lambda import plot
from scripts.study_lambda import run
from src.core.config import Config
from src.core.io import save_table
from src.experiments.a3_suite import A3ExperimentSuite
from src.experiments.reporting import ResultReporter
from src.experiments.stats import ComplexityBenchmark


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    config = Config.load(parser.parse_args().config)
    folder = config.path("results")
    rows = run(config)
    plot(folder / "tv3")
    methods = A3ExperimentSuite(config).run_all()
    ComplexityBenchmark(config).run()
    reporter = ResultReporter(config)
    reporter.write_figures(folder / "tv3")
    main_rows = [
        dict(phuong_an=f'{r["method"]}@{r["parameter"]}/INT{r["bits"]}',
             bai_toan=f'Qwen3-1.7B-Base/k_proj/{r["case"]}', kich_co=r["n"],
             sai_so=r["mse_total"], thoi_gian_s="", bo_nho_byte="",
             ghi_chu=f'ThanhVien3; c={r["threshold"]}; weight MSE')
        for r in rows]
    main_rows.extend(
        dict(phuong_an=f'{r["method"]}/INT{r["bits"]}',
             bai_toan=f'Qwen3-1.7B-Base/k_proj/{r["case"]}', kich_co=r["n"],
             sai_so=r["mse_total"], thoi_gian_s="", bo_nho_byte="",
             ghi_chu=f'{config.owner_for(r["method"])}; c={r["threshold"]}; weight MSE')
        for r in methods
    )
    main_rows.extend(reporter.collect_archived())
    main_rows.extend(reporter.collect_matrix())
    main_rows.extend(reporter.collect_group_asym())
    from scripts.analyze_pair import analyze
    pairs = config.path("snapshots") / "lambda_pair"
    for manifest in sorted(pairs.glob("*/*-manifest.json")):
        stage = manifest.name.split("-")[0]
        if stage not in ("pilot", "full"):
            continue
        row = analyze(manifest.parent, stage, config)
        main_rows.append(dict(phuong_an="lambda5-lambda1/INT4",
                              bai_toan=f"WikiText-2/{stage}/{row['run_id']}", kich_co=row["tokens"],
                              sai_so=row["delta_nll_per_token"], thoi_gian_s="", bo_nho_byte="",
                              ghi_chu=f"ThanhVien3; paired NLL/token CI [{row['ci_low']}, {row['ci_high']}]"))
    save_table(folder / 'ket_qua.csv', main_rows)


if __name__ == "__main__":
    main()
