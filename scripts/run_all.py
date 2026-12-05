import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.plot_lambda import plot
from scripts.study_lambda import load_verified_fixture, run
from src.config import Config
from src.reporting import archived_formats, build_minmax_result_rows, write_figures
from src.studies import run_minmax_study, run_percentile_sweep_study
from src.tv3_studies import reversal_study, run_cpu_studies, save_table


def main(argv=None):
    """Run the shared CPU pipeline or one independent TV1 experiment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--strategy", choices=("minmax",))
    mode.add_argument("--experiment", choices=("percentile-sweep",))
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    folder = config.path("results")
    fixture = load_verified_fixture(config)
    experiments = folder / "experiments"
    if args.experiment == "percentile-sweep":
        save_table(experiments / "percentile_sweep.csv", run_percentile_sweep_study(config, fixture))
        return
    minmax_rows = run_minmax_study(config, fixture)
    if args.strategy == "minmax":
        save_table(experiments / "minmax.csv", minmax_rows)
        return

    rows = run(config)
    plot(folder / "tv3")
    reversal_study(config)
    run_cpu_studies(config)
    write_figures(folder / "tv3")
    main_rows = [
        dict(phuong_an=f'{r["method"]}@{r["parameter"]}/INT{r["bits"]}',
             bai_toan=f'Qwen3-1.7B-Base/k_proj/{r["case"]}', kich_co=r["n"],
             sai_so=r["mse_total"], thoi_gian_s="", bo_nho_byte="",
             ghi_chu=f'ThanhVien3; c={r["threshold"]}; weight MSE')
        for r in rows]
    main_rows.extend(build_minmax_result_rows(minmax_rows))
    main_rows.extend(archived_formats(config))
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
