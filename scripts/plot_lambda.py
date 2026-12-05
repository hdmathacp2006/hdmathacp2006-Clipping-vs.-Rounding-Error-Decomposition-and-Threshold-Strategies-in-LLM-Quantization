"""Plot the measured INT4 percentile sweep using matplotlib."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    output = Path(__file__).resolve().parents[1] / "results" / "tv3"
    plot(output)


def plot(output):
    with (output / "lambda_sweep.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream)
                if (row["case"], row["bits"], row["method"]) == ("original", "4", "percentile")]
    thresholds = [float(row["threshold"]) for row in rows]
    fig, ax = plt.subplots()
    for metric in ("mse_total", "mse_clip", "mse_round"):
        ax.plot(thresholds, [float(row[metric]) for row in rows], marker=".", label=metric)
    best = min(rows, key=lambda row: float(row["mse_total"]))
    ax.axvline(float(best["threshold"]), linestyle=":", label=f'Minimum on grid: P{best["parameter"]}')
    ax.set(xlabel="Clipping threshold c", ylabel="Measured MSE",
           title="Qwen3-1.7B-Base layer 0 k_proj sample, INT4")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "threshold_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
