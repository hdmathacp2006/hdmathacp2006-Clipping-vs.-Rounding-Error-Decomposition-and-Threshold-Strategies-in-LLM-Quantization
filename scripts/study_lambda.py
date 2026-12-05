"""Run from the repository root with python -m scripts.study_lambda."""
import csv
from pathlib import Path

import numpy as np

from src.ops import NUMPY_OPS
from src.quantize import quantize_tensor
from src.strategies import ClipWeightedHistogramMse, ThresholdRequest


def thresholds(request, design):
    values = request.values
    for percentile in design["percentiles"]:
        yield "percentile", percentile, np.percentile(np.abs(values), percentile)
    for weight in design["lambdas"]:
        selector = ClipWeightedHistogramMse(design["bins"], weight)
        yield "lambda", weight, selector.select(request)
    _, edges = NUMPY_OPS.abs_histogram(values, bins=design["bins"])
    for index, edge in enumerate(edges[1:], start=1):
        yield "bin_edge", index, edge


def measurements(values, design):
    stressed = values.copy()
    stressed[np.argmax(np.abs(values))] *= design["outlier_multiplier"]
    for case, tensor in (("original", values), ("outlier", stressed)):
        for bits in design["bits"]:
            request = ThresholdRequest(tensor, bits)
            for method, parameter, threshold in thresholds(request, design):
                result = quantize_tensor(tensor, bits, float(threshold))
                yield dict(case=case, bits=bits, method=method, parameter=parameter,
                           threshold=result.threshold, step=result.scale,
                           **result.breakdown.to_row())


def main():
    from src.config import Config
    config = Config.load(Path(__file__).resolve().parents[1] / "config.yaml")
    run(config)


def run(config):
    data = config.path("fixture")
    rows = list(measurements(np.load(data / "weights.npy").astype(np.float64), config["fixture_study"]))
    output = config.path("results") / "tv3"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "lambda_sweep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    main()
