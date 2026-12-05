"""Run from the repository root with python -m scripts.study_lambda."""
import csv
from pathlib import Path

import numpy as np

from src.io import read_json, sha256_file
from src.ops import NUMPY_OPS
from src.quantize import load_fixture_tensor, quantize_tensor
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
                           rounding_proxy_mse=(1-result.breakdown.clip_fraction)*result.scale**2/12
                           if result.threshold > 0 else 0.0,
                           **result.breakdown.to_row())


def main():
    from src.config import Config
    config = Config.load(Path(__file__).resolve().parents[1] / "config.yaml")
    run(config)


def load_verified_fixture(config):
    """Load the CPU sample after checking its model revision and checksum."""
    data = config.path("fixture")
    fixture = data / "weights.npy"
    metadata = read_json(data / "parent.json")
    if metadata["model"] != config["model"]["repo"] or metadata["revision"] != config["model"]["revision"]:
        raise ValueError("Fixture belongs to a different model revision")
    if sha256_file(fixture) != metadata["sample_npy_sha256"]:
        raise ValueError("Fixture checksum mismatch")
    return load_fixture_tensor(data)


def run(config):
    values = load_verified_fixture(config)
    rows = list(measurements(values, config["fixture_study"]))
    output = config.path("results") / "tv3"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "lambda_sweep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    main()
