"""Synthetic outlier-regime study: paired ACIQ comparisons with bootstrap CIs."""
from __future__ import annotations

import numpy as np

from src.config import Config
from src.strategies import ThresholdRequest, build_all_strategies
from src.synthetic import SyntheticGenerator
from src.uncertainty import interval


def measure_regime(raw, grouped, tensor, methods, design):
    fraction, severity, seed, bits = design
    scores = grouped.setdefault((fraction, severity), {name: [] for name in methods})
    for name, method in methods.items():
        result = method.quantize(ThresholdRequest(tensor, bits))
        raw.append(
            dict(
                seed=seed,
                bits=bits,
                outlier_fraction=fraction,
                amplitude_over_base_std=severity,
                method=name,
                **result.breakdown.to_row(),
            )
        )
        scores[name].append(result.breakdown.mse_total)


def decision_study(config: Config):
    settings = config["a3"]
    analysis = config["analysis"]
    methods = build_all_strategies(config["quantization"])
    raw, grouped, pair_summaries = [], {}, []
    for seed in range(settings["regime_seed"], settings["regime_seed"] + settings["regime_repeats"]):
        for fraction in settings["outlier_fractions"]:
            for severity in settings["outlier_severities"]:
                tensor = SyntheticGenerator.laplace_with_outliers(
                    seed, settings["regime_size"], fraction, severity
                )
                measure_regime(raw, grouped, tensor, methods, (fraction, severity, seed, settings["decision_bits"]))
    for (fraction, severity), results in grouped.items():
        for other in ("minmax", "group128_asym", "group128_quant"):
            differences = np.subtract(results["aciq_laplace"], results[other])
            point, low, high = interval(
                differences,
                np.ones_like(differences),
                analysis,
                np.random.default_rng(analysis["bootstrap_seed"]),
            )
            pair_summaries.append(
                dict(
                    bits=settings["decision_bits"],
                    outlier_fraction=fraction,
                    amplitude_over_base_std=severity,
                    first="aciq_laplace",
                    second=other,
                    delta_mse=point,
                    ci_low=low,
                    ci_high=high,
                    winner="aciq_laplace" if high < 0 else other if low > 0 else "uncertain",
                )
            )
    return raw, pair_summaries
