"""Paired bootstrap intervals and simulated coverage checks."""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import NormalDist
from typing import Any, Iterator, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class BootstrapInterval:
    """Confidence interval estimate produced by paired document-level bootstrap."""

    point: float
    low: float
    high: float
    width: float


class BootstrapUQ:
    """Paired document-level bootstrap estimator and Wilson coverage validator."""

    def __init__(self, n_bootstrap: int, confidence: float, seed: int) -> None:
        """Initialize the bootstrap estimator."""
        self.n_bootstrap = int(n_bootstrap)
        self.confidence = float(confidence)
        self.seed = int(seed)

    def delta_ppl(
        self,
        doc_nll_ref: Sequence[float],
        doc_nll_q: Sequence[float],
        doc_tokens: Sequence[int],
    ) -> BootstrapInterval:
        """Compute a paired document-level bootstrap CI for ``delta_ppl``."""
        ref = np.asarray(doc_nll_ref, dtype=np.float64)
        q = np.asarray(doc_nll_q, dtype=np.float64)
        tok = np.asarray(doc_tokens, dtype=np.float64)
        n_docs = len(tok)
        point = float(math.exp(np.sum(q) / np.sum(tok)) - math.exp(np.sum(ref) / np.sum(tok)))
        rng = np.random.default_rng(self.seed)
        idx = rng.integers(0, n_docs, size=(self.n_bootstrap, n_docs))
        tok_sum = np.sum(tok[idx], axis=1)
        deltas = np.exp(np.sum(q[idx], axis=1) / tok_sum) - np.exp(np.sum(ref[idx], axis=1) / tok_sum)
        alpha = 1.0 - self.confidence
        low = float(np.quantile(deltas, alpha / 2.0))
        high = float(np.quantile(deltas, 1.0 - alpha / 2.0))
        return BootstrapInterval(point=point, low=low, high=high, width=high - low)

    def ratio_interval(
        self,
        differences: Any,
        tokens: Any,
        rng: np.random.Generator,
    ) -> tuple[float, float, float]:
        """Compute a token-weighted paired document bootstrap confidence interval."""
        diff_arr = np.asarray(differences, dtype=np.float64)
        tok_arr = np.asarray(tokens, dtype=np.float64)
        if len(tok_arr) < 2 or diff_arr.shape != tok_arr.shape or np.any(tok_arr <= 0):
            raise ValueError("Need at least two paired documents with positive token counts")
        if not np.isfinite(diff_arr).all():
            raise ValueError("Non-finite document NLL")
        sample = rng.integers(len(tok_arr), size=(self.n_bootstrap, len(tok_arr)))
        draws = diff_arr[sample].sum(axis=1) / tok_arr[sample].sum(axis=1)
        alpha = (1.0 - self.confidence) / 2.0
        low, high = np.quantile(draws, [alpha, 1.0 - alpha])
        return float(diff_arr.sum() / tok_arr.sum()), float(low), float(high)

    def __repr__(self) -> str:
        """Return an unambiguous representation of bootstrap configuration."""
        return (
            f"BootstrapUQ(n_bootstrap={self.n_bootstrap}, "
            f"confidence={self.confidence}, seed={self.seed})"
        )


def paired_document_bootstrap(
    doc_nll_ref: Sequence[float],
    doc_nll_q: Sequence[float],
    doc_tokens: Sequence[int],
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> BootstrapInterval:
    """Compatibility wrapper calling ``BootstrapUQ(...).delta_ppl(...)``."""
    return BootstrapUQ(n_bootstrap, confidence, seed).delta_ppl(doc_nll_ref, doc_nll_q, doc_tokens)


def token_iid_bootstrap(
    token_nll_ref: np.ndarray,
    token_nll_q: np.ndarray,
    n_bootstrap: int,
    confidence: float,
    seed: int,
) -> BootstrapInterval:
    """Compute a naive token-level i.i.d. bootstrap CI (demonstrates under-coverage)."""
    n_tok = len(token_nll_ref)
    point = float(math.exp(float(np.mean(token_nll_q))) - math.exp(float(np.mean(token_nll_ref))))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_tok, size=(n_bootstrap, n_tok))
    deltas = np.exp(np.mean(token_nll_q[idx], axis=1)) - np.exp(np.mean(token_nll_ref[idx], axis=1))
    alpha = 1.0 - confidence
    low = float(np.quantile(deltas, alpha / 2.0))
    high = float(np.quantile(deltas, 1.0 - alpha / 2.0))
    return BootstrapInterval(point=point, low=low, high=high, width=high - low)


def interval(
    differences: Any,
    tokens: Any,
    settings: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Compatibility wrapper calling ``BootstrapUQ(...).ratio_interval(...)``."""
    return BootstrapUQ(
        settings["bootstrap_samples"], settings["confidence"], settings.get("bootstrap_seed", 0)
    ).ratio_interval(differences, tokens, rng)


def coverage(settings: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Measure empirical Wilson coverage of the paired bootstrap across document counts."""
    rng = np.random.default_rng(settings["bootstrap_seed"])
    trials = settings["coverage_trials"]
    truth = settings["coverage_delta_nll"]
    z = NormalDist().inv_cdf((1.0 + settings["confidence"]) / 2.0)
    for n in settings["coverage_sizes"]:
        hits = 0
        for _ in range(trials):
            tokens = rng.integers(1, settings["token_block_size"] + 1, size=n)
            differences = tokens * (truth + rng.normal(0, settings["coverage_paired_halfwidth"], n))
            _, low, high = interval(differences, tokens, settings, rng)
            hits += int(low <= truth <= high)
        rate = hits / trials
        divisor = 1.0 + z * z / trials
        center = (rate + z * z / (2.0 * trials)) / divisor
        radius = z * float(np.sqrt(rate * (1.0 - rate) / trials + z * z / (4.0 * trials**2))) / divisor
        yield {
            "scenario": "gaussian",
            "documents": n,
            "cluster_size": 1,
            "confidence": settings["confidence"],
            "trials": trials,
            "draws": settings["bootstrap_samples"],
            "coverage": rate,
            "wilson_low": center - radius,
            "wilson_high": center + radius,
        }


def wilson(hits: int, trials: int, confidence: float) -> tuple[float, float]:
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    rate = hits / trials
    divisor = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / divisor
    radius = z * float(np.sqrt(rate * (1.0 - rate) / trials + z * z / (4.0 * trials**2))) / divisor
    return center - radius, center + radius


def plasmode_coverage(settings: dict[str, Any], differences: Any, tokens: Any) -> Iterator[dict[str, Any]]:
    """Coverage of the paired document bootstrap on the real per-document (ΔL_i, n_i) of one GPU run.

    The 62 measured documents are the population, so the truth is ΣΔL/Σn over them. A trial draws n
    documents with replacement, builds the usual CI and checks whether it contains the truth.
    Dependence scenario: only n/m distinct documents are drawn and each appears m times (perfectly
    correlated clusters), while the CI still treats the n entries as independent.
    """
    diff = np.asarray(differences, dtype=np.float64)
    tok = np.asarray(tokens, dtype=np.float64)
    truth = float(diff.sum() / tok.sum())
    rng = np.random.default_rng(settings["bootstrap_seed"])
    trials = settings["coverage_trials"]
    estimator = BootstrapUQ(settings["coverage_bootstrap_samples"], settings["confidence"], settings["bootstrap_seed"])
    scenarios = [("independent", n, 1) for n in settings["coverage_sizes"]]
    scenarios += [("clustered", max(settings["coverage_sizes"]), m) for m in settings["coverage_cluster_sizes"]]
    for scenario, n, m in scenarios:
        hits, widths = 0, []
        for _ in range(trials):
            picked = np.repeat(rng.integers(0, diff.size, size=-(-n // m)), m)[:n]
            _, low, high = estimator.ratio_interval(diff[picked], tok[picked], rng)
            hits += int(low <= truth <= high)
            widths.append(high - low)
        low, high = wilson(hits, trials, settings["confidence"])
        yield {"scenario": scenario, "documents": n, "cluster_size": m, "confidence": settings["confidence"],
               "trials": trials, "draws": settings["coverage_bootstrap_samples"], "coverage": hits / trials,
               "wilson_low": low, "wilson_high": high, "median_ci_width": float(np.median(widths)), "truth": truth}
