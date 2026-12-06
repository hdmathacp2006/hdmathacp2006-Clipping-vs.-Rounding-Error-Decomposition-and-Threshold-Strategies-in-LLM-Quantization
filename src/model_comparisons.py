"""Paired document-level intervals for verified model-evaluation snapshots."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from src.experiments import interval


def documents(evaluation: dict) -> dict[int, dict]:
    rows = evaluation["doc_stats"]
    by_id = {row["doc_index"]: row for row in rows}
    counts = sum(row["tokens"] for row in rows)
    if not rows or len(by_id) != len(rows) or counts != evaluation["total_tokens"]:
        raise ValueError("Missing, duplicate or incorrectly counted evaluation documents")
    if any(row["tokens"] <= 0 for row in rows):
        raise ValueError("Evaluation document has no scored tokens")
    return by_id


def reference_matches(first: dict, second: dict) -> bool:
    """Qualify comparisons across executions against their common controls."""
    fields = ("assets", "gpu", "cuda", "packages", "pilot")
    if any(first.get(field) != second.get(field) for field in fields):
        return False
    a, b = (run["evaluation"]["fp32_reference"] for run in (first, second))
    if a["windows_sha256"] != b["windows_sha256"]:
        return False
    a_docs, b_docs = documents(a), documents(b)
    return a_docs == b_docs


def paired_row(first: tuple[dict, str], second: tuple[dict, str], settings: dict) -> dict:
    run_a, name_a = first
    run_b, name_b = second
    if run_a is not run_b and not reference_matches(run_a, run_b):
        raise ValueError("Cannot pair different evaluation conditions or FP32 controls")
    reference = run_a["evaluation"]["fp32_reference"]
    reference_docs = documents(reference)
    a, b = (documents(run["evaluation"][name]) for run, name in (first, second))
    if not a.keys() == b.keys() == reference_docs.keys():
        raise ValueError("Cannot pair different document IDs")
    ids = sorted(a)
    if any(not a[i]["tokens"] == b[i]["tokens"] == reference_docs[i]["tokens"] for i in ids):
        raise ValueError("Cannot pair different per-document token counts")
    tokens = [a[i]["tokens"] for i in ids]
    differences = [b[i]["nll"] - a[i]["nll"] for i in ids]
    delta, low, high = interval(differences, tokens, settings, np.random.default_rng(settings["bootstrap_seed"]))
    return dict(first_run=run_a["run_id"], second_run=run_b["run_id"], first=name_a, second=name_b,
                documents=len(ids), tokens=sum(tokens), windows_sha256=reference["windows_sha256"],
                delta_nll_per_token=delta, ci_low=low, ci_high=high,
                confidence=settings["confidence"], draws=settings["bootstrap_samples"])


def matrix_intervals(run: dict, analysis: dict) -> list[dict]:
    methods = sorted(run["evaluation"].keys() - {"fp32_reference"})
    suffixes = ("_int4", "_int8")
    pairs = [("fp32_reference", name) for name in methods]
    for suffix in suffixes:
        pairs.extend(combinations((name for name in methods if name.endswith(suffix)), 2))
    if {"float16_storage", "bfloat16_storage"} <= set(methods):
        pairs.append(("float16_storage", "bfloat16_storage"))
    return [paired_row((run, a), (run, b), analysis) for a, b in pairs]

