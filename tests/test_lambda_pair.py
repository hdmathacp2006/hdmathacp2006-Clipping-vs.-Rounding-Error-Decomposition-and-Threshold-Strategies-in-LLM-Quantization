from pathlib import Path
import numpy as np
import pytest

from scripts.analyze_pair import compare
from src.evaluator import log_softmax_nll
from src.tv3_studies import interval


def test_uniform_logits_have_hand_calculated_nll():
    assert log_softmax_nll(np.zeros((2, 4)), [1, 2]) == pytest.approx(2 * np.log(4))


def test_ratio_uses_token_weighted_paired_document_sums():
    mean, low, high = interval([1, 3], [10, 30], {"bootstrap_samples": 100, "confidence": .95},
                               np.random.default_rng(23))
    assert (mean, low, high) == pytest.approx((.1, .1, .1))


def test_pair_rejects_different_model_environment():
    with pytest.raises(ValueError, match="base_fingerprint"):
        compare([dict(weight=1, base_fingerprint="a"), dict(weight=5, base_fingerprint="b")], {})

def test_complete_pair_keeps_document_pairing_when_order_changes():
    def run(weight):
        rows = [dict(doc_index=1, tokens=1, nll=1.0), dict(doc_index=2, tokens=3, nll=3.0)]
        measured = [dict(d, nll=d["nll"] + (weight == 5) * d["tokens"] * .125) for d in rows]
        return dict(base_fingerprint="cfg", source_sha256="src", run_id="test", assets={}, gpu="test",
                    cuda="", packages={}, bins=128, bits=4, pilot=False, launcher_sha256="launch",
                    checkout_commit=None, weight=weight, evaluation={
                        "fp32_reference": dict(doc_stats=rows, windows_sha256="same"),
                        "clip_weighted_hist_int4": dict(doc_stats=measured[::-1] if weight == 5 else measured)})
    result = compare([run(1), run(5)], dict(bootstrap_samples=100, confidence=.95, bootstrap_seed=23))
    assert (result["delta_nll_per_token"], result["ci_low"], result["ci_high"]) == (.125, .125, .125)
