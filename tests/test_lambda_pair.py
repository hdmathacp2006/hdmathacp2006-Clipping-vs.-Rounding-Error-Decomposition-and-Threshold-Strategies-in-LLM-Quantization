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
