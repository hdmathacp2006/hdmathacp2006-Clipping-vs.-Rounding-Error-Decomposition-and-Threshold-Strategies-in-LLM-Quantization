"""Unit tests for deterministic sliding-window evaluation and paired bootstrap UQ."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.evaluator import (
    ModelEvaluator,
    ReferenceCache,
    TokenWindow,
    WindowBuilder,
    build_windows,
    verify_no_duplicate_scored_tokens,
)
from src.uncertainty import paired_document_bootstrap, token_iid_bootstrap


class FixedLogitsModel:
    """Deterministic stub implementing ``LogitsModel`` for unit testing."""

    def __init__(self, vocab_size: int = 16, noise: float = 0.0) -> None:
        """Initialize the stub model.

        Args:
            vocab_size: Synthetic vocabulary size.
            noise: Constant logit perturbation applied to simulate quantization error.
        """
        self.vocab_size = vocab_size
        self.noise = float(noise)

    def forward(self, token_ids: tuple[int, ...]) -> np.ndarray:
        """Return deterministic logits depending only on token IDs and ``self.noise``."""
        seq_len = len(token_ids)
        logits = np.zeros((seq_len, self.vocab_size), dtype=np.float32)
        for idx, tok in enumerate(token_ids):
            target = (tok + 1) % self.vocab_size
            logits[idx, target] = 2.0 + self.noise
        return logits

    def synchronize(self) -> None:
        """No-op synchronization for CPU stub."""


def test_sliding_windows_cover_every_token_once() -> None:
    """Verify sliding-window construction never double-scores tokens."""
    docs = [list(range(10)), list(range(25))]
    windows = build_windows(docs, context=8, stride=4)
    verify_no_duplicate_scored_tokens(windows, [len(d) for d in docs])

    # Fault injection: duplicating a window must raise ValueError.
    bad = list(windows) + [
        TokenWindow(doc_index=0, window_index=99, token_ids=windows[0].token_ids, scored_start=1)
    ]
    with pytest.raises(ValueError, match="Duplicate token scoring"):
        verify_no_duplicate_scored_tokens(bad, [len(d) for d in docs])


def test_model_evaluator_ppl_and_logits_l2() -> None:
    """Verify exact zero logit error for FP32 reference and positive error under perturbation."""
    docs = [[i % 16 for i in range(18)], [(i * 3) % 16 for i in range(20)]]
    windows = build_windows(docs, context=10, stride=5)
    cache = ReferenceCache()

    ref_eval = ModelEvaluator(FixedLogitsModel(16, noise=0.0), windows, cache).evaluate(
        reference=True
    )
    q_eval = ModelEvaluator(FixedLogitsModel(16, noise=-0.4), windows, cache).evaluate(
        reference=False
    )
    assert ref_eval["logits_l2"] == 0.0
    assert q_eval["logits_l2"] > 0.0
    assert q_eval["logits_relative_l2"] > 0.0
    assert ref_eval["logits_kl"] == 0.0 and q_eval["logits_kl"] > 0.0
    assert q_eval["logits_positions"] == len(windows)
    assert math.isfinite(ref_eval["ppl"]) and math.isfinite(q_eval["ppl"])


def test_kl_divergence_matches_hand_value_and_ignores_logit_shift() -> None:
    from src.evaluator import kl_divergence

    ref = np.log(np.array([[0.5, 0.25, 0.25]]))
    q = np.log(np.array([[0.25, 0.5, 0.25]]))
    assert kl_divergence(ref, q) == pytest.approx(0.25 * math.log(2))  # 0.5 ln2 - 0.25 ln2
    assert kl_divergence(ref, ref + 7.0) == pytest.approx(0.0, abs=1e-15)


def test_paired_bootstrap_vs_token_iid_width() -> None:
    """Verify paired document bootstrap is deterministic and wider than naive token i.i.d."""
    rng = np.random.default_rng(123)
    n_docs, block = 32, 32
    shared = rng.uniform(-0.3, 0.3, size=n_docs)
    delta = rng.uniform(-0.15, 0.15, size=n_docs) + 0.1
    tok = np.full(n_docs, block, dtype=np.int64)
    doc_ref = (2.0 + shared) * tok
    doc_q = (2.0 + shared + delta) * tok

    ci1 = paired_document_bootstrap(doc_ref, doc_q, tok, n_bootstrap=400, confidence=0.95, seed=7)
    ci2 = paired_document_bootstrap(doc_ref, doc_q, tok, n_bootstrap=400, confidence=0.95, seed=7)
    assert ci1 == ci2

    tok_ref = np.repeat(2.0 + shared, block)
    tok_q = np.repeat(2.0 + shared + delta, block)
    ci_tok = token_iid_bootstrap(tok_ref, tok_q, n_bootstrap=400, confidence=0.95, seed=7)
    assert ci_tok.width < ci1.width


def test_window_builder_rejects_invalid_stride_and_groups_by_length() -> None:
    """Verify WindowBuilder enforces 1 <= stride < context and groups equal-length slices."""
    with pytest.raises(ValueError, match="stride"):
        WindowBuilder(context=8, stride=8)
    builder = WindowBuilder(context=8, stride=4)
    windows = builder.build([list(range(10)), list(range(6))])
    batches = builder.group_by_length(windows, batch_size=2)
    assert sum(len(b) for b in batches) == len(windows)
    for batch in batches:
        assert len({len(w.token_ids) for w in batch}) == 1
