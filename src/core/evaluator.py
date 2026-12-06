"""Deterministic FP32 causal-LM evaluation, reference logit cache, and PPL metrics."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from src.core.io import print_progress


@dataclass(frozen=True, slots=True)
class TokenWindow:
    """Single sliding-window evaluation slice belonging to one WikiText-2 article.

    Attributes:
        doc_index: Parent document index used for paired document-level bootstrap.
        window_index: Global window index.
        token_ids: Tuple of integer token IDs for the context window.
        scored_start: First position index (``>= 1``) scored for NLL to prevent overlap.
    """

    doc_index: int
    window_index: int
    token_ids: tuple[int, ...]
    scored_start: int

    doc_start: int = 0

    def scored_positions(self) -> tuple[int, ...]:
        """Return all token indices scored within this window.

        Returns:
            Tuple of integer token positions ``range(scored_start, len(token_ids))``.
        """
        return tuple(range(self.scored_start, len(self.token_ids)))


def build_windows(
    doc_tokens: Sequence[Sequence[int]],
    context: int,
    stride: int,
) -> tuple[TokenWindow, ...]:
    """Partition tokenized articles into non-overlapping-score sliding windows.

    Args:
        doc_tokens: Sequence of token-ID sequences, one per document.
        context: Maximum context length per window.
        stride: Step size between consecutive windows.

    Returns:
        Tuple of ``TokenWindow`` instances covering every token at most once.
    """
    if not 1 <= stride < context:
        raise ValueError('Require 1 <= stride < context for complete causal scoring')
    windows: list[TokenWindow] = []
    win_idx = 0
    for doc_idx, tokens in enumerate(doc_tokens):
        n = len(tokens)
        if n < 2:
            continue
        prev_end = 0
        for begin in range(0, n, stride):
            end = min(begin + context, n)
            scored_start = max(1, prev_end - begin)
            if end - begin > scored_start:
                windows.append(
                    TokenWindow(
                        doc_index=doc_idx,
                        doc_start=begin,
                        window_index=win_idx,
                        token_ids=tuple(int(t) for t in tokens[begin:end]),
                        scored_start=scored_start,
                    )
                )
                win_idx += 1
            prev_end = end
            if end == n:
                break
    return tuple(windows)


def verify_no_duplicate_scored_tokens(
    windows: Sequence[TokenWindow],
    doc_lengths: Sequence[int],
) -> None:
    """Assert that sliding windows never score the same document token twice.

    Args:
        windows: Sequence of ``TokenWindow`` objects.
        doc_lengths: Total token length of each source document.

    Raises:
        ValueError: If scored token counts exceed ``doc_length - 1`` or overlap.
    """
    next_position = [1] * len(doc_lengths)
    for w in windows:
        if not 0 <= w.doc_index < len(doc_lengths) or not 1 <= w.scored_start < len(w.token_ids):
            raise ValueError("Invalid scoring window")
        first = w.doc_start + w.scored_start
        if first != next_position[w.doc_index]:
            raise ValueError("Duplicate token scoring or gap in document windows")
        next_position[w.doc_index] = w.doc_start + len(w.token_ids)
    if next_position != [max(1, n) for n in doc_lengths]:
        raise ValueError("Missing or excess scored tokens")



@runtime_checkable
class LogitsModel(Protocol):
    """Minimal protocol abstracting a causal LM for deterministic evaluation."""

    def forward(self, token_ids: Sequence[int]) -> np.ndarray:
        """Compute float32 next-token logits of shape ``(seq_len, vocab_size)``."""
        ...

    def synchronize(self) -> None:
        """Synchronize asynchronous device kernels before timing measurements."""
        ...


class QwenModel:
    """PyTorch FP32 wrapper around ``Qwen3ForCausalLM`` with ``TF32=False``."""

    def __init__(self, model_dir: str | Path, device: str = "cuda:0") -> None:
        """Load ``Qwen3ForCausalLM`` locally in strict FP32 eager attention mode.

        Args:
            model_dir: Local directory containing Qwen3 weights and config.
            device: Target PyTorch device string.
        """
        import torch
        from transformers import AutoModelForCausalLM

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=torch.float32,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to(device)
        self.model.eval()

    def inference_seconds(self, windows, settings):
        import torch

        selected = windows[:int(settings["timing_windows"])]
        inputs = [torch.tensor([w.token_ids], dtype=torch.long, device=self.device) for w in selected]
        if not inputs:
            raise ValueError("Cannot time inference on empty windows")
        samples = []
        with torch.inference_mode():
            for repeat in range(settings["warmup"] + settings["timing_repeats"]):
                self.synchronize()
                start = time.perf_counter()
                for token_ids in inputs:
                    self.model(input_ids=token_ids, use_cache=False)
                self.synchronize()
                if repeat >= settings["warmup"]:
                    samples.append(time.perf_counter() - start)
        return {"windows": len(inputs), "batch_size": 1, "seconds": samples}

    def forward(self, token_ids: Sequence[int]) -> np.ndarray:
        """Run a single no-grad forward pass and return float32 logits.

        Args:
            token_ids: Sequence of integer token IDs.

        Returns:
            2D ``float32`` NumPy array of shape ``(len(token_ids), vocab_size)``.
        """
        import torch

        input_ids = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, use_cache=False).logits[0]
        return logits.detach().to(dtype=torch.float32).cpu().numpy()

    def score_batch(
        self,
        windows: Sequence[TokenWindow],
        logits_positions: int,
    ) -> list[tuple[float, np.ndarray]]:
        """Score a batch of equal-length ``TokenWindow`` slices on GPU in one forward pass.

        Maximizes A100-80GB compute/bandwidth utilization in strict FP32 (``TF32=False``)
        while computing exact float64 NLL sums on-device.

        Args:
            windows: Non-empty sequence of ``TokenWindow`` objects with identical length.
            logits_positions: Trailing scored positions to retain for ``logits_l2``.

        Returns:
            List of ``(nll_sum_f64, sample_slice_f32)`` tuples aligned with ``windows``.
        """
        import torch
        import torch.nn.functional as F

        batch_ids = torch.tensor(
            [list(w.token_ids) for w in windows], dtype=torch.long, device=self.device
        )
        with torch.no_grad():
            logits = self.model(input_ids=batch_ids, use_cache=False).logits
            outputs: list[tuple[float, np.ndarray]] = []
            for row_idx, w in enumerate(windows):
                pred_slice = logits[row_idx, w.scored_start - 1 : -1].to(dtype=torch.float32)
                targets = batch_ids[row_idx, w.scored_start :]
                nll = float(
                    F.cross_entropy(pred_slice, targets, reduction="none")
                    .to(dtype=torch.float64)
                    .sum()
                    .item()
                )
                sample = pred_slice[-logits_positions:].detach().cpu().numpy()
                outputs.append((nll, sample))
        return outputs

    def synchronize(self) -> None:
        """Synchronize CUDA stream when running on GPU."""
        import torch

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()


class ReferenceCache:
    """In-memory or disk-backed cache storing FP32 reference logits per window."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        """Initialize the reference logit cache.

        Args:
            cache_dir: Optional directory for persisting ``.npy`` logit slices.
        """
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.memory: dict[int, np.ndarray] = {}
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def put(self, window_index: int, logits_slice: np.ndarray) -> None:
        """Store float32 reference logits for ``window_index``.

        Args:
            window_index: Window identifier.
            logits_slice: Float32 logit slice.
        """
        arr = np.asarray(logits_slice, dtype=np.float32)
        self.memory[window_index] = arr
        if self.cache_dir is not None:
            np.save(self.cache_dir / f"win_{window_index:05d}.npy", arr)

    def get(self, window_index: int) -> np.ndarray:
        """Retrieve float32 reference logits for ``window_index``.

        Args:
            window_index: Window identifier.

        Returns:
            Cached float32 NumPy array.
        """
        if window_index in self.memory:
            return self.memory[window_index]
        if self.cache_dir is not None:
            path = self.cache_dir / f"win_{window_index:05d}.npy"
            if path.exists():
                arr = np.load(path)
                self.memory[window_index] = arr
                return arr
        raise KeyError(f"Missing reference logits for window {window_index}.")


def log_softmax_nll(logits: np.ndarray, targets: Sequence[int]) -> float:
    """Compute exact float64 sum of negative log-likelihoods for target tokens.

    Args:
        logits: 2D array of shape ``(T, vocab_size)``.
        targets: Target token IDs of length ``T``.

    Returns:
        Sum of float64 negative log-likelihoods over the ``T`` positions.
    """
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x, axis=-1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1))
    rows = np.arange(len(targets))
    target_logits = shifted[rows, np.asarray(targets, dtype=np.int64)]
    return float(np.sum(log_sum_exp - target_logits, dtype=np.float64))


def group_windows_by_length(
    windows: Sequence[TokenWindow],
    batch_size: int,
) -> list[list[TokenWindow]]:
    """Group equal-length windows into micro-batches of size at most ``batch_size``.

    Args:
        windows: Sequence of ``TokenWindow`` objects.
        batch_size: Maximum number of windows per micro-batch.

    Returns:
        List of equal-length window batches ordered longest-first.
    """
    by_len: dict[int, list[TokenWindow]] = {}
    for w in windows:
        by_len.setdefault(len(w.token_ids), []).append(w)
    batches: list[list[TokenWindow]] = []
    for length in sorted(by_len, reverse=True):
        group = by_len[length]
        for i in range(0, len(group), batch_size):
            batches.append(group[i : i + batch_size])
    return batches


class ModelEvaluator:
    """Evaluate a ``LogitsModel`` over ``TokenWindow`` slices with exact FP64 NLL."""

    def __init__(
        self,
        model: LogitsModel,
        windows: Sequence[TokenWindow],
        cache: ReferenceCache,
        logits_positions_per_window: int = 1,
    ) -> None:
        """Initialize the model evaluator.

        Args:
            model: Model implementing ``LogitsModel``.
            windows: Evaluation windows.
            cache: ``ReferenceCache`` owned by or shared with this evaluator.
            logits_positions_per_window: Number of scored positions per window used
                to compute ``logits_l2`` and ``logits_relative_l2``.
        """
        self.model = model
        self.windows = tuple(windows)
        self.cache = cache
        self.logits_positions = int(logits_positions_per_window)

    def score_single_window(self, window: TokenWindow) -> tuple[float, np.ndarray]:
        """Score one window via ``self.model.forward`` when batching is unavailable.

        Args:
            window: Target ``TokenWindow``.

        Returns:
            Tuple ``(nll_sum_f64, sample_slice_f32)``.
        """
        logits = self.model.forward(window.token_ids)
        pred_slice = logits[window.scored_start - 1 : -1]
        targets = window.token_ids[window.scored_start :]
        nll = log_softmax_nll(pred_slice, targets)
        return nll, pred_slice[-self.logits_positions :]

    def record_window_sample(
        self,
        window: TokenWindow,
        sample_slice: np.ndarray,
        reference: bool,
    ) -> tuple[float, float]:
        """Store reference logits or return squared L2 error against cached FP32 logits.

        Args:
            window: Evaluated ``TokenWindow``.
            sample_slice: Float32 logit slice from current model.
            reference: Whether the current run is the FP32 reference pass.

        Returns:
            Tuple ``(sq_err, sq_ref)`` for float64 L2 accumulation.
        """
        if reference:
            self.cache.put(window.window_index, sample_slice)
            return 0.0, 0.0
        ref = self.cache.get(window.window_index).astype(np.float64)
        diff = sample_slice.astype(np.float64) - ref
        return float(np.sum(diff * diff, dtype=np.float64)), float(np.sum(ref * ref, dtype=np.float64))

    def evaluate(
        self,
        reference: bool = False,
        label: str = "eval",
        batch_size: int = 8,
    ) -> dict[str, Any]:
        """Run evaluation across all windows and compute PPL and logit L2 error.

        Args:
            reference: If ``True``, populate ``self.cache`` with FP32 reference logits.
            label: Short display label for live progress bar output.
            batch_size: GPU micro-batch size for equal-length windows.

        Returns:
            Dictionary containing ``ppl``, ``total_nll``, ``total_tokens``,
            ``logits_l2``, ``logits_relative_l2``, ``elapsed_s``, and ``doc_stats``.
        """
        self.model.synchronize()
        t0 = time.perf_counter()
        last_print = t0
        doc_nll: dict[int, float] = {}
        doc_tok: dict[int, int] = {}
        sq_err_sum, sq_ref_sum, done = 0.0, 0.0, 0
        total_win = len(self.windows)

        use_batch = hasattr(self.model, "score_batch") and batch_size > 1
        batches = group_windows_by_length(self.windows, batch_size) if use_batch else [[w] for w in self.windows]

        for batch in batches:
            scored = (
                self.model.score_batch(batch, self.logits_positions)
                if use_batch
                else [self.score_single_window(batch[0])]
            )
            for w, (nll, sample_slice) in zip(batch, scored, strict=True):
                doc_nll[w.doc_index] = doc_nll.get(w.doc_index, 0.0) + nll
                doc_tok[w.doc_index] = doc_tok.get(w.doc_index, 0) + (len(w.token_ids) - w.scored_start)
                d_err, d_ref = self.record_window_sample(w, sample_slice, reference)
                sq_err_sum += d_err
                sq_ref_sum += d_ref
            done += len(batch)
            now = time.perf_counter()
            if total_win >= 16 and (done == len(batch) or done == total_win or now - last_print >= 5.0):
                dt = max(now - t0, 1e-6)
                rate = done / dt
                print_progress(done, total_win, label, f"{dt:.1f}s | {rate:.1f} win/s | ETA {(total_win - done) / rate:.0f}s")
                last_print = now

        self.model.synchronize()
        elapsed_s = time.perf_counter() - t0
        total_nll = float(sum(doc_nll.values()))
        total_tokens = int(sum(doc_tok.values()))
        ppl = math.exp(total_nll / total_tokens) if total_tokens > 0 else math.nan
        logits_l2 = 0.0 if reference else math.sqrt(sq_err_sum)
        logits_rel = 0.0 if (reference or sq_ref_sum <= 0.0) else math.sqrt(sq_err_sum / sq_ref_sum)
        doc_stats = [{"doc_index": d, "nll": doc_nll[d], "tokens": doc_tok[d]} for d in sorted(doc_nll)]
        return {
            "ppl": ppl,
            "total_nll": total_nll,
            "total_tokens": total_tokens,
            "logits_l2": logits_l2,
            "logits_relative_l2": logits_rel,
            "elapsed_s": elapsed_s,
            "doc_stats": doc_stats,
        }
