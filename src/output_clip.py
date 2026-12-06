"""Weight-only clipping calibrated by linear-layer output reconstruction."""
from __future__ import annotations

import hashlib
import random
import struct
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from src.checkpoint import Checkpoint, load_wikitext_articles
from src.evaluator import QwenModel
from src.io import sha256_file
from src.quantize import ErrorBreakdown, quantize_tensor
from src.strategies import ClipWeightedHistogramMse, ThresholdRequest

METHODS = ("histogram", "weight_sse", "output_sse")


@dataclass(frozen=True)
class OutputErrors:
    clip: float
    rounding: float
    cross: float
    overall: float

    def as_row(self):
        return {
            "sse_clip_y": self.clip,
            "sse_round_y": self.rounding,
            "sse_cross_y": self.cross,
            "sse_overall_y": self.overall,
        }


@dataclass(frozen=True)
class Candidate:
    threshold: float
    percentile: float | None
    weight: ErrorBreakdown
    output: OutputErrors

    def as_row(self):
        return dict(threshold=self.threshold, percentile=self.percentile,
                    sse_clip=self.weight.sum_clip, sse_round=self.weight.sum_round,
                    sse_cross=self.weight.sum_cross, sse_overall=self.weight.sum_total,
                    **self.output.as_row())


def project_errors(inputs, clipping, rounding):
    """Return output SSE components under an unquantized calibration input matrix."""
    a, b = inputs @ clipping.T, inputs @ rounding.T
    return OutputErrors(float((a*a).sum()), float((b*b).sum()), float(2*(a*b).sum()),
                        float(((a+b)**2).sum()))


def measure_candidate(weight, inputs, spec):
    bits, threshold, percentile = spec
    quantized = quantize_tensor(weight, bits, threshold)
    if isinstance(weight, np.ndarray):
        clipped = np.clip(weight, -threshold, threshold)
    else:
        clipped = weight.clamp(-threshold, threshold)
    errors = project_errors(inputs, weight-clipped, clipped-quantized.restored)
    return Candidate(threshold, percentile, quantized.breakdown, errors)


def select_candidates(candidates, histogram_threshold):
    """Choose each rule from the same candidates, breaking ties by smaller threshold."""
    return {
        "histogram": next(x for x in candidates if x.threshold == histogram_threshold),
        "weight_sse": min(candidates, key=lambda x: (x.weight.sum_total, x.threshold)),
        "output_sse": min(candidates, key=lambda x: (x.output.overall, x.threshold)),
    }


def calibration_inputs(config, model, parquet):
    from transformers import AutoTokenizer

    design = config["output_clip"]
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    articles = load_wikitext_articles(parquet, config["dataset"]["article_heading"])
    rng = random.Random(config["seed"])
    indices = list(range(len(articles)))
    rng.shuffle(indices)
    windows = []
    for index in indices:
        tokens = tokenizer.encode(articles[index], add_special_tokens=False,
                                  truncation=True, max_length=design["context"])
        if len(tokens) >= design["context"]:
            windows.append((index, tokens))
        if len(windows) == design["calibration_articles"]:
            break
    if len(windows) != design["calibration_articles"]:
        raise ValueError("Insufficient full calibration windows")
    return windows


def collect_activations(config, model, windows):
    import torch

    targets = [name.removesuffix(".weight") for name in config.target_tensor_names()]
    samples = {target: [] for target in targets}
    tokens_per_article = config["output_clip"]["tokens_per_article"]

    def capture(target):
        def collect(_module, args):
            inputs = args[0].detach().reshape(-1, args[0].shape[-1])
            positions = torch.linspace(0, inputs.shape[0]-1, tokens_per_article,
                                       device=inputs.device).round().long()
            samples[target].append(inputs.index_select(0, positions))
        return collect

    if not 0 < tokens_per_article <= config["output_clip"]["context"]:
        raise ValueError("Invalid number of sampled positions per calibration window")
    with ExitStack() as hooks, torch.inference_mode():
        for target in targets:
            hook = model.model.get_submodule(target).register_forward_pre_hook(capture(target))
            hooks.callback(hook.remove)
        for _, ids in windows:
            tokens = torch.tensor([ids], dtype=torch.long, device=model.device)
            model.model(input_ids=tokens, use_cache=False)
    if any(len(batches) != len(windows) for batches in samples.values()):
        raise ValueError("A target linear layer did not receive all calibration windows")
    return {f"{name}.weight": torch.cat(batches) for name, batches in samples.items()}


def calibrate(config, assets: Path, parquet: Path):
    import torch

    start = perf_counter()
    model_path = assets / "model"
    windows = calibration_inputs(config, model_path, parquet)
    model = QwenModel(model_path)
    activations = collect_activations(config, model, windows)
    del model

    digest = hashlib.sha256()
    for index, ids in windows:
        digest.update(struct.pack(f"<{len(ids)+2}I", index, len(ids), *ids))
    metadata = dict(file=config["output_clip"]["calibration_file"], sha256=sha256_file(parquet),
                    windows_sha256=digest.hexdigest(), article_ids=[index for index, _ in windows],
                    tokens=sum(len(ids) for _, ids in windows),
                    projected_tokens=len(windows)*config["output_clip"]["tokens_per_article"])
    bits = config["output_clip"]["bits"]
    q = config["quantization"]
    histogram = ClipWeightedHistogramMse(q["histogram_bins"], q["clip_weight"])
    quantiles = torch.tensor(sorted(set(q["percentiles"] + config["a3"]["refinement_percentiles"])),
                             dtype=torch.float64, device="cuda:0")
    totals = {method: ErrorBreakdown.empty() for method in METHODS}
    thresholds = {method: {} for method in METHODS}
    curve = []
    names = config.target_tensor_names()
    with torch.inference_mode():
        for count, (name, raw) in enumerate(Checkpoint(model_path).iter_tensors(names, "cuda:0"), 1):
            weight = raw.to(torch.float64)
            x = activations.pop(name).to(torch.float64)
            base = histogram.select(ThresholdRequest(weight, bits, chunk_elements=q["chunk_elements"]))
            edges = torch.quantile(weight.abs().ravel(), quantiles).tolist()
            grid = {threshold: percentile for percentile, threshold in zip(quantiles.tolist(), edges)}
            grid.setdefault(base, None)
            candidates = [measure_candidate(weight, x, (bits, threshold, percentile))
                          for threshold, percentile in sorted(grid.items())]
            chosen = select_candidates(candidates, base)
            for candidate in candidates:
                selected = [method for method, best in chosen.items() if best.threshold == candidate.threshold]
                curve.append(dict(tensor=name, bits=bits, n=weight.numel(), output_elements=x.shape[0]*weight.shape[0],
                                  selected=",".join(selected), **candidate.as_row()))
            for method, candidate in chosen.items():
                thresholds[method][name] = candidate.threshold
                totals[method] += candidate.weight
            if count == 1 or count % 28 == 0 or count == len(names):
                print(f"Calibrated {count}/{len(names)} weight matrices", flush=True)
    summary = {
        f"{method}_int{bits}": dict(bits=bits, method=method, thresholds=thresholds[method],
                                   **totals[method].to_row()) for method in METHODS
    }
    return summary, curve, metadata | {"elapsed_s": perf_counter()-start}
