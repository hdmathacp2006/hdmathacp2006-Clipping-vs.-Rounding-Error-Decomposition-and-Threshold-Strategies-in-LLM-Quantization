"""Controlled clipping/rounding experiments with a common FP32 evaluator."""

from __future__ import annotations

import hashlib
import struct
from time import perf_counter

import numpy as np

from src.evaluator import ModelEvaluator, QwenModel, ReferenceCache
from src.experiments import EvaluationStage, interval
from src.model_comparisons import documents, paired_row
from src.ops import is_torch_tensor
from src.quantize import qmax_for_bits, quantize_groupwise
from src.strategy import ThresholdRequest
from src.tv2_aciq import AciqLaplace

FP32 = "fp32_reference"
CLIP = "aciq_clip_only"
ROUND = "aciq_round_only"
BOTH = "aciq_clip_round"
P100 = "group128_p100"
CALIBRATED = "group128_calibrated"
ARMS = (FP32, CLIP, ROUND, BOTH, P100, CALIBRATED)


def aciq_arm(values, grid: tuple[int, float], arm: str):
    """Apply clipping, unbounded rounding, or their composition to the same grid."""
    if arm not in {CLIP, ROUND, BOTH}:
        raise ValueError(f"Unknown intervention: {arm}")
    bits, threshold = grid
    if threshold < 0 or not np.isfinite(threshold):
        raise ValueError("Invalid clipping threshold")
    qmax = qmax_for_bits(bits)
    if is_torch_tensor(values):
        import torch

        x = values.to(torch.float64)
        rounded = torch.round
        clipped = x.clamp(-threshold, threshold)
    else:
        x = np.asarray(values, dtype=np.float64)
        rounded = np.rint
        clipped = np.clip(x, -threshold, threshold)
    if arm == CLIP:
        return clipped
    if threshold == 0:
        return x if arm == ROUND else clipped
    step = threshold / qmax
    return rounded((x if arm == ROUND else clipped) / step) * step


def window_digest(windows) -> str:
    sha = hashlib.sha256()
    for window in windows:
        tokens = window.token_ids
        sha.update(struct.pack("<4Q", window.doc_index, window.window_index, window.scored_start, len(tokens)))
        sha.update(struct.pack(f"<{len(tokens)}I", *tokens))
    return sha.hexdigest()


def restore_parameters(pairs) -> None:
    for (_, parameter), original in pairs:
        parameter.copy_(original)


def change_weights(named, arm: str, design: dict) -> dict:
    """Install one arm from the baseline, recording weight error before scoring."""
    settings = design["quant"]
    count, squared, clip, rounding, cross = 0, 0.0, 0.0, 0.0, 0.0
    for name, parameter in named:
        original = parameter.detach().to(dtype=design["float64"])
        if arm in (P100, CALIBRATED):
            q, _ = quantize_groupwise(
                original, design["group_bits"], int(settings["group_size"]),
                percentile=1.0 if arm == P100 else design["percentile"],
            )
            clipped_sse = q.breakdown.sum_clip
            rounded_sse = q.breakdown.sum_round
            cross_sse = q.breakdown.sum_cross
            transformed = q.restored
        else:
            threshold = design["thresholds"][name]
            transformed = aciq_arm(original, (design["bits"], threshold), arm)
            clip_delta = original - original.clamp(-threshold, threshold) if arm != ROUND else 0.0
            if arm == ROUND:
                round_delta = original - transformed
                clipped_sse, cross_sse = 0.0, 0.0
            else:
                round_delta = original - transformed - clip_delta
                clipped_sse = clip_delta.square().sum().item()
                cross_sse = 2.0 * (clip_delta * round_delta).sum().item()
            rounded_sse = round_delta.square().sum().item()
        installed = transformed.to(dtype=parameter.dtype)
        error = original - installed
        count += original.numel()
        squared += error.square().sum().item()
        clip += clipped_sse
        rounding += rounded_sse
        cross += cross_sse
        parameter.copy_(installed)
    return dict(weights=count, mse_total=squared / count, mse_clip=clip / count, mse_round=rounding / count,
                mse_cross=cross / count, fp32_install_residual=(squared - clip - rounding - cross) / count)


def run_arms(config, assets_root, args: dict) -> dict:
    import torch

    started = perf_counter()
    windows = EvaluationStage(config, assets_root, assets_root).load_eval_windows(args["pilot"])
    common_hash = window_digest(windows)
    settings = config["evaluation"]
    qwen = QwenModel(assets_root / "model")
    evaluator = ModelEvaluator(qwen, windows, ReferenceCache(), settings["logits_positions_per_window"])
    parameters = dict(qwen.model.named_parameters())
    named = [(name, parameters[name]) for name in config.target_tensor_names()]
    quant = config["quantization"]
    analysis = config["intervention"]
    strategy = AciqLaplace(quant["aciq_iterations"])
    design = dict(analysis, quant=quant, percentile=args["percentile"], float64=torch.float64)
    with torch.inference_mode():
        originals = [parameter.detach().clone() for _, parameter in named]
        design["thresholds"] = {
            name: strategy.select(ThresholdRequest(parameter, analysis["bits"])) for name, parameter in named
        }
        setup_seconds = perf_counter() - started
        evaluation, weight_errors = {}, {}
        for arm in ARMS:
            restore_parameters(zip(named, originals, strict=True))
            if arm != FP32:
                weight_errors[arm] = change_weights(named, arm, design)
            result = evaluator.evaluate(reference=arm == FP32, label=arm, batch_size=settings["batch_size"])
            result["windows_sha256"] = common_hash
            evaluation[arm] = result
        restore_parameters(zip(named, originals, strict=True))
        if not all(torch.equal(original, parameter) for (_, parameter), original in zip(named, originals, strict=True)):
            raise ValueError("Baseline restoration changed model weights")
        repeated = evaluator.evaluate(reference=False, label="fp32_repeat", batch_size=settings["batch_size"])
        baseline = documents(evaluation[FP32])
        repeat = documents(repeated)
        if repeat.keys() != baseline.keys() or any(repeat[k]["tokens"] != b["tokens"] for k, b in baseline.items()):
            raise ValueError("Repeated FP32 scored different documents")
        drift = max(abs(repeat[k]["nll"] - b["nll"]) / b["tokens"] for k, b in baseline.items())
        if drift > analysis["scoring_atol"]:
            raise ValueError(f"FP32 round-trip drift {drift} exceeds tolerance")
    return dict(evaluation=evaluation, weight_errors=weight_errors, fp32_repeat_drift=drift,
                setup_seconds=setup_seconds, elapsed_seconds=perf_counter() - started)


def analyze_arms(run: dict, settings: dict) -> list[dict]:
    """Compute paired treatment effects and the clipping-by-rounding interaction."""
    evaluation = run["evaluation"]
    if set(evaluation) != set(ARMS):
        raise ValueError("Intervention snapshot is missing an arm")
    if len({row["windows_sha256"] for row in evaluation.values()}) != 1:
        raise ValueError("Intervention arms scored different windows")
    comparisons = [(FP32, arm) for arm in ARMS[1:]] + [(P100, CALIBRATED)]
    rows = []
    for first, second in comparisons:
        row = paired_row((run, first), (run, second), settings)
        strength = run["weight_errors"][second]["mse_total"]
        ratio = row["delta_nll_per_token"] / strength if first == FP32 and strength > 0 else ""
        rows.append(dict(row, effect=f"{second} - {first}", nll_per_weight_mse=ratio))

    by_arm = {arm: documents(evaluation[arm]) for arm in (FP32, CLIP, ROUND, BOTH)}
    doc_ids = sorted(by_arm[FP32])
    tokens = [by_arm[FP32][key]["tokens"] for key in doc_ids]
    interaction = [
        by_arm[BOTH][key]["nll"] - by_arm[CLIP][key]["nll"] - by_arm[ROUND][key]["nll"] + by_arm[FP32][key]["nll"]
        for key in doc_ids
    ]
    delta, low, high = interval(
        interaction, tokens, settings, np.random.default_rng(settings["bootstrap_seed"])
    )
    rows.append(dict(rows[0], first="", second="", effect="clipping_x_rounding",
                     delta_nll_per_token=delta, ci_low=low, ci_high=high, nll_per_weight_mse=""))
    return rows
