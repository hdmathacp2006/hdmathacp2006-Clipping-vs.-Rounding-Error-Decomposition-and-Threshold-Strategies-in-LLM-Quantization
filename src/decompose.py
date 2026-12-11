"""Clip-only and round-only weight variants for measuring each error source on the model.

With ``e_clip = w - clamp(w)`` and ``e_round = clamp(w) - restored`` (the decomposition of
``src.quantize``), the full quantizer applies ``e_clip + e_round``. The two single-source
variants apply exactly one of them:

    clip_only  = clamp(w)                    -> SSE == sum_clip
    round_only = w - clamp(w) + restored     -> SSE == sum_round (zero on clipped weights)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import Config
from src.ops import is_torch_tensor
from src.quantize import ErrorBreakdown, QuantResult, qmax_for_bits, quantize_groupwise
from src.strategies import AciqLaplace, MinMax, ThresholdRequest

KINDS = ("full", "clip_only", "round_only")
# (label, method, group percentile, kinds). MinMax and Group@P100 never clip, so only "full".
SPECS = (
    ("minmax", "minmax", 1.0, ("full",)),
    ("aciq_laplace", "aciq", 1.0, KINDS),
    ("group128_p100", "group", 1.0, ("full",)),
    ("group128_p9975", "group", 0.9975, KINDS),
)


def run_specs(config: Config) -> tuple[tuple[int, ...], tuple]:
    """Bits and specs of the next decompose run: ``config["decompose_run"]`` if present, else ``SPECS``."""
    run = config.data.get("decompose_run")
    if not run:
        return (4, 8), SPECS
    return tuple(run["bits"]), tuple((s[0], s[1], float(s[2]), tuple(s[3])) for s in run["specs"])


def quantize_for_spec(values: Any, bits: int, method: str, percentile: float = 1.0,
                      group_size: int = 128) -> tuple[QuantResult, Any]:
    """Quantize ``values`` and return the result with its clipping bound (scalar or per element)."""
    if method == "group":
        result, scales = quantize_groupwise(values, bits, group_size, percentile=percentile)
        bounds = scales * qmax_for_bits(bits)
        if is_torch_tensor(values):
            bound = bounds.repeat_interleave(group_size)[: values.numel()].reshape(values.shape)
        else:
            import numpy as np

            bound = np.repeat(bounds, group_size)[: values.size].reshape(values.shape)
        return result, bound
    strategy = {"minmax": MinMax(), "aciq": AciqLaplace()}[method]
    result = strategy.quantize(ThresholdRequest(values, bits))
    return result, result.threshold


def source_variants(values: Any, bits: int, method: str, percentile: float = 1.0,
                    group_size: int = 128) -> tuple[dict[str, Any], ErrorBreakdown]:
    """Return ``{"full", "clip_only", "round_only"}`` restored weights and the error breakdown."""
    result, bound = quantize_for_spec(values, bits, method, percentile, group_size)
    clipped = values.clip(-bound, bound)
    return {
        "full": result.restored,
        "clip_only": clipped,
        "round_only": values - clipped + result.restored,
    }, result.breakdown


def analyze_sources(config: Config, stage: str = "full") -> tuple[list[dict], list[dict]]:
    """Replay verified ``decompose`` snapshots: harm per source and paired document-bootstrap CIs.

    ``dnll`` is the per-token NLL increase over FP32; ``k = dnll / MSE``. One set of document
    resamples is shared by every variant, so ratios and differences keep their pairing.
    """
    import numpy as np

    from src.io import read_json, verify_inventory

    analysis = config["analysis"]
    alpha = (1 - analysis["confidence"]) / 2
    harm, contrasts = [], []
    for folder in sorted((config.path("snapshots") / "decompose").glob(f"*/{stage}")):
        verify_inventory(folder, read_json(folder / "manifest.json")["files"])
        run = read_json(folder / "decompose.json")
        results = run["evaluation"]
        ref = results.pop("fp32_reference")
        ref_nll = np.array([d["nll"] for d in ref["doc_stats"]])
        tokens = np.array([d["tokens"] for d in ref["doc_stats"]], dtype=float)
        rng = np.random.default_rng(analysis["bootstrap_seed"])
        draws = rng.integers(0, tokens.size, size=(analysis["bootstrap_samples"], tokens.size))
        boot, point = {}, {}
        for key, score in results.items():
            if [d["tokens"] for d in score["doc_stats"]] != tokens.astype(int).tolist():
                raise ValueError(f"{key}: per-document token counts differ from FP32")
            diff = np.array([d["nll"] for d in score["doc_stats"]]) - ref_nll
            point[key] = diff.sum() / tokens.sum()
            boot[key] = diff[draws].sum(axis=1) / tokens[draws].sum(axis=1)
            low, high = np.quantile(boot[key], [alpha, 1 - alpha])
            harm.append(dict(run_id=run["run_id"], variant=key, method=score["method"], bits=score["bits"],
                             kind=score["kind"], n=score["breakdown"]["n"], ppl=score["ppl"], delta_ppl=score["delta_ppl"],
                             mse=score["mse"], mse_clip=score["breakdown"]["mse_clip"],
                             mse_round=score["breakdown"]["mse_round"], dnll=point[key],
                             dnll_low=low, dnll_high=high, k=point[key] / score["mse"] if score["mse"] else "",
                             percentile=score.get("percentile", ""),
                             logits_relative_l2=score.get("logits_relative_l2", ""), logits_kl=score.get("logits_kl", ""),
                             logits_positions=score.get("logits_positions", "")))

        def contrast(name: str, value, samples) -> None:
            low, high = np.quantile(samples, [alpha, 1 - alpha])
            contrasts.append(dict(run_id=run["run_id"], contrast=name, point=value, low=low, high=high))

        for bits in (4, 8):
            for label in ("aciq_laplace", "group128_p9975"):
                clip, rnd = f"{label}_int{bits}_clip_only", f"{label}_int{bits}_round_only"
                full = f"{label}_int{bits}_full"
                if not {clip, rnd, full} <= set(results):
                    continue
                m_clip, m_round = results[clip]["mse"], results[rnd]["mse"]
                contrast(f"{label} INT{bits}: k_clip/k_round", (point[clip] / m_clip) / (point[rnd] / m_round),
                         (boot[clip] / m_clip) / (boot[rnd] / m_round))
                contrast(f"{label} INT{bits}: dnll(full) - dnll(clip) - dnll(round)",
                         point[full] - point[clip] - point[rnd], boot[full] - boot[clip] - boot[rnd])
            p100 = f"group128_p100_int{bits}_full"
            for key in sorted(results):
                score = results[key]
                if key == p100 or p100 not in results or score["bits"] != bits or score["kind"] != "full" \
                        or not score["method"].startswith("group128_p"):
                    continue
                name = {"group128_p9975": "P99.75"}.get(score["method"], f'P{100 * score["percentile"]:g}')
                contrast(f"Group128 INT{bits}: dnll({name}) - dnll(P100)", point[key] - point[p100],
                         boot[key] - boot[p100])
    return harm, contrasts


def evaluate_sources(config: Config, assets_root: Path, pilot: bool, device: str = "cuda:0") -> dict[str, Any]:
    """Score FP32 and every ``SPECS`` variant on WikiText-2 with in-memory weights."""
    import torch

    from src.checkpoint import Checkpoint
    from src.evaluator import ModelEvaluator, QwenModel, ReferenceCache
    from src.io import print_progress
    from src.matrix import EvaluationStage, no_grad_context

    eval_cfg = config["evaluation"]
    group_size = int(config["quantization"]["group_size"])
    stage = EvaluationStage(config, assets_root, assets_root)
    windows = stage.load_eval_windows(pilot=pilot)
    qwen = QwenModel(assets_root / "model", device=device)
    bit_list, specs = run_specs(config)
    positions = int(config.data.get("decompose_run", {}).get("logits_positions_per_window",
                                                             eval_cfg["logits_positions_per_window"]))
    evaluator = ModelEvaluator(model=qwen, windows=windows, cache=ReferenceCache(cache_dir=None),
                               logits_positions_per_window=positions)
    results: dict[str, Any] = {"fp32_reference": evaluator.evaluate(
        reference=True, label="fp32_ref", batch_size=int(eval_cfg["batch_size"]))}
    names = config.target_tensor_names()
    state = qwen.model.state_dict()
    backup = {name: state[name].detach().clone() for name in names}
    checkpoint = Checkpoint(assets_root / "model")
    jobs = [(bits, spec, kind) for bits in bit_list for spec in specs for kind in spec[3]]
    for index, (bits, (label, method, percentile, _), kind) in enumerate(jobs, start=1):
        key = f"{label}_int{bits}_{kind}"
        sse, total = 0.0, ErrorBreakdown.empty()
        with no_grad_context():
            for name, tensor in checkpoint.iter_tensors(names, device=device):
                values = tensor.to(torch.float64)
                variants, breakdown = source_variants(values, bits, method, percentile, group_size)
                sse += float(((variants[kind] - values) ** 2).sum())
                total = total + breakdown
                state[name].copy_(variants[kind].to(state[name].dtype))
        score = stage._score_variant(evaluator, key)
        score.update(bits=bits, method=label, kind=kind, percentile=percentile, sse=sse,
                     mse=sse / total.n, breakdown=total.to_row())
        score["delta_ppl"] = score["ppl"] - results["fp32_reference"]["ppl"]
        results[key] = score
        print_progress(index, len(jobs), key, f"PPL={score['ppl']:.4f} | MSE={score['mse']:.3e}")
        with no_grad_context():
            for name, original in backup.items():
                state[name].copy_(original)
    return results
