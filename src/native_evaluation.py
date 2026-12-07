"""Model-level timings of fused weight decoding and resident dense inference."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import isfinite
from typing import Any

from src.evaluator import QwenModel
from src.experiments import EvaluationStage
from src.interventions import window_digest
from src.native_weights import pack_weights
from src.strategies import build_all_strategies


def rms_relative(actual, expected) -> float:
    reference = expected.float()
    squared_error = (actual.float() - reference).square().sum()
    relative_rms = (squared_error / reference.square().sum().clamp_min(1e-20)).sqrt().item()
    return float(relative_rms) if isfinite(relative_rms) else float("inf")


@contextmanager
def fp32_matmul_reduction():
    import torch

    matmul = torch.backends.cuda.matmul
    fp16_reduction = (matmul.allow_fp16_reduced_precision_reduction, matmul.allow_fp16_reduced_precision_reduction_split_k)
    bf16_reduction = (matmul.allow_bf16_reduced_precision_reduction, matmul.allow_bf16_reduced_precision_reduction_split_k)
    try:
        matmul.allow_fp16_reduced_precision_reduction = (False, fp16_reduction[1])
        matmul.allow_bf16_reduced_precision_reduction = (False, bf16_reduction[1])
        yield
    finally:
        matmul.allow_fp16_reduced_precision_reduction = fp16_reduction
        matmul.allow_bf16_reduced_precision_reduction = bf16_reduction


@dataclass(frozen=True)
class ProjectionPair:
    name: str
    parent: Any
    child: str
    original: Any
    dense: Any
    packed: Any


def make_linear(weights, bias):
    import torch
    import triton
    from src.native_kernel import packed_linear_kernel

    class PackedLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("packed", weights.codes)
            self.register_buffer("scales", weights.scales)
            self.register_buffer("zeros", weights.zeros)
            self.register_buffer("bias", bias)

        def forward(self, hidden):
            if hidden.dtype not in (torch.bfloat16, torch.float16) or not hidden.is_cuda:
                raise ValueError("Native packed linear requires CUDA and BF16/FP16 activations")
            n, k = weights.shape
            x = hidden.reshape(-1, k).contiguous()
            out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
            bm, bn, bk = 16, 32, 64
            launch = (triton.cdiv(x.shape[0], bm), triton.cdiv(n, bn))
            packed_linear_kernel[launch](x, self.packed, self.scales, self.zeros, out,
                                          x.shape[0], n, k, weights.bits, weights.group, bm, bn, bk)
            if self.bias is not None:
                out = out + self.bias
            return out.reshape(*hidden.shape[:-1], n)

    return PackedLinear()


def targets(model, names):
    for name in names:
        module, _, _ = name.rpartition(".")
        parent, _, child = module.rpartition(".")
        container = model.get_submodule(parent)
        yield module, container, child, getattr(container, child)


def sampled_logits(model, windows):
    import torch

    output = []
    for window in windows:
        tokens = torch.tensor([window.token_ids], dtype=torch.long, device=model.device)
        logits = model.model(input_ids=tokens, use_cache=False).logits
        output.append(logits[0, -1].float())
    return torch.cat(output)


def check_projections(model, window, variants):
    errors = {}

    def compare(pair):
        def check(_module, inputs, output):
            errors[pair.name] = rms_relative(pair.packed(inputs[0]), output)

        return check

    with ExitStack() as stack:
        for pair in variants:
            stack.enter_context(pair.dense.register_forward_hook(compare(pair)))
        sampled_logits(model, (window,))
    if len(errors) != len(variants):
        missing = sorted({pair.name for pair in variants} - errors.keys())
        raise ValueError(f"Native projection checks did not run for {missing}")
    return max(errors.items(), key=lambda measurement: measurement[1])


def evaluate_packed(model, slots, name, bits, strategy, windows, config) -> dict:
    import torch

    settings = config["intervention"]
    dtype = getattr(torch, settings["native_dtype"])
    variants = []
    packed_bytes = 0
    try:
        for module, parent, child, orig in slots:
            weights = pack_weights(orig.weight, strategy, bits)
            fused = make_linear(weights, orig.bias)
            dense = torch.nn.Linear(orig.in_features, orig.out_features,
                                   bias=orig.bias is not None, device="meta", dtype=dtype)
            dense.weight = torch.nn.Parameter(weights.decode().to(dtype), requires_grad=False)
            dense.bias = orig.bias
            packed_bytes += weights.byte_count
            setattr(parent, child, dense)
            variants.append(ProjectionPair(module, parent, child, orig, dense, fused))
        probe = max(windows, key=lambda window: len(window.token_ids))
        worst_projection, linear_rms = check_projections(model, probe, variants)
        linear_limit = settings["native_linear_rms_tolerance"]
        logits_limit = settings["native_logits_rms_tolerance"]
        result = dict(mode=name, activation_dtype=settings["native_dtype"], compute="fused_decode_float_mma",
                      windows=len(windows), max_linear_module=worst_projection, linear_rms_limit=linear_limit,
                      logits_rms_limit=logits_limit, packed_projection_bytes=packed_bytes)
        if not isfinite(linear_rms) or linear_rms > linear_limit:
            print(f"{name} rejected: {worst_projection} relative RMS {linear_rms:.6g} exceeds {linear_limit}")
            return dict(result, status="rejected_linear", max_linear_relative_rms=linear_rms if isfinite(linear_rms) else None)
        result["max_linear_relative_rms"] = linear_rms

        dense_logits = sampled_logits(model, windows)
        for pair in variants:
            setattr(pair.parent, pair.child, pair.packed)
        logits_rms = rms_relative(sampled_logits(model, windows), dense_logits)
        if not isfinite(logits_rms) or logits_rms > logits_limit:
            print(f"{name} rejected: logits relative RMS {logits_rms:.6g} exceeds {logits_limit}")
            return dict(result, status="rejected_logits", logits_relative_rms=logits_rms if isfinite(logits_rms) else None)

        for pair in variants:
            setattr(pair.parent, pair.child, pair.dense)
        dense_timing = model.inference_seconds(windows, config["evaluation"])
        for pair in variants:
            setattr(pair.parent, pair.child, pair.packed)
        timing = model.inference_seconds(windows, config["evaluation"])
        print(f"{name} passed: linear RMS {linear_rms:.6g}, logits RMS {logits_rms:.6g}")
        return dict(result, status="passed", timing=timing, control_timing=dense_timing, logits_relative_rms=logits_rms)
    finally:
        for pair in variants:
            setattr(pair.parent, pair.child, pair.original)


def run_native(config, assets_root, pilot: bool) -> dict:
    import torch

    windows = EvaluationStage(config, assets_root, assets_root).load_eval_windows(pilot)
    settings = config["evaluation"]
    windows = windows[:settings["timing_windows"]]
    modes = []
    with torch.inference_mode(), fp32_matmul_reduction():
        model = QwenModel(assets_root / "model")
        modes.append(dict(mode="fp32_reference", activation_dtype="float32", compute="dense",
                          timing=model.inference_seconds(windows, settings)))
        model.model.to(torch.float16)
        modes.append(dict(mode="float16_storage", activation_dtype="float16", compute="dense",
                          timing=model.inference_seconds(windows, settings)))
        del model
        torch.cuda.empty_cache()

        model = QwenModel(assets_root / "model")
        model.model.to(torch.bfloat16)
        modes.append(dict(mode="bfloat16_storage", activation_dtype="bfloat16", compute="dense",
                          timing=model.inference_seconds(windows, settings)))
        if config["intervention"]["native_dtype"] != "bfloat16":
            model.model.to(getattr(torch, config["intervention"]["native_dtype"]))
        slots = list(targets(model.model, config.target_tensor_names()))
        for name, strategy in build_all_strategies(config["quantization"]).items():
            for bits in config["quantization"]["bits"]:
                modes.append(evaluate_packed(model, slots, f"{name}_int{bits}", bits, strategy, windows, config))
    return dict(modes=modes, windows_sha256=window_digest(windows))
