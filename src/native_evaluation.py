"""Model-level timings of fused weight decoding and resident dense inference."""

from __future__ import annotations

from src.evaluator import QwenModel
from src.experiments import EvaluationStage
from src.interventions import window_digest
from src.native_weights import pack_weights
from src.strategies import build_all_strategies


def rms_relative(actual, expected) -> float:
    return float(((actual.float() - expected.float()).square().sum() /
                  expected.float().square().sum().clamp_min(1e-20)).sqrt().item())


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
        yield container, child, getattr(container, child)


def sampled_logits(model, windows):
    import torch

    output = []
    for window in windows:
        tokens = torch.tensor([window.token_ids], dtype=torch.long, device=model.device)
        logits = model.model(input_ids=tokens, use_cache=False).logits
        output.append(logits[0, -1].float())
    return torch.cat(output)


def evaluate_packed(model, slots, name, bits, strategy, windows, config) -> dict:
    import torch

    dtype = getattr(torch, config["intervention"]["native_dtype"])
    variants, max_rms, packed_bytes = [], 0.0, 0
    try:
        for parent, child, orig in slots:
            weights = pack_weights(orig.weight, strategy, bits)
            fused = make_linear(weights, orig.bias)
            dense = torch.nn.Linear(orig.in_features, orig.out_features,
                                   bias=orig.bias is not None, device="meta", dtype=dtype)
            dense.weight = torch.nn.Parameter(weights.decode().to(dtype), requires_grad=False)
            dense.bias = orig.bias
            x = torch.linspace(-1, 1, 4 * orig.in_features, device=orig.weight.device).reshape(4, -1).to(dtype)
            max_rms = max(max_rms, rms_relative(fused(x), dense(x)))
            packed_bytes += weights.byte_count
            setattr(parent, child, dense)
            variants.append((parent, child, orig, fused))
        limit = config["intervention"]["native_linear_rms_tolerance"]
        if max_rms > limit:
            raise ValueError(f"{name} linear relative RMS {max_rms:.6g} exceeds {limit}")
        dense_logits = sampled_logits(model, windows)
        dense_timing = model.inference_seconds(windows, config["evaluation"])
        for parent, child, _, fused in variants:
            setattr(parent, child, fused)
        logits_rms = rms_relative(sampled_logits(model, windows), dense_logits)
        limit = config["intervention"]["native_logits_rms_tolerance"]
        if logits_rms > limit:
            raise ValueError(f"{name} logits relative RMS {logits_rms:.6g} exceeds {limit}")
        timing = model.inference_seconds(windows, config["evaluation"])
        return dict(mode=name, activation_dtype=config["intervention"]["native_dtype"],
                    compute="fused_decode_float_mma", timing=timing, control_timing=dense_timing,
                    max_linear_relative_rms=max_rms, logits_relative_rms=logits_rms, packed_projection_bytes=packed_bytes)
    finally:
        for parent, child, orig, _ in variants:
            setattr(parent, child, orig)


def run_native(config, assets_root, pilot: bool) -> dict:
    import torch

    windows = EvaluationStage(config, assets_root, assets_root).load_eval_windows(pilot)
    settings = config["evaluation"]
    windows = windows[:settings["timing_windows"]]
    modes = []
    with torch.inference_mode():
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
