"""TV4 tests: group-wise quantization, per-group clipping, scale dtype, GPU codec."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.quantize import quantize_groupwise, quantize_tensor
from src.strategies import Group128Clip, Group128Quant, ThresholdRequest
from src.tv4_studies import group_max_abs


def test_strategy_group128_quant() -> None:
    """Verify Group128Quant has zero clip error and beats per-tensor MinMax with one outlier."""
    strat = Group128Quant(group_size=128)
    assert strat.select(ThresholdRequest(np.zeros(16, dtype=np.float64), bits=4)) == 0.0
    arr = np.random.default_rng(24).laplace(0.0, 0.05, size=(64, 128))
    arr[0, 0] = 3.0
    res_g = strat.quantize(ThresholdRequest(arr, bits=4))
    res_mm = quantize_tensor(arr, 4, float(np.max(np.abs(arr))))
    assert res_g.breakdown.mse_clip == 0.0
    assert res_g.breakdown.mse_total < res_mm.breakdown.mse_total * 0.1


def test_groupwise_decomposition_is_measured_and_padding_fault_is_caught() -> None:
    """Verify group MSE against a hand loop, and that a padded-denominator bug is detected."""
    rng = np.random.default_rng(31)
    arr = rng.laplace(0.0, 0.05, size=1000)  # 1000 = 7 * 128 + 104: last group is padded
    res, _ = quantize_groupwise(arr, bits=4, group_size=128)
    sse = 0.0
    for start in range(0, arr.size, 128):
        block = arr[start : start + 128]
        scale = np.max(np.abs(block)) / 7.0
        sse += float(np.sum((block - np.rint(block / scale) * scale) ** 2))
    brk = res.breakdown
    assert brk.n == 1000
    assert math.isclose(brk.mse_total, sse / 1000, rel_tol=1e-12)
    assert math.isclose(brk.mse_round, sse / 1000, rel_tol=1e-12)
    assert brk.mse_clip == 0.0 and abs(brk.mse_cross) < 1e-20
    assert brk.identity_residual < 1e-16
    padded_mse = sse / 1024  # injected fault: padding zeros counted in the denominator
    assert abs(padded_mse - brk.mse_total) > 0.02 * brk.mse_total, "Padding fault was not caught!"


def test_group_size_limits_and_half_step_bound() -> None:
    """Verify G=1 is lossless, G=n equals per-tensor MinMax, and the (n_k-1) c_k^2/4 bound."""
    rng = np.random.default_rng(32)
    arr = rng.laplace(0.0, 0.05, size=4096)
    assert quantize_groupwise(arr, bits=4, group_size=1)[0].breakdown.mse_total < 1e-30
    per_tensor = quantize_tensor(arr, 4, float(np.max(np.abs(arr)))).breakdown.mse_total
    whole = quantize_groupwise(arr, bits=4, group_size=arr.size)[0].breakdown.mse_total
    assert math.isclose(whole, per_tensor, rel_tol=1e-12)
    for g in (16, 128, 1000):
        c_k, n_k = group_max_abs(arr, g)
        bound = float(np.sum((n_k - 1.0) * c_k**2) / (4.0 * 49.0 * arr.size))
        assert quantize_groupwise(arr, bits=4, group_size=g)[0].breakdown.mse_round <= bound


def test_group128_clip_never_worse_and_keeps_orthogonality() -> None:
    """Verify Group128Clip <= Group128Quant in MSE, measures clip error, keeps cross ~ 0."""
    rng = np.random.default_rng(33)
    periodic = rng.normal(0.0, 0.05, size=8192)
    periodic[0::128] = 0.5
    for arr in (rng.laplace(0.0, 0.05, size=8192), periodic):
        for bits in (4, 8):
            req = ThresholdRequest(arr, bits=bits)
            plain = Group128Quant().quantize(req).breakdown
            clipped = Group128Clip().quantize(req).breakdown
            assert clipped.mse_total <= plain.mse_total * (1.0 + 1e-12)
            assert abs(clipped.mse_cross) <= 1e-12 * clipped.mse_total
            assert clipped.identity_residual < 1e-16
    res = Group128Clip().quantize(ThresholdRequest(periodic, bits=4))
    assert res.breakdown.mse_clip > 0.0 and res.breakdown.clipped > 0


def test_scale_dtype_rounding_is_safe_and_nearly_lossless() -> None:
    """Verify float16/bfloat16 scales stay positive on tiny groups and barely change MSE."""
    tiny = np.full(256, 1e-9)
    for dtype in ("float16", "bfloat16"):
        res, scales = quantize_groupwise(tiny, bits=4, group_size=128, scale_dtype=dtype)
        assert np.all(scales > 0.0) and np.all(np.isfinite(res.restored))
    arr = np.random.default_rng(34).laplace(0.0, 0.05, size=(64, 128))
    base = quantize_groupwise(arr, bits=8, group_size=128)[0].breakdown.mse_total
    fp16 = quantize_groupwise(arr, bits=8, group_size=128, scale_dtype="float16")[0].breakdown.mse_total
    assert abs(fp16 / base - 1.0) < 1e-3


def test_variant_codec_roundtrip_matches_group_strategy(tmp_path) -> None:
    """Verify the GPU save/restore path reproduces Group128Clip with float16 scales exactly."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    from src.checkpoint import Checkpoint, VariantCodec

    rng = np.random.default_rng(35)
    weight = rng.laplace(0.0, 0.05, size=(32, 256)).astype(np.float32)
    save_file({"w": torch.from_numpy(weight)}, str(tmp_path / "model.safetensors"))
    strat = Group128Clip(scale_dtype="float16")
    expected = strat.quantize(ThresholdRequest(torch.from_numpy(weight), bits=4)).restored
    codec = VariantCodec()
    out = codec.save_variant(
        Checkpoint(tmp_path), ("w",), {}, bits=4, output_path=tmp_path / "v.safetensors",
        group_size=128, clip_alphas=list(strat.alphas), scale_dtype="float16",
    )
    restored = codec.restore_variant(out["path"])["w"]
    assert torch.allclose(restored.double(), expected, rtol=0.0, atol=1e-6)


def test_numpy_and_torch_group_parity() -> None:
    """Verify float64 parity of the NumPy and PyTorch group paths (plain, clipped, fp16/bf16 scales)."""
    torch = pytest.importorskip("torch")
    arr = np.random.default_rng(99).laplace(0.0, 0.1, size=(64, 128))
    tensor = torch.from_numpy(arr)
    for alphas in ((1.0,), Group128Clip().alphas):
        for dtype in (None, "float16", "bfloat16"):
            r_np, s_np = quantize_groupwise(arr, bits=4, group_size=128, alphas=alphas, scale_dtype=dtype)
            r_pt, s_pt = quantize_groupwise(tensor, bits=4, group_size=128, alphas=alphas, scale_dtype=dtype)
            # Half/bfloat16 casts may round via float32 in PyTorch: allow one storage ulp.
            assert np.allclose(s_np, s_pt.numpy(), rtol=2.0**-7, atol=0.0)
            for field in ("mse_clip", "mse_round", "mse_total"):
                assert math.isclose(getattr(r_np.breakdown, field), getattr(r_pt.breakdown, field),
                                    rel_tol=1e-3, abs_tol=1e-18)
