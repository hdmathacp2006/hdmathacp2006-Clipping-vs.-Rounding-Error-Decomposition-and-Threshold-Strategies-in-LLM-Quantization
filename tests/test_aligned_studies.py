"""Regression tests for aligned fixture, intervention estimands, and packed kernels."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.block_studies import load_blocks, validate_locations
from src.config import Config
from src.interventions import ARMS, BOTH, CLIP, FP32, ROUND, aciq_arm, analyze_arms
from src.native_weights import pack_weights
from src.quantize import quantize_groupwise_numpy
from src.strategies import ThresholdRequest, build_all_strategies

ROOT = Path(__file__).resolve().parents[1]


def test_aligned_fixture_has_one_sample_set_for_each_target_tensor():
    config = Config.load(ROOT / "config.yaml")
    records, weights = load_blocks(config)
    assert len(records) == len(config.target_tensor_names()) == weights.shape[0]
    assert weights.shape[1:] == (16, 512)


def test_fixture_rejects_a_block_crossing_its_source_row():
    record = dict(shape=[4, 1024], tensor="test", tensor_first_byte=100,
                  locations=[dict(row=2, column=768, start_byte=5732)])
    with pytest.raises(ValueError, match="crosses a group or row boundary"):
        validate_locations(record, 512, 1)


def test_group128_workers_use_independent_scales_on_hand_calculated_groups():
    values = np.array([0, .1, .22, 1, 0, .2, .45, 2])
    measured, scales = quantize_groupwise_numpy(values, 4, 4)
    expected = np.array([0, 1, 2, 7, 0, 2, 4, 14]) / 7
    np.testing.assert_allclose(scales, [1 / 7, 2 / 7], rtol=3e-16)
    assert measured.breakdown.mse_round == pytest.approx(np.mean((values - expected)**2), rel=3e-15)
    assert measured.breakdown.mse_clip == 0


@pytest.mark.parametrize(("arm", "expected"), (
    (CLIP, [-7, -1.5, .67, 7]),
    (ROUND, [-9, -2, 1, 11]),
    (BOTH, [-7, -2, 1, 7]),
))
def test_aciq_factorial_uses_one_step_without_clamping_round_only(arm, expected):
    values = np.array([-8.55, -1.5, .67, 10.75])
    np.testing.assert_allclose(aciq_arm(values, (4, 7.0), arm), expected)


def test_factorial_interaction_is_weighted_by_shared_document_token_counts():
    deltas = {FP32: 0.0, CLIP: .25, ROUND: .5, BOTH: 1.0}
    run = dict(run_id="test", weight_errors={arm: {"mse_total": 0.5} for arm in ARMS if arm != FP32}, evaluation={})
    for arm in ARMS:
        rows = [dict(doc_index=i, tokens=n, nll=n * (1 + deltas.get(arm, 0))) for i, n in enumerate([11, 53])]
        run["evaluation"][arm] = dict(doc_stats=rows, total_tokens=64, windows_sha256="same")
    settings = dict(bootstrap_seed=2, bootstrap_samples=60, confidence=.95)
    contrast = analyze_arms(run, settings)[-1]
    assert (contrast["delta_nll_per_token"], contrast["ci_low"], contrast["ci_high"]) == (.25, .25, .25)
    run["evaluation"][CLIP]["windows_sha256"] = "different"
    with pytest.raises(ValueError, match="different windows"):
        analyze_arms(run, settings)


@pytest.mark.parametrize("bits", (4, 8))
def test_native_repack_decodes_same_weights_for_all_four_strategies(bits):
    torch = pytest.importorskip("torch")
    values = torch.tensor(np.random.default_rng(31).normal(size=(3, 129)), dtype=torch.float32)
    values[0, :128].abs_()
    for method in build_all_strategies({"group_size": 128}).values():
        expected = method.quantize(ThresholdRequest(values, bits)).restored.float()
        packed = pack_weights(values, method, bits)
        torch.testing.assert_close(packed.decode(), expected, rtol=2e-7, atol=1e-8)
        assert packed.codes.numel() == (values.numel() + 1) // 2 if bits == 4 else packed.codes.numel() == values.numel()


@pytest.mark.parametrize("bad_window_length, expected_status", ((35, "rejected_linear"), (8, "rejected_logits")))
def test_native_gate_records_corrupted_projection_without_timing(monkeypatch, bad_window_length, expected_status):
    torch = pytest.importorskip("torch")
    from src import native_evaluation
    from src.evaluator import TokenWindow
    from src.study_reporting import native_result_row

    class TinyDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(4, 4, bias=False)

        def forward(self, input_ids, use_cache):
            hidden = torch.nn.functional.one_hot(input_ids % 4, 4).float()
            return SimpleNamespace(logits=self.projection(hidden))

    class CorruptPackedLinear(torch.nn.Module):
        def __init__(self, weights):
            super().__init__()
            self.weight = weights.decode()

        def forward(self, hidden):
            output = torch.nn.functional.linear(hidden, self.weight)
            if hidden.shape[1] == bad_window_length:
                output[:, -1, :] += 3
            return output

    def reject_timing(*_args):
        pytest.fail("rejected configuration was timed")

    decoder = TinyDecoder()
    original = decoder.projection
    model = SimpleNamespace(model=decoder, device="cpu", inference_seconds=reject_timing)
    monkeypatch.setattr(native_evaluation, "make_linear", lambda weights, _bias: CorruptPackedLinear(weights))
    windows = (TokenWindow(0, 0, tuple(range(35)), 1), TokenWindow(1, 0, tuple(range(8)), 1))
    settings = dict(intervention=dict(native_dtype="float32", native_linear_rms_tolerance=.007,
                                      native_logits_rms_tolerance=.08))
    slots = list(native_evaluation.targets(decoder, ("projection.weight",)))
    strategy = build_all_strategies({"group_size": 128})["minmax"]
    result = native_evaluation.evaluate_packed(model, slots, "minmax_int4", 4, strategy, windows, settings)
    row = native_result_row(result)
    assert (row["status"], row["max_linear_module"], row["median_seconds"], decoder.projection) == (
        expected_status, "projection", None, original,
    )


@pytest.mark.parametrize("bits", (4, 8))
def test_fused_cuda_projection_covers_full_and_partial_tiles(bits):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("requires CUDA with BF16 support")
    pytest.importorskip("triton")
    from src.native_evaluation import fp32_matmul_reduction, make_linear, rms_relative

    generator = torch.Generator(device="cuda").manual_seed(31)
    weights = torch.randn((67, 129), generator=generator, device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn((2, 23, 129), generator=generator, device="cuda", dtype=torch.bfloat16)
    for strategy in build_all_strategies({"group_size": 128}).values():
        packed = pack_weights(weights, strategy, bits)
        with fp32_matmul_reduction():
            expected = torch.nn.functional.linear(hidden, packed.decode().to(hidden.dtype))
            actual = make_linear(packed, None)(hidden)
        assert rms_relative(actual, expected) < .007


def test_tiny_model_survives_all_arms_and_restores_exact_fp32(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from src import interventions
    from src.evaluator import TokenWindow

    class Settings(dict):
        def target_tensor_names(self):
            return ("weight",)

    class TinyModel:
        def __init__(self, _):
            self.model = torch.nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.model.weight.copy_(torch.arange(16, dtype=torch.float32).view(4, 4) / 8 - 1)

        def synchronize(self):
            pass

        def forward(self, tokens):
            values = torch.nn.functional.one_hot(torch.tensor(tokens), 4).float()
            return self.model(values).detach().numpy()

    windows = (TokenWindow(0, 0, (0, 1, 2, 3), 1), TokenWindow(1, 1, (2, 1, 1, 0), 1))
    design = Settings(
        evaluation={"batch_size": 1, "logits_positions_per_window": 1},
        intervention={"bits": 8, "group_bits": 4, "scoring_atol": 1e-9},
        quantization={"aciq_iterations": 64, "group_size": 4},
    )
    monkeypatch.setattr(interventions, "QwenModel", TinyModel)
    monkeypatch.setattr(interventions.EvaluationStage, "load_eval_windows", lambda _instance, _pilot=None, **kw: windows)
    measured = interventions.run_arms(design, tmp_path, {"pilot": True, "percentile": .99})
    assert measured["fp32_repeat_drift"] == 0
    assert set(measured["evaluation"]) == set(ARMS)
