"""Regression checks for the submission and cross-backend numerics."""
import csv
from pathlib import Path
import re

import numpy as np
import pytest

from src.config import Config
from src.model_comparisons import paired_row
from src.quantize import quantize_groupwise_asym, quantize_groupwise_numpy
from src.tv3_group128_asym import Group128Asym
from src.strategy import ThresholdRequest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("bits", (4, 8))
def test_symmetric_group_error_within_half_step(bits):
    values = np.random.default_rng(7).standard_t(3, size=1000)
    result, scales = quantize_groupwise_numpy(values, bits, 128)
    bound = np.repeat(scales, 128)[:values.size] / 2
    assert np.all(np.abs(values - result.restored) <= bound * (1 + 1e-12))


@pytest.mark.parametrize("bits", (4, 8))
def test_asymmetric_same_sign_does_not_collapse(bits):
    values = np.concatenate((np.linspace(.9, 1, 128), np.linspace(-.8, -.6, 129), np.zeros(128)))
    result, scales, _ = Group128Asym().quantize_with_scales_and_zps(ThresholdRequest(values, bits))
    bound = np.repeat(scales, 128)[:values.size] / 2
    assert np.all(np.abs(values - result.restored) <= bound + 1e-14)


@pytest.mark.parametrize(("bits", "percentile"), ((4, 1.0), (8, .975)))
def test_numpy_torch_groupwise_parity(bits, percentile):
    torch = pytest.importorskip("torch")
    values = np.concatenate((np.linspace(.9, 1, 128), np.random.default_rng(7).normal(size=135)))
    actual, actual_scales, actual_points = quantize_groupwise_asym(torch.from_numpy(values), bits, percentile=percentile)
    expected, scales, points = quantize_groupwise_asym(values, bits, percentile=percentile)
    np.testing.assert_array_equal(actual.codes.cpu().numpy(), expected.codes)
    np.testing.assert_array_equal(actual_points.cpu().numpy(), points)
    np.testing.assert_allclose(actual_scales.cpu().numpy(), scales, rtol=1e-13)
    np.testing.assert_allclose(actual.restored.cpu().numpy(), expected.restored, atol=1e-14, rtol=1e-13)
    assert actual.breakdown.mse_total == pytest.approx(expected.breakdown.mse_total, rel=1e-12)


@pytest.mark.parametrize("bits", (4, 8))
def test_numpy_torch_four_strategy_parity(bits):
    torch = pytest.importorskip("torch")
    from src.strategies import build_all_strategies

    rng = np.random.default_rng(2026)
    values = rng.standard_t(3, size=(3, 65))
    for strategy in build_all_strategies({"group_size": 32}).values():
        reference = strategy.quantize(ThresholdRequest(values, bits))
        actual = strategy.quantize(ThresholdRequest(torch.from_numpy(values), bits))
        np.testing.assert_array_equal(actual.codes.cpu().numpy(), reference.codes)
        np.testing.assert_allclose(actual.restored.cpu().numpy(), reference.restored, atol=1e-14, rtol=1e-13)


def test_pair_rejects_different_document_counts_with_same_total():
    ref = [{"doc_index": 0, "tokens": 4}, {"doc_index": 1, "tokens": 6}]
    wrong = [{"doc_index": 0, "tokens": 5}, {"doc_index": 1, "tokens": 5}]
    run = {"evaluation": {
        "fp32_reference": {"doc_stats": ref, "total_tokens": 10},
        "wrong": {"doc_stats": wrong, "total_tokens": 10},
    }}
    with pytest.raises(ValueError, match="per-document token counts"):
        paired_row((run, "fp32_reference"), (run, "wrong"), {})


def test_packaging_rejects_crlf_converted_snapshot(tmp_path):
    """A snapshot rewritten with CRLF line endings must fail the pre-zip SHA-256 check."""
    import shutil
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from package_submission import verify_snapshots

    assert verify_snapshots(ROOT) > 0
    source = ROOT / "data/saved_runs/group_asym"
    target = tmp_path / "data/saved_runs/group_asym"
    shutil.copytree(source, target)
    snapshot = next(target.rglob("full-asym.json"))
    snapshot.write_bytes(snapshot.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError):
        verify_snapshots(tmp_path)


def test_report_has_the_eight_required_sections_in_order():
    headings = re.findall(r"^## (.+)$", (ROOT / "report/bao_cao.md").read_text(encoding="utf-8"), flags=re.M)
    assert headings == [
        "1. Bài toán, dữ liệu và sự thật đối chứng",
        "2. Các phương án số học được so sánh",
        "3. Độ chính xác: sai số đo được và nguồn gốc",
        "4. Độ phức tạp và chi phí",
        "5. Ưu điểm và nhược điểm",
        "6. Bảng quyết định và thí nghiệm nghịch",
        "7. Định lượng bất định",
        "8. Hạn chế, dự đoán sai và điều sẽ làm khác",
    ]


def test_report_section_references_in_assignment_exist():
    report = (ROOT / "report/bao_cao.md").read_text(encoding="utf-8")
    sections = set(re.findall(r"^#{2,3} (\d+(?:\.\d+)?)\.? ", report, flags=re.M))
    cited = set()
    for first, last in re.findall(r"§(\d+(?:\.\d+)?)(?:–(\d+(?:\.\d+)?))?", (ROOT / "report/phan_cong.md").read_text(encoding="utf-8")):
        cited.add(first)
        if last:
            cited.add(last)
    assert cited <= sections


@pytest.mark.parametrize("filename", ("README.md", "PROJECT_HANDOFF.md", "report/bao_cao.md", "report/bao_ve_tv3.md", "report/lambda.md", "report/phan_cong.md", "results/bang_bao_cao.md"))
def test_local_report_links_exist(filename):
    path = ROOT / filename
    targets = re.findall(r"\]\(([^#)]+)(?:#[^)]*)?\)", path.read_text(encoding="utf-8"))
    missing = [target for target in targets if "://" not in target and not (path.parent / target).exists()]
    assert missing == []


def test_result_csv_has_required_fields_and_benchmarks():
    with (ROOT / "results/ket_qua.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["phuong_an", "bai_toan", "kich_co", "sai_so", "thoi_gian_s", "bo_nho_byte", "ghi_chu"]
        rows = list(reader)
    assert any(row["bai_toan"] == "CPU benchmark/quantize" for row in rows)
    assert not any("bin_edge" in row["phuong_an"] for row in rows)
    # One naming scheme, an owner on every row, and an explicit meaning for sai_so.
    label = re.compile(r"^[a-z0-9_]+(/INT(4|8))?(/[a-z0-9_]+)?$")
    note = re.compile(r"^ThanhVien[1-4]; metric=(weight_mse|logits_l2|delta_nll|delta_ppl|none)(;|$)")
    assert [r["phuong_an"] for r in rows if not label.match(r["phuong_an"])] == []
    assert [r["ghi_chu"] for r in rows if not note.match(r["ghi_chu"])] == []
    assert all(r["sai_so"] == "" for r in rows if "metric=none" in r["ghi_chu"])


def test_owner_mapping_is_explicit():
    cfg = Config.load(ROOT / "config.yaml")
    assert cfg.owner_for("clip_weighted_hist_int4") == "ThanhVien3"
    with pytest.raises(KeyError):
        cfg.owner_for("minmax_unrecognized")


@pytest.mark.parametrize("declared_matches", (None, True, False))
def test_snapshot_strategy_roster_comes_from_measured_sweep(tmp_path, declared_matches):
    from src.io import read_json, sha256_file, write_json
    from src.reporting import ResultReporter

    original = Config.load(ROOT / "config.yaml")
    config = Config(tmp_path, original.data, original.fingerprint)
    source = original.path("snapshots") / "matrix/pilot-verify-20261206-185212/pilot/matrix.json"
    run = read_json(source)
    run["config"]["owners"] = config["owners"]
    methods = sorted({entry["method"] for entry in run["sweep"].values()})
    if declared_matches is not None:
        run["strategy_names"] = methods if declared_matches else methods[:-1]
    folder = config.path("snapshots") / "matrix" / run["run_id"] / "pilot"
    snapshot = write_json(folder / "matrix.json", run)
    write_json(folder / "manifest.json", {"files": {"matrix.json": sha256_file(snapshot)}})
    reporter = ResultReporter(config)
    if declared_matches is False:
        with pytest.raises(ValueError, match="Declared matrix strategies differ"):
            list(reporter.matrix_runs())
    else:
        assert list(reporter.matrix_runs()) == [(run, "pilot")]
