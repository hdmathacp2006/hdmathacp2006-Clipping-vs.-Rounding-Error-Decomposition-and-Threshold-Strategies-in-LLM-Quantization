"""Build the report's numerical tables from the replayed results."""
from __future__ import annotations

from pathlib import Path

from src.io import atomic_write_text, read_csv_rows


def table(title: str, source: str, columns: tuple[str, ...], rows) -> str:
    lines = [
        f"### {title}",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
        f"[Nguồn · {source}](../results/{source})",
    ]
    return "\n".join(lines)


def study_tables(results: Path) -> dict[str, str]:
    data = {name: read_csv_rows(results / "a3" / f"{name}.csv") for name in
            ("threshold_minima", "method_comparison", "outlier_reversal_summary", "float_storage", "threshold_uncertainty")}
    return {
        "threshold": table("Cực tiểu trên lưới phân vị", "a3/threshold_minima.csv",
                           ("Mẫu", "Bit", "Lưới", "Phân vị", "MSE cắt", "MSE tròn", "MSE tổng"),
                           ((r["case"], r["bits"], r["granularity"], f'P{float(r["percentile"])*100:g}',
                             r["mse_clip"], r["mse_round"], r["mse_total"])
                            for r in data["threshold_minima"] if r["case"] == "original")),
        "methods": table("Bốn cấu hình INT4 trên fixture", "a3/method_comparison.csv",
                         ("Phương án", "Mẫu", "MSE cắt", "MSE tròn", "MSE tổng"),
                         ((r["method"], r["case"], r["mse_clip"], r["mse_round"], r["mse_total"])
                          for r in data["method_comparison"] if r["bits"] == "4")),
        "density": table("Đổi hạng tại G = 128, INT4", "a3/outlier_reversal_summary.csv",
                         ("Biên độ/σ", "pG", "Nhóm có ngoại lai", "Δ MSE¹", "CI 95%", "Ưu tiên"),
                         ((r["severity"], r["p_times_group"], f'{float(r["groups_hit"]):.2%}',
                           f'{float(r["delta_vs_aciq"]):.4g}', f'[{float(r["ci_low"]):.4g}; {float(r["ci_high"]):.4g}]',
                           r["winner"]) for r in data["outlier_reversal_summary"]
                          if r["group_size"] == "128" and r["method"] == "group128_quant" and r["p_times_group"] in {"0.5","1","2","4"})),
        "float": table("Kiểm sai số làm tròn của lưu trữ dấu phẩy động", "a3/float_storage.csv",
                       ("Mẫu", "Định dạng", "Unit roundoff", "Số đổi", "Tràn", "Vi phạm cận"),
                       ((r["case"], r["method"], r["unit_roundoff"], r["changed"], r["total_overflow"], r["bound_violations"])
                        for r in data["float_storage"])),
        "threshold_ci": table("CI percentile cho vị trí ngưỡng đối xứng per-tensor", "a3/threshold_uncertainty.csv",
                              ("Bit", "Số hàng", "Ngưỡng", "CI 95%", "Lượt"),
                              ((r["bits"], r["rows"], f'{float(r["best_threshold"]):.5g}',
                                f'[{float(r["ci_low"]):.5g}; {float(r["ci_high"]):.5g}]', r["draws"])
                               for r in data["threshold_uncertainty"])),
    }


def aligned_tables(results: Path) -> dict[str, str]:
    calibration = read_csv_rows(results / "a3/block_calibration.csv")
    intervals = read_csv_rows(results / "a3/block_threshold_ci.csv")
    restore = read_csv_rows(results / "a3/restore_slopes.csv")
    return {
        "aligned": table("Ngưỡng chọn trên sáu lớp, đánh giá trên 22 lớp", "a3/block_calibration.csv",
                         ("Bit", "Lưới", "Phân vị chọn", "MSE chuẩn hóa", "Giảm so với P100"),
                         ((r["bits"], r["granularity"], f'P{float(r["percentile"])*100:g}',
                           f'{float(r["heldout_normalized_mse"]):.5g}', f'{float(r["improvement_vs_p100"]):.2%}')
                          for r in calibration if r["case"] == "clean")),
        "aligned_ci": table("Cực tiểu trên lớp giữ lại và CI theo cụm lớp", "a3/block_threshold_ci.csv",
                            ("Bit", "Lưới", "Cực tiểu", "CI phân vị 95%", "Chạm P100"),
                            ((r["bits"], r["granularity"], f'P{float(r["heldout_best"])*100:g}',
                              f'[P{float(r["ci_low"])*100:g}; P{float(r["ci_high"])*100:g}]',
                              f'{float(r["p100_frequency"]):.0%}')
                             for r in intervals if r["case"] == "clean")),
        "restore_slopes": table("Hồi quy log–log của khôi phục CPU", "a3/restore_slopes.csv",
                                ("Định dạng", "Đại lượng", "Lý thuyết", "Độ dốc", "R²"),
                                ((r["mode"].upper(), r["metric"], r["theory"],
                                  f'{float(r["slope"]):.3f}', f'{float(r["r_squared"]):.3f}') for r in restore)),
    }


def optional_gpu_tables(results: Path) -> dict[str, str]:
    ablations = sorted(results.glob("ablation/*/full/paired_ci.csv"))
    native = sorted(results.glob("native/*/full/inference.csv"))
    sections = {
        "intervention": "Ablation cấp mô hình đang chờ lượt Modal full. Các nhánh và chỉ số đã ghi trong [giao thức GPU](../report/protocol_gpu.md).",
        "native": "Thời gian suy luận trực tiếp theo định dạng đang chờ lượt Modal full có kiểm tra tương đương.",
    }
    if ablations:
        path = ablations[-1]
        sections["intervention"] = table(
            "Hiệu ứng ghép cặp của ablation", path.relative_to(results).as_posix(),
            ("Hiệu ứng", "Δ NLL/token", "CI 95%", "Δ NLL/đơn vị MSE"),
            ((r["effect"], f'{float(r["delta_nll_per_token"]):+.5g}',
              f'[{float(r["ci_low"]):+.5g}; {float(r["ci_high"]):+.5g}]',
              f'{float(r["nll_per_weight_mse"]):.5g}' if r["nll_per_weight_mse"] else "—")
             for r in read_csv_rows(path)),
        )
    if native:
        path = native[-1]
        sections["native"] = table(
            "Thời gian forward native", path.relative_to(results).as_posix(),
            ("Định dạng", "Activation", "Kiểm tra", "Giây/cửa sổ", "RMS logits"),
            ((r["mode"], r["activation_dtype"], r.get("status", "—"),
              f'{float(r["seconds_per_window"]):.5g}' if r["seconds_per_window"] else "—",
              f'{float(r["logits_relative_rms"]):.5g}' if r["logits_relative_rms"] else "—")
             for r in read_csv_rows(path)),
        )
    return sections


def complexity_table(results: Path) -> str:
    source = "tv3/complexity_slopes.csv"
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in read_csv_rows(results / source):
        groups.setdefault((row["method"], row["phase"]), []).append(row)
    rows = []
    for (method, phase), group in groups.items():
        cells = []
        for metric in ("seconds", "peak_rss_bytes", "peak_traced_bytes"):
            slopes = sorted((row for row in group if row["metric"] == metric), key=lambda r: int(r["minimum"]))
            cells.append(" / ".join(f'{float(row["slope"]):.3f}' for row in slopes))
        order = "O(N + K)" if (method, phase) == ("aciq_laplace", "select") else "O(N)"
        rows.append((method, phase, order, *cells))
    return table("Hệ số góc log–log trên toàn dải / dải lớn", source,
                 ("Phương án", "Pha", "Thời gian lý thuyết", "Thời gian", "RSS", "Cấp phát thêm"), rows)


def gpu_tables(results: Path) -> dict[str, str]:
    folders = sorted(results.glob("matrix/*/full/format_comparison.csv"))
    if not folders:
        return {}
    candidates = [(path, read_csv_rows(path)) for path in folders]
    path, rows = max(candidates, key=lambda item: (any(r["method"] == "group128_asym_int8" for r in item[1]), item[0]))
    integer_and_float = [r for r in rows if not r["method"].startswith("clip_weighted_hist")]
    ci_path = path.with_name("paired_ci.csv")
    intervals = read_csv_rows(ci_path)
    supplemental = None
    asym_name = "group128_asym_int4"
    if not any(row["method"] == asym_name for row in integer_and_float):
        for asym_path in sorted(results.glob("group_asym/*/full/format_comparison.csv")):
            cross = read_csv_rows(asym_path.with_name("paired_ci.csv"))
            qualified = [r for r in cross if r["first_run"] == path.parent.parent.name and r["second"] == asym_name]
            if qualified:
                supplemental = asym_path
                integer_and_float.extend(r for r in read_csv_rows(asym_path) if r["method"] == asym_name)
                intervals.extend(qualified)
                break
    model = table("Chất lượng và chi phí lưu trữ cấp mô hình", path.relative_to(results).as_posix(),
                  ("Cấu hình", "PPL", "MSE cắt", "MSE tròn", "MSE tổng", "Byte", "Forward (s)"),
                  ((r["method"], f'{float(r["ppl"]):.7g}',
                    *(f'{float(r[key]):.4g}' if r[key] else "—" for key in ("mse_clip", "mse_round", "mse_total")),
                    r["model_weight_bytes"], f'{float(r["inference_seconds"]):.5f}')
                   for r in integer_and_float))
    selected_pairs = {
        frozenset(pair) for pair in (
            ("fp32_reference", "group128_quant_int4"), ("fp32_reference", "group128_quant_int8"),
            ("fp32_reference", "group128_asym_int4"), ("group128_asym_int4", "group128_quant_int4"),
            ("aciq_laplace_int4", "group128_quant_int4"), ("aciq_laplace_int8", "minmax_int8"),
            ("float16_storage", "bfloat16_storage"),
        )
    }
    model_ci = table("CI ghép cặp theo tài liệu", ci_path.relative_to(results).as_posix(),
                     ("A", "B", "Số tài liệu", "Δ NLL/token (B − A)", "CI 95%"),
                     ((r["first"], r["second"], r["documents"], f'{float(r["delta_nll_per_token"]):+.5f}',
                       f'[{float(r["ci_low"]):+.5f}; {float(r["ci_high"]):+.5f}]')
                      for r in intervals if frozenset((r["first"], r["second"])) in selected_pairs))
    if supplemental:
        src = supplemental.relative_to(results).as_posix()
        model += f" · [Lượt riêng Group128Asym](../results/{src})"
        src = supplemental.with_name("paired_ci.csv").relative_to(results).as_posix()
        model_ci += f" · [CI ghép giữa hai lượt đã kiểm điều kiện](../results/{src})"
    return {"model": model, "model_ci": model_ci}


def write_report_tables(results: Path) -> None:
    blocks = (study_tables(results) | aligned_tables(results) |
              {"complexity": complexity_table(results)} | gpu_tables(results) | optional_gpu_tables(results))
    body = "\n\n".join(f"<!-- {key} -->\n{content}" for key, content in blocks.items())
    atomic_write_text(results / "bang_bao_cao.md", "# Bảng số liệu dùng trong báo cáo\n\n" + body + "\n")
