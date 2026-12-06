# Bàn giao kỹ thuật A3 · Nhóm 01

Đồ án tách sai số clipping và rounding của lượng tử hóa trọng số. Mô hình Qwen3-1.7B-Base, WikiText-2, tensor đích, seed và lưới đều nằm trong [config.yaml](config.yaml). Đọc [báo cáo](report/bao_cao.md) để lấy công thức, giả thuyết và diễn giải. [README](README.md) có lệnh PowerShell từ đầu.

## 1. Các đường gọi

| Mục đích | Đường gọi và tệp |
| --- | --- |
| Mã của bốn thành viên | [Registry](src/strategies.py), [hợp đồng](src/strategy.py), [TV1](src/tv1_minmax.py), [TV2](src/tv2_aciq.py), [TV3](src/tv3_group128_asym.py), [TV4](src/tv4_group128.py). |
| Lượng tử, giải lượng tử và SSE | [Backend NumPy/Torch](src/ops.py), [QuantResult và ErrorBreakdown](src/quantize.py), [Safetensors codec](src/checkpoint.py). |
| Tái lập CPU | [run_all.py](scripts/run_all.py) gọi fixture, percentile, độ phức tạp, thí nghiệm nghịch và replay snapshot. [Thí nghiệm](src/experiments.py) · [Thí nghiệm có kiểm soát](src/controlled_studies.py). |
| Tái lập Modal | [run_modal.py](scripts/run_modal.py) có prepare, matrix, lambda_pair, group_asym. [Evaluator](src/evaluator.py) kiểm cửa sổ và đo NLL/token. |
| Đối chiếu GPU | [Reporter](src/reporting.py) kiểm SHA-256 mỗi snapshot; [CI ghép cặp](src/model_comparisons.py) kiểm môi trường và ghép ID tài liệu. |
| Bàn giao | [Bảng bảy cột](results/ket_qua.csv), [bảng cho báo cáo](results/bang_bao_cao.md), [phân công](report/phan_cong.md), [script ZIP](scripts/package_submission.py). |

## 2. Nguồn số liệu

- Đường trả lời chính cho A3 là [threshold_curves.png](results/a3/threshold_curves.png). Cực tiểu có nghĩa trong lưới và trong fixture. Mốc Group128Asym `threshold` là nửa độ rộng miền nhóm trung bình; điểm đo cắt biên dùng biên thực sau khi làm tròn zero-point.
- Ma trận chính [`a3-final-20261206-232708`](results/matrix/a3-final-20261206-232708/full/format_comparison.csv) chạy đủ 11 cấu hình trên cùng A100 80GB PCIe, 62 tài liệu và 298.876 token. [CI ghép cặp](results/matrix/a3-final-20261206-232708/full/paired_ci.csv) · [Snapshot](data/saved_runs/matrix/a3-final-20261206-232708/full/matrix.json)
- [Ma trận cũ](results/matrix/matrix-20261206-160353/full/format_comparison.csv) và [lượt Asym INT4 riêng](results/group_asym/gasym-20261206-160353/full/format_comparison.csv) lưu bằng chứng lịch sử. Tài liệu [thí nghiệm λ](report/lambda.md) ghi riêng kết quả Histogram phụ.
- Phần sai khác dấu phẩy động đo trên fixture và ca stress được triển khai độc lập với PPL. Độ lặp FP32, thời gian restore và peak CUDA là metric của lượt Modal mới. Thời gian forward lưu chỉ áp dụng cho đường suy luận FP32 sau giải lượng tử.

## 3. Mốc nghiệm thu theo rubric

| Ưu tiên | Kiểm khi bàn giao | Bằng chứng |
| --- | --- | --- |
| P0 / T5 | Checkout Windows giữ nguyên byte. Kiểm thử và chạy CPU hai lần. Bảy cột và nguồn báo cáo có mặt. | [Quy tắc Git](.gitattributes) · [Source CSV](results/ket_qua.csv). |
| P1 / T2–T3 | Đọc giao thức trước khi chạy, xác định đổi hạng qua CI, diễn giải mức độ ngoại lai. So MSE rồi so NLL. | [Dự đoán](report/du_doan.md) · [Bảng quyết định](results/a3/decision_table.csv) · [Quét đổi hạng](results/a3/outlier_reversal_summary.csv) · [CI cấp mô hình](results/matrix/a3-final-20261206-232708/full/paired_ci.csv). |
| P2 / T1–T4 | Kiểm parity, cận nửa bước và epsilon. Đối chiếu thời gian/RSS/cấp phát với lý thuyết; ghi chi phí tệp. | [Kiểm thuật toán](tests/test_numerics.py) · [Định dạng float](results/a3/float_storage.csv) · [Độ dốc](results/tv3/complexity_slopes.csv). |
| GPU full | Đã khớp SHA-256 của snapshot, mã nguồn và launcher. Đủ 11 cấu hình, cùng token và có telemetry. | [Ma trận full](results/matrix/a3-final-20261206-232708/full/format_comparison.csv) · [Nhật ký kiểm chứng](results/kiem_chung.md). |
