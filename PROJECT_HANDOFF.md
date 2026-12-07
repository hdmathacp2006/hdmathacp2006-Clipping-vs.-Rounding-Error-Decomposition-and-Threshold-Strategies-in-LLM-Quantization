# Bàn giao kỹ thuật A3 · Nhóm 01

Đồ án tách clipping và rounding trong lượng tử hóa trọng số Qwen3-1.7B-Base. Checkpoint, WikiText-2, tensor đích, seed và lưới nằm trong [config.yaml](config.yaml). [README](README.md) có lệnh chạy local và Modal.

## Đường gọi hiện tại

| Phần | Tệp và nguồn |
| --- | --- |
| Bốn phương án | [Registry](src/strategies.py) · [NumPy/Torch](src/ops.py) · [SSE/MSE](src/quantize.py) |
| Tái lập CPU | [run_all.py](scripts/run_all.py) · [Mẫu BF16 căn khối](data/blocks/parent.json) · [Quét và CI theo lớp](src/block_studies.py) · [Benchmark restore](src/restoration_benchmark.py) |
| So chất lượng | [Ma trận 11 cấu hình đã lưu](results/matrix/a3-final-20261206-232708/full/format_comparison.csv) · [CI ghép cặp](results/matrix/a3-final-20261206-232708/full/paired_ci.csv) |
| Thí nghiệm Modal bổ sung | [Giao thức](report/protocol_gpu.md) · [Ablation](src/interventions.py) · [Fused kernel](src/native_kernel.py) · [Gate logits/timing](src/native_evaluation.py) · [Replay từ snapshot](src/study_reporting.py) |
| Bản nộp | [Bảng tổng hợp](results/ket_qua.csv) · [Báo cáo](report/bao_cao.md) · [Đóng gói và kiểm SHA](scripts/package_submission.py) |

## Cách đọc kết quả

- [Hình chính](results/a3/block_threshold_curves.png) dùng các khối liền kề. Chọn ngưỡng trên 6 lớp, đánh giá trên 22 lớp khác. [Ngưỡng chọn](results/a3/block_calibration.csv) và [CI vị trí cực tiểu](results/a3/block_threshold_ci.csv) tách rõ hai vai trò.
- [Ma trận đã lưu](results/matrix/a3-final-20261206-232708/full/format_comparison.csv) lượng tử trọng số, khôi phục FP32 rồi forward. Cặp λ và fixture stride từng dùng được ghi ở [phụ lục lịch sử](report/lambda.md).
- [Ablation full](results/ablation/a3-ablation-20261207-233912/full/model_error.csv) và [CI ghép cặp](results/ablation/a3-ablation-20261207-233912/full/paired_ci.csv) đã xác minh. [Native full](results/native/a3-native-20261208-001437/full/inference.csv) ghi 7 cấu hình packed đạt, đều chậm hơn dense BF16 ghép cặp. MinMax INT4 bị loại ở cổng logits và để trống timing. [Lệnh chạy](README.md)
- [Phân công](report/phan_cong.md), [câu bảo vệ](report/bao_ve.md) và [kiểm chứng](results/kiem_chung.md) nêu người chịu trách nhiệm, số liệu nguồn và các điều kiện để đóng gói.

## Mốc duyệt bản nộp

Kiểm cùng kết quả xác định hai lượt CPU, bộ test, SHA snapshot từ bên trong ZIP và nguồn số trong PDF/Markdown. Đúng một kết quả chính. Báo cáo tối đa 12 trang, trong đó §§3–5 ít nhất nửa số trang. Tên tệp `01_A3.zip`, gốc `doan-A3-01/`. Kết luận về kernel và tác động riêng clipping/rounding chỉ được chốt sau full tương ứng.
