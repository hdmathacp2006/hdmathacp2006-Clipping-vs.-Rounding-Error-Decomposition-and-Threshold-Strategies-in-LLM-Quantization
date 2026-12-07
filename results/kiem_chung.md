# Kiểm chứng tái lập trên Windows · 06/12/2026

Checkout thử từ một repo Git tạm có cùng mã và dữ liệu, dùng `core.autocrlf=true`. Tệp `full-asym.json` có `i/lf w/lf attr/-text` và SHA-256 `d83804f2ec30609f984f2e20b086c86ab71385da6212b4c543e103d1dce9e92b`, khớp [manifest](../data/saved_runs/group_asym/gasym-20261206-160353/full-manifest.json).

- Venv Python 3.12.5 chỉ cài [requirements.txt](../requirements.txt). Pytest có 37 pass, 5 skip do thiếu Modal hoặc PyTorch, hết khoảng 22 giây.
- Venv có thêm PyTorch CPU và Modal có 42 pass trong khoảng 47 giây, gồm [đối chiếu bốn chiến lược NumPy–PyTorch](../tests/test_submission.py).
- `python scripts/run_all.py --config config.yaml` chạy xong hai lần trên checkout sạch sau 223 và 207 giây. Mỗi lần có 138 dòng kết quả. Năm cột xác định khớp bản local và khớp nhau sau khi bỏ thời gian và RSS. Hash SHA-256 trên năm cột là `0e232097745eb9f47c4dcbc787ef34dd9e31c1dd93b74ae879e347adc7931e30`. [Bảng bảy cột](ket_qua.csv)
- Báo cáo PDF có 8 trang A4. [Bảng dùng trong báo cáo](bang_bao_cao.md) được sinh từ CSV và dữ liệu GPU đã kiểm SHA-256.
- Lệnh ma trận Modal đã kiểm entrypoint. Đường khôi phục FP16/BF16 độc lập đã thử bằng một evaluator nhỏ trên CPU. Lượt full xác nhận Group128Asym đã sửa, BF16 và telemetry CUDA như ghi ở mục dưới. [Các lệnh pilot và full](../README.md)

## Kiểm chứng sau pilot Modal

Pilot `a3-final-20261206-232708` lưu đủ 11 cấu hình, mỗi cấu hình có 766 token. Reporter đọc danh sách phương án từ phần sweep đã đo và kiểm danh sách khai báo nếu snapshot có trường này. `run_all.py` chạy xong trong 243 giây, xuất 149 dòng tổng hợp. Pytest có 45 ca đạt. [Bảng pilot](matrix/a3-final-20261206-232708/pilot/format_comparison.csv) · [CI pilot](matrix/a3-final-20261206-232708/pilot/paired_ci.csv)

## Kiểm chứng lượt full · 07/12/2026

- Snapshot `a3-final-20261206-232708` khớp manifest SHA-256, SHA của mã nguồn local và SHA của launcher. Có 11 biến thể trên A100 80GB PCIe, 62 tài liệu, 298.876 token mỗi biến thể. [Manifest](../data/saved_runs/matrix/a3-final-20261206-232708/full/manifest.json)
- [Kết quả full](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv) và [CI](../results/matrix/a3-final-20261206-232708/full/paired_ci.csv) đã có; [bảng tổng hợp](ket_qua.csv) có 160 dòng. Lần lặp FP32 cho chênh NLL/token lớn nhất theo tài liệu bằng 0.
- Pilot chạy trên A100-SXM4-80GB; full chạy trên A100 80GB PCIe. Thời gian GPU-function của full là 1.566,98 giây. Pilot 73,91 giây thuộc cấu hình phần cứng khác, do đó dùng để kiểm pipeline. [Snapshot pilot](../data/saved_runs/matrix/a3-final-20261206-232708/pilot/matrix.json) · [Snapshot full](../data/saved_runs/matrix/a3-final-20261206-232708/full/matrix.json)

## Kiểm bản đóng gói trên checkout Windows sạch · 07/12/2026

- Giải nén ZIP và so từng tệp với workspace, sau đó tạo checkout thử với `core.autocrlf=true`. Cả snapshot full hiện tại và snapshot Asym lịch sử giữ byte gốc, kiểm manifest thành công. Các liên kết local trong báo cáo, README và bảng số liệu đều mở được.
- Với riêng `requirements.txt`, pytest có 40 pass và 5 ca tùy chọn bỏ qua trong khoảng 8 giây. `run_all.py` chạy ngoại tuyến trong 165 giây. Cả hai bản [bảng tổng hợp](ket_qua.csv) có 160 dòng và năm cột xác định giống nhau. SHA-256 của năm cột là `BA6B6D42285ACF7B32EE38A77D06D19E331434DFB4739390A408A11F94A71249`.

## Kiểm chứng fixture liền kề và bản ứng viên · 07/12/2026

- [Fixture](../data/blocks/parent.json) có 196 tensor, mỗi tensor 16 khối 512 trọng số BF16. Chọn phân vị trên 6 lớp và đo trên 22 lớp giữ lại. Group128 đối xứng INT4 chọn P99 và giảm 8,48% MSE chuẩn hóa so với P100 trên các khối giữ lại. [Bảng calibration](a3/block_calibration.csv)
- Bản ứng viên đã giải nén trong môi trường chỉ cài requirements.txt. Pytest có 49 ca đạt và 8 ca tùy chọn bỏ qua ở lượt kiểm sạch đầu tiên. Hai lượt CPU trên cùng bộ số liệu chạy trong 220 và 211 giây; mỗi lượt có 196 dòng. SHA-256 của năm cột xác định ở cả hai lượt khớp bản đóng gói: `5E2D440B48B1339BC026341683A11DF24211F6CCED34F1ADC219BA6F14799C3F`. [Bảng tổng hợp](ket_qua.csv)
- Đo thông lượng logic và đỉnh cấp phát CPU riêng cho khôi phục INT4, INT8, FP16 và BF16. [Số đo](a3/restore_benchmark.csv) · [Thông tin máy](a3/restore_host.csv)
- Packager chặn snapshot hỏng hoặc thiếu manifest, kiểm lại byte bên trong ZIP và giữ bản trước nếu phép kiểm thất bại. [Ba kiểm thử đóng gói](../tests/test_packaging.py)
- Hai entrypoint Modal mới đã kiểm cú pháp; ablation chạy qua mô hình nhỏ trên PyTorch CPU và kiểm khôi phục FP32. Chờ pilot/full CUDA cho số liệu ablation và benchmark native. [Giao thức](../report/protocol_gpu.md)

## Ablation full · 08/12/2026

Đã kiểm SHA-256 của snapshot `a3-ablation-20261207-233912`. Cả sáu cấu hình dùng cùng 62 tài liệu, 298.876 token, hash cửa sổ và A100-SXM4-80GB. Chạy lại FP32 khớp NLL/token của đối chứng ở từng tài liệu. [Sai số từng nhánh](ablation/a3-ablation-20261207-233912/full/model_error.csv) · [CI](ablation/a3-ablation-20261207-233912/full/paired_ci.csv)

## Kiểm tra native pilot · 08/12/2026

Lượt pilot đầu ghi nhận RMS logits tương đối của MinMax INT4 là 1,00363, vượt ngưỡng 0,08. Sau lượt này, phép đo so từng projection trên cùng activation thật, yêu cầu matmul dùng tích lũy FP32 và lưu cấu hình rớt kiểm tra với ô thời gian trống. Hai ca tiêm sai số trên CPU xác nhận cơ chế chặn ở cả cấp projection và cấp logits. [Log Modal](https://modal.com/apps/inurashi2k6/main/ap-brki7uiuXX9WqlTKhvrbe8) · [Kiểm thử](../tests/test_aligned_studies.py)

## Native full · 08/12/2026

SHA-256 của snapshot `a3-native-20261208-001437` đã được kiểm ở cả hai giai đoạn. Các hash mã nguồn, giao thức, launcher và cấu hình khớp giữa pilot và full. Pilot dùng A100 PCIe với bốn cửa sổ. Full dùng A100 SXM4 với tám cửa sổ, cùng batch, dtype và GPU giữa từng cặp packed–dense. MinMax INT4 vượt ngưỡng logits ở cả hai giai đoạn. Bảy cấu hình còn lại đạt, mỗi cấu hình được đo ba lượt ở full. [Pilot](native/a3-native-20261208-001437/pilot/inference.csv) · [Full](native/a3-native-20261208-001437/full/inference.csv) · [Log Modal full](https://modal.com/apps/inurashi2k6/main/ap-TSAzcBjZRd14D1ZLmvLqvh)
