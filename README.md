# A3 · Cắt biên hay làm tròn?

Nhóm 01 đo ảnh hưởng của cắt biên và làm tròn khi lượng tử hóa trọng số của Qwen3-1.7B-Base. Bốn cách chọn lưới lượng tử là MinMax, ACIQ-Laplace, Group128Asym và Group128 đối xứng. [Kết quả chính](results/a3/threshold_curves.png) thể hiện MSE theo ngưỡng, từng nguồn sai số và cực tiểu trên lưới đã đo.

## Chạy lại trên Windows PowerShell

Tại thư mục repo, chạy các lệnh sau. Python 3.12 hoặc 3.13 có thể dùng cho các gói đã ghim.

```powershell
py -3.12 -m venv .venv
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install -r requirements.txt
& $Python -m pytest -q
& $Python scripts/run_all.py --config config.yaml
```

Sau khi cài gói, lệnh kiểm thử và lệnh chạy lại dùng dữ liệu local. Lượt xác minh benchmark đầy đủ trên máy Windows mất khoảng 4 phút, gồm khởi tạo tiến trình riêng cho từng cỡ mẫu. Cỡ lớn nhất dùng gần 1 GiB RAM cho các mảng Python/NumPy. Trên máy ít RAM, giảm `analysis.complexity_sizes` và ghi lại cấu hình nếu so kết quả.

Lệnh chạy lại sinh [bảng kết quả 7 cột](results/ket_qua.csv), [bảng trích báo cáo](results/bang_bao_cao.md), đường quét, thí nghiệm nghịch, khoảng tin cậy và độ dốc log–log. Để so hai lượt, bỏ hai cột thời gian và RSS trước khi đối chiếu. Các số dấu phẩy động rất gần 0 có thể lệch ở vài bit cuối giữa nền tảng do thứ tự cộng.

## Chạy Modal khi cần ma trận mới

Chuẩn bị một lần cho tài khoản và volume:

```powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install modal
& $Python -m modal setup
& $Python -m modal run 'scripts/run_modal.py::main' --run-id a3-assets --stage prepare
```

Chạy pilot và kiểm kết quả trước khi chạy full. Dùng cùng run ID cho hai stage, hai thư mục kết quả được quản lý riêng.

```powershell
$Python = '.\.venv\Scripts\python.exe'
$RunId = 'a3-final-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $Python -m modal run 'scripts/run_modal.py::matrix' --run-id $RunId --stage pilot
& $Python scripts/run_all.py --config config.yaml
Import-Csv "results/matrix/$RunId/pilot/format_comparison.csv" | Format-Table
& $Python -m modal run 'scripts/run_modal.py::matrix' --run-id $RunId --stage full
& $Python scripts/run_all.py --config config.yaml
Import-Csv "results/matrix/$RunId/full/format_comparison.csv" | Format-Table
```

Ma trận dùng cùng checkpoint, tài liệu và cửa sổ cho FP32, FP16 lưu trữ, BF16 lưu trữ và cả bốn cách lượng tử INT4/INT8. Mỗi lượt ghi loại GPU, phiên bản gói, byte tệp và thời gian khôi phục trọng số. Thời gian forward mô tả suy luận bằng tensor đã khôi phục về FP32.

## Báo cáo và đóng gói

- [Báo cáo PDF](report/bao_cao.pdf), [nguồn Markdown](report/bao_cao.md), [dự đoán](report/du_doan.md), [phân công](report/phan_cong.md) và [bàn giao kỹ thuật](PROJECT_HANDOFF.md).
- Các snapshot dưới `data/saved_runs/` được giữ nguyên byte để kiểm SHA-256. [Nguồn dữ liệu và giấy phép](data/SOURCE_AND_LICENSE.md).
- Lệnh đóng gói tạo file `doan-A3-01.zip` cạnh repo, chứa thư mục gốc `doan-A3-01/`.

```powershell
& '.\.venv\Scripts\python.exe' scripts/package_submission.py
```


Để xuất lại PDF sau khi cập nhật số liệu, cài thêm `Markdown` rồi chạy trình xuất với Chrome hiện có. Bước xuất PDF độc lập với bài kiểm tái lập CPU.

```powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install Markdown
& $Python scripts/render_report.py --browser 'C:\Program Files\Google\Chrome\Application\chrome.exe'
```
