# A3 · Cắt biên hay làm tròn?

Nhóm 01 đo sai số lượng tử hóa trọng số của [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1). Hình chính của thí nghiệm TV3 là [đường cong MSE theo ngưỡng INT4](results/tv3/threshold_curve.png). Cực tiểu trên lưới phân vị nằm tại P99,5 của 8.192 trọng số lấy từ lớp 0, k_proj.

## Chạy lại từ đầu bằng Windows PowerShell

Chạy từng khối theo thứ tự. Kiểm tra lỗi trước khi chuyển sang bước tiếp theo. Các lệnh dưới đây gọi trực tiếp Python trong `.venv`, nên không cần chạy `Activate.ps1`.

### 1. Kiểm tra công cụ, clone repo và cài gói CPU

Mở PowerShell. Cần **Git for Windows** và **Python 3.12 kèm Python Launcher**. Nếu `git --version` hoặc `py -3.12 --version` báo lỗi, cài công cụ tương ứng rồi mở lại PowerShell. Dùng thư mục clone mới khi muốn chạy lại từ đầu.

```powershell
git --version
py -3.12 --version

$repoDir = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'a3-qwen17b-repro'
git clone --branch main https://github.com/hdmathacp2006/hdmathacp2006-Clipping-vs.-Rounding-Error-Decomposition-and-Threshold-Strategies-in-LLM-Quantization.git "$repoDir"
if ($LASTEXITCODE -ne 0) { throw 'Clone thất bại. Kiểm tra quyền truy cập hoặc chọn thư mục mới.' }
Set-Location -LiteralPath "$repoDir"
git rev-parse HEAD

py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Không tạo được môi trường Python 3.12.' }
$python = Join-Path (Get-Location).Path '.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Cài gói CPU thất bại.' }
```

### 2. Kiểm thử và sinh bảng CPU

```powershell
& $python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Kiểm thử thất bại.' }
& $python scripts/run_all.py --config config.yaml
if ($LASTEXITCODE -ne 0) { throw 'Pipeline CPU thất bại.' }

Get-Content .\results\ket_qua.csv -TotalCount 5
Get-ChildItem .\results\tv3
```

Pipeline dùng dữ liệu có sẵn trong repo, chạy khoảng 35–40 giây trên máy phát triển Windows. Kết quả ở [`results/ket_qua.csv`](results/ket_qua.csv) và [`results/tv3/`](results/tv3). Nếu chỉ cần tái lập phần CPU, có thể dừng ở đây.

### 3. Đăng nhập Modal và chuẩn bị dữ liệu

Cần tài khoản Modal có quyền chạy A100-80GB. GPU có thể phát sinh phí ngay từ pilot. Lệnh `prepare` tải checkpoint Qwen3-1.7B-Base và WikiText vào volume của tài khoản Modal.

```powershell
& $python -m pip install modal==1.5.3
if ($LASTEXITCODE -ne 0) { throw 'Cài Modal CLI thất bại.' }
& $python -m modal setup
if ($LASTEXITCODE -ne 0) { throw 'Thiết lập tài khoản Modal thất bại.' }

$runId = 'tv3-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$pairDir = Join-Path 'data\saved_runs\lambda_pair' $runId
Write-Host "Run ID: $runId"
& $python -m modal run 'scripts/run_modal.py::main' --run-id $runId --stage prepare
if ($LASTEXITCODE -ne 0) { throw 'Chuẩn bị dữ liệu trên Modal thất bại.' }
```

### 4. Chạy pilot rồi chạy đầy đủ

Mỗi lệnh `lambda_pair` chạy INT4 hai lần, lần lượt với λ=1 và λ=5. Pilot vẫn quét cả 196 ma trận và chỉ đánh giá trên một phần nhỏ WikiText. Dùng cùng checkout, cấu hình và run ID cho cả hai giai đoạn.

```powershell
& $python -m modal run 'scripts/run_modal.py::lambda_pair' --run-id $runId --stage pilot
if ($LASTEXITCODE -ne 0) { throw 'Pilot thất bại. Xem mục chạy tiếp bên dưới.' }
& $python -m scripts.analyze_pair "$pairDir" --stage pilot
if ($LASTEXITCODE -ne 0) { throw 'Pilot không ghép được dữ liệu đánh giá.' }
```

Chạy khối sau khi pilot ghép được khóa tài liệu, cửa sổ, số token và đối chứng FP32.

```powershell
& $python -m modal run 'scripts/run_modal.py::lambda_pair' --run-id $runId --stage full
if ($LASTEXITCODE -ne 0) { throw 'Lượt đầy đủ thất bại. Xem mục chạy tiếp bên dưới.' }
& $python -m scripts.analyze_pair "$pairDir" --stage full
if ($LASTEXITCODE -ne 0) { throw 'Hai lượt đầy đủ không ghép được.' }
& $python scripts/run_all.py --config config.yaml
if ($LASTEXITCODE -ne 0) { throw 'Tái sinh bảng kết quả thất bại.' }

Get-ChildItem -LiteralPath "$pairDir"
Get-Content ".\results\tv3\$runId\full\uncertainty_ci.csv"
Get-Content ".\results\tv3\$runId\full\sensitivity_and_budget.csv"
```

Hai JSON và manifest có SHA-256 nằm trong `$pairDir`. `uncertainty_ci.csv` ghi chênh NLL/token giữa λ=5 và λ=1 cùng CI 95% theo tài liệu. `sensitivity_and_budget.csv` ghi perplexity, thời gian forward, dung lượng tệp và GPU-function hours cho mỗi lượt. Chi phí hóa đơn lấy từ Modal.

### Chạy tiếp sau khi đóng PowerShell hoặc gián đoạn

Mở PowerShell tại repo đã clone. Thay giá trị mẫu của `$runId` bằng mã in ở bước 3 và chọn đúng `pilot` hoặc `full`.

```powershell
Set-Location -LiteralPath (Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'a3-qwen17b-repro')
$python = Join-Path (Get-Location).Path '.venv\Scripts\python.exe'
$runId = 'tv3-YYYYMMDD-HHMMSS'
$stage = 'full'
$pairDir = Join-Path 'data\saved_runs\lambda_pair' $runId

Get-ChildItem -LiteralPath "$pairDir" -ErrorAction SilentlyContinue
```

Nếu mới có JSON của λ=1, chạy tiếp λ=5. Nếu mới có JSON của λ=5, thay `--weight 5` bằng `--weight 1`. Nếu chưa có JSON nào ở giai đoạn đang xét, bỏ tham số `--weight` để chạy cả cặp. Nếu đã có cả hai JSON và manifest, chạy trực tiếp lệnh phân tích. Dùng run ID mới cho một phép chạy mới hoàn toàn.

```powershell
& $python -m modal run 'scripts/run_modal.py::lambda_pair' --run-id $runId --stage $stage --weight 5
if ($LASTEXITCODE -ne 0) { throw 'Chạy tiếp trên Modal thất bại.' }
& $python -m scripts.analyze_pair "$pairDir" --stage $stage
```

## Đọc kết quả đúng phạm vi

* Dòng fixture của TV3 đo **MSE trên trọng số**. Dòng WikiText có chữ archived tổng hợp 11 cấu hình đã lưu và đã kiểm SHA-256. Với dữ liệu cũ, elapsed time gồm cả công việc của evaluator; variant_bytes chỉ phản ánh tệp biến thể đã ghi. Baseline FP32 thiếu số byte trong snapshot cũ. Các cột trống biểu thị chưa có phép đo tương ứng.
* Lượt Modal mới ghi thời gian forward riêng và dung lượng toàn bộ trọng số bằng byte của tệp thực. INT4 gồm tệp biến thể và phần trọng số chưa lượng tử hóa. Suy luận dùng trọng số đã giải lượng tử sang FP32. Các file trọng số tạm nằm trong worker; JSON chứa kích thước đã đo.
* [Phân công](report/phan_cong.md) ghi các phần đang chờ người phụ trách. CPU mặc định tái lập TV3 và đọc kết quả lưu của các cấu hình khác. Việc chạy mới toàn bộ bốn chiến lược phụ thuộc phần triển khai MinMax và ACIQ, hai hàm này còn TODO trong src/strategies.py. Group128 (TV4) đã có trong src/quantize.py và src/strategies.py.
* [Chuẩn bị bảo vệ TV3](report/bao_ve_tv3.md) và [nguồn dữ liệu](data/SOURCE_AND_LICENSE.md).

## TV4 · Lượng tử hóa theo nhóm G

`run_all.py` gọi `src/tv4_studies.py` và ghi vào [`results/tv4/`](results/tv4):

* `group_size_sweep.csv`, `group_size.png`: MSE clip, round, cross đo trực tiếp cho G từ 1 đến n trên 3 phân phối tổng hợp và mẫu k_proj. G = n là MinMax per-tensor. Cột `theory_ratio` so với mô hình nhiễu đều; `b_eff = b + scale_bits·K/n`.
* `group_size_knee.csv`: G nhỏ nhất mà việc giảm một nửa G còn lợi hơn thêm một bit mã.
* `group_vs_clip.csv`: MinMax per-tensor, histogram, `group128_quant` và `group128_clip` (cắt biên tối ưu MSE theo từng nhóm).
* `outlier_density.csv`, `outlier_density_switch.csv`: mật độ ngoại lai 10σ mỗi nhóm mà Group128 bắt đầu thua histogram.
* `scale_precision.csv`: sai số khi lưu scale ở float32, float16, bfloat16.

Scale của nhóm lưu theo `quantization.scale_dtype` (mặc định `float16`). Snapshot `qwen1p7b-b2` tạo lúc scale còn lưu float32. Chạy GPU riêng từng biến thể TV4, mỗi lệnh một `run_id`:

```powershell
foreach ($s in 'group128_quant', 'group128_clip', 'group32_quant', 'group64_quant', 'group256_quant') {
    & $python -m modal run 'scripts/run_modal.py::main' --run-id "tv4-$s" --strategy $s --stage all
    if ($LASTEXITCODE -ne 0) { throw "Chạy GPU $s thất bại." }
}
```

