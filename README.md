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

Pipeline dùng dữ liệu có sẵn trong repo, có phép đo lại thời gian theo cấu hình và máy sử dụng. Kết quả ở [`results/ket_qua.csv`](results/ket_qua.csv) và [`results/tv3/`](results/tv3). Nếu chỉ cần tái lập phần CPU, có thể dừng ở đây.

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
* [Phân công](report/phan_cong.md) ghi các phần đang chờ người phụ trách. CPU chạy đủ bốn chiến lược trên fixture và sinh lại kết quả cấp mô hình từ snapshot đã lưu. Ma trận GPU có lệnh riêng bên dưới.
* [Chuẩn bị bảo vệ TV3](report/bao_ve_tv3.md) và [nguồn dữ liệu](data/SOURCE_AND_LICENSE.md).

## Chạy ma trận bốn chiến lược trên Modal

Từ checkout đã cài CPU và Modal trong PowerShell, dùng một run ID mới. Ma trận chạy bốn chiến lược ở INT4 và INT8, FP16 lưu trữ, cùng một tham chiếu FP32. Pilot giới hạn cửa sổ đánh giá. Chạy full sau khi pilot thành công.

```powershell
$python = '.\.venv\Scripts\python.exe'
$runId = 'a3-matrix-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $python -m modal run 'scripts/run_modal.py::main' --run-id $runId --stage prepare
if ($LASTEXITCODE -ne 0) { throw 'Chuẩn bị Modal thất bại.' }
& $python -m modal run 'scripts/run_modal.py::matrix' --run-id $runId --stage pilot
if ($LASTEXITCODE -ne 0) { throw 'Pilot thất bại.' }
& $python -m modal run 'scripts/run_modal.py::matrix' --run-id $runId --stage full
if ($LASTEXITCODE -ne 0) { throw 'Lượt đầy đủ thất bại.' }
& $python scripts/run_all.py --config config.yaml
if ($LASTEXITCODE -ne 0) { throw 'Sinh báo cáo thất bại.' }
Get-Content ".\results\matrix\$runId\full\format_comparison.csv"
```

Snapshot ma trận nằm trong `data/saved_runs/matrix/<run-id>/<stage>/`. Cặp lambda đã xác minh vẫn được đọc riêng. Báo cáo nguồn ở [report/bao_cao.md](report/bao_cao.md).

## Chọn ngưỡng theo SSE đầu ra lớp

Thí nghiệm giữ lượng tử đối xứng INT4 theo tensor và đối chiếu ba quy tắc chọn ngưỡng. Histogram dùng λ=5 theo cấu hình hiện tại. Hai quy tắc còn lại dùng cùng lưới phân vị có thêm cạnh do Histogram chọn. Một quy tắc chọn SSE trọng số thấp nhất, quy tắc kia chọn SSE đầu ra lớp thấp nhất.

Calibration lấy 8 cửa sổ từ WikiText-2 train đã ghim revision. Mỗi cửa sổ 128 token và lấy 16 vị trí để tính SSE đầu ra theo lớp. Activation giữ nguyên độ chính xác. Evaluator dùng WikiText-2 test và chung một tham chiếu FP32 cho ba biến thể.

```powershell
Set-Location -LiteralPath 'C:\Year 3\PPS4DS\a3-code-skeleton'
$env:PYTHONUTF8 = '1'
$python = '.\.venv\Scripts\python.exe'
$runId = 'output-clip-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $python -m modal run 'scripts/run_modal.py::main' --run-id $runId --stage prepare
if ($LASTEXITCODE -ne 0) { throw 'Chuẩn bị dữ liệu trên Modal thất bại.' }
& $python -m modal run 'scripts/run_modal.py::output_clip' --run-id $runId --stage pilot
if ($LASTEXITCODE -ne 0) { throw 'Pilot thất bại.' }
& $python -m scripts.analyze_output_clip "data/saved_runs/output_clip/$runId/pilot"
if ($LASTEXITCODE -ne 0) { throw 'Snapshot pilot không qua kiểm tra.' }
```

Sau khi pilot thành công, chạy full trong cùng cửa sổ:

```powershell
& $python -m modal run 'scripts/run_modal.py::output_clip' --run-id $runId --stage full
if ($LASTEXITCODE -ne 0) { throw 'Lượt full thất bại.' }
& $python -m scripts.analyze_output_clip "data/saved_runs/output_clip/$runId/full"
if ($LASTEXITCODE -ne 0) { throw 'Snapshot full không qua kiểm tra.' }
& $python scripts/run_all.py --config config.yaml
```

Trong `results/output_clip/<run-id>/full/`, bảng `comparison.csv` chứa perplexity, SSE trọng số và SSE đầu ra. `threshold_sweep.csv` chứa từng cạnh cho từng ma trận. `selected_thresholds.csv` ghi ngưỡng của ba quy tắc và `paired_ci.csv` ghi chênh lệch NLL/token với CI bootstrap ghép cặp theo tài liệu.
