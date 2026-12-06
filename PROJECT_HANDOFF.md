# Bàn giao dự án A3 · Cắt biên hay làm tròn?

Tài liệu này dành cho người hoặc agent tiếp tục dự án từ Git. Đọc từ mục 1 đến mục 5 trước khi sửa code. Dùng mục 6 đến mục 11 để kiểm định số liệu, chuẩn bị nộp và bảo vệ. Đây là tài liệu kỹ thuật nội bộ. Bản nộp của nhóm nằm trong [report/bao_cao.md](report/bao_cao.md) và [report/bao_cao.pdf](report/bao_cao.pdf).

## 1. Dự án nào, câu hỏi nào?

- **Đề tài A3, nhóm 01, môn Phương pháp số cho Khoa học Dữ liệu.** Câu hỏi chính là khi giảm ngưỡng $c$, clipping và rounding thay đổi ra sao, nguồn nào chi phối ở từng vùng, và tổng MSE đạt cực tiểu tại đâu trên lưới phân vị đã quét. Hình chính là đường cong sai số theo ngưỡng. PPL cho biết ảnh hưởng lên mô hình.
- Repo làm việc là [a3-code-skeleton trên GitHub](https://github.com/hdmathacp2006/hdmathacp2006-Clipping-vs.-Rounding-Error-Decomposition-and-Threshold-Strategies-in-LLM-Quantization). Checkout cũ có chữ Qwen3-14B trong tên thư mục từng dùng làm nguồn hạ tầng. Kết quả nộp dùng **Qwen3-1.7B-Base** theo [config.yaml](config.yaml). Kiểm tra `git remote -v` và `git rev-parse HEAD` nếu thấy code khác với tài liệu.
- **Bốn phương án chính thức** là MinMax của TV1, ACIQ-Laplace của TV2, Clip-Weighted Histogram MSE của TV3 và Group128 của TV4. TV3 là Phước Hùng. Đọc [phân công chính thức của repo](report/phan_cong.md); danh sách phân công chi tiết ngoài repo là `phan_cong_chi_tiet.md`. Tách người phụ trách, người hỗ trợ triển khai và người duyệt khi cập nhật đóng góp.
- Phạm vi là lượng tử hóa **trọng số** của một checkpoint cố định, giữ tập đánh giá cố định. PP1–PP3 dùng một scale mỗi tensor. PP4 chia scale theo nhóm. So định dạng lưu trữ bằng **FP32 đối chứng + FP16 + INT8 đối xứng + INT4**. Các cấu hình INT4 của từng selector thuộc cùng một chế độ định dạng.
- Thí nghiệm chọn ngưỡng theo SSE đầu ra lớp đã bị loại khỏi nhánh hiện hành bằng commit `6d6e4bf`. Phép thử đó cải thiện mục tiêu cục bộ khi hiệu chuẩn nhưng PPL test thua Histogram. Code, cấu hình, test, báo cáo riêng và snapshot của nó đã rời cây dự án. Kết quả cũ còn truy được từ lịch sử nếu thật sự cần kiểm toán.

**Tài liệu thầy để đối chiếu** `MoTa_Do_An_Cuoi_Ky_24TTH_TN (1).pdf`. Mục 2.1 trang 5 quy định hướng A và A3. Mục 3–5 quy định sản phẩm, cấu trúc và tái lập. Mục 6.2–6.8 là rubric, điều kiện được chấm và câu hỏi bảo vệ. Mục 8 là checklist nộp bài. Hai tài liệu gốc trên được cung cấp riêng, không nằm trong repo. Các mục dưới đây ghi lại yêu cầu áp dụng, bằng chứng hiện có và điều còn cần xác nhận. Mức *Xuất sắc* do giảng viên chấm.

## 2. Dữ liệu và ba mức kết quả

| Mức | Dữ liệu và quy trình | Dùng để trả lời |
|---|---|---|
| **Fixture CPU thật** | `data/tv3/weights.npy` chứa 8.192 giá trị của `model.layers.0.self_attn.k_proj.weight`. Tensor nguồn BF16 có shape $1024\times2048$, lấy mỗi phần tử thứ 256 theo thứ tự flatten, tương đương 8 mẫu mỗi hàng gốc. `parent.json` ghi nguồn, revision, byte range và SHA-256. Giữ hai ca `original` và `outlier`, ca thứ hai nhân 10 đúng một phần tử `argmax(abs(w))` và giữ dấu. | Giải thích cơ chế, tìm cực tiểu theo lưới, thử điều kiện có kiểm soát, chạy lại trên CPU. **Phân vị của fixture là phân vị của mẫu này.** |
| **Dữ liệu tạo có kiểm soát** | Benchmark dùng NumPy normal theo seed. Bảng quyết định dùng mẫu Laplace, 5 seed, cùng thứ tự chỉ số giữa các phương án. Các chế độ thay một tỷ lệ phần tử bằng biên độ theo độ lệch chuẩn mẫu gốc. Thí nghiệm nghịch đưa tensor lên đúng lưới P100. | Đảo hạng, đo ảnh hưởng tail và lớp lưới, hồi quy chi phí, mô phỏng độ bao phủ. Ngưỡng chuyển áp dụng cho thiết kế đã đo. |
| **Đánh giá toàn mô hình trên Modal** | `Qwen/Qwen3-1.7B-Base` revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`, WikiText-2 raw test từ `Salesforce/wikitext` revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Nhắm 28 lớp × 7 ma trận `q/k/v/o_proj` và `gate/up/down_proj`, tổng 196. INT4/8 đổi các ma trận này. Các trọng số còn lại giữ trong phần lưu chung. | So PPL, logits L2, thời gian forward và byte tệp trên cùng mô hình, cùng tập đánh giá. Đối chứng của hướng A là **FP32**. |

Nguồn dữ liệu và giấy phép nằm ở [data/SOURCE_AND_LICENSE.md](data/SOURCE_AND_LICENSE.md), [data/tv3/README.md](data/tv3/README.md) và [data/tv3/parent.json](data/tv3/parent.json). File `data/fixture/.gitkeep` giữ cấu trúc cũ. Đường dẫn fixture được chọn từ `paths.fixture` trong config, hiện là `data/tv3`. Trọng số toàn mô hình và parquet được tải ở bước chuẩn bị, còn chạy CPU đọc fixture và snapshot đã lưu.

## 3. Toán học thống nhất của bốn phương án

### 3.1 Lượng tử hóa và đo sai số

Với một trọng số $w_i$, ngưỡng $c_i$, $q_{\max}=2^{b-1}-1$, zero-point 0 và bước $\Delta_i=c_i/q_{\max}$, pipeline tính:

```text
clipped_i = clamp(w_i, -c_i, c_i)
code_i    = clamp(round_to_nearest_even(clipped_i / step_i), -qmax, qmax)
restored_i = code_i * step_i
e_clip    = w_i - clipped_i
e_round   = clipped_i - restored_i
e_total   = w_i - restored_i
```

INT4 dùng $q_{\max}=7$, INT8 dùng $127$. Nhóm/tensor toàn 0 có mã và trọng số tái tạo bằng 0. `ErrorBreakdown` tích lũy $N,\sum e_C^2,\sum e_R^2,2\sum e_Ce_R,\sum e_D^2$ và số phần tử clipped. Mỗi MSE chia $N$, kể cả clipping. Khi gộp nhiều tensor/nhóm, cộng **SSE và $N$** trước khi chia. Padding của nhóm cuối không vào phép đo. Lưới đối xứng biểu diễn hai đầu mút nên tích chéo trong số học chính xác bằng 0. Dùng hạng chéo và `identity_residual` để kiểm sai số số học, không sửa số đo thủ công.

Bộ lượng tử Float64 phục vụ nghiên cứu MSE trọng số. Trên GPU, số nguyên được lưu và khôi phục vào mô hình để forward. Scale Group128 được lưu **FP32** trong codec hiện tại. Khi trình bày mức sử dụng bit, tính từ số tệp thực đo và số trọng số tương ứng. Tách số byte của fixture, tệp biến thể, phần giữ nguyên và dung lượng toàn bộ trọng số. [Lõi lượng tử](src/quantize.py) · [Backend](src/ops.py) · [Codec](src/checkpoint.py)

### 3.2 Bốn bộ chọn ngưỡng

| Phương án | Định nghĩa | Ca cần giải thích |
|---|---|---|
| **MinMax** | $c=\max_i\lvert w_i\rvert$ trên từng tensor. (C$c$=0), toàn bộ sai số int đến từ rounding trong số học chính xác. | Một outlier quyết định bước lượng tử chung. P100 là điểm MinMax trên đường quét. |
| **ACIQ-Laplace** | $s=\operatorname{mean}\lvert w\rvert$. Với $W\sim\operatorname{Laplace}(0,s)$, clipping kỳ vọng là $2s^2e^{-c/s}$. Cộng proxy rounding $c^2/(12q_{\max}^2)$. Đặt $u=c/s$, nghiệm dương duy nhất của $ue^u=12q_{\max}^2$ do $ue^u$ tăng trên $u\ge0$. Code chia đôi ở dạng log, trả $c=\min(us,\max\lvert w\rvert)$. | Đây là nghiệm của **mô hình xấp xỉ**. So riêng clipping và rounding proxy với MSE thật. INT8 có thể chạm P100 khi biên phân tích vượt cực đại. Outlier nặng làm giả định đuôi Laplace lệch. |
| **Clip-Weighted Histogram MSE** | Histogram $\lvert w\rvert$ có $B$ bin đều. Với cạnh $c_j$, dùng số đếm và tâm bin: $N\widehat C=\sum_{r>j}h_r(m_r-c_j)^2$, $N\widehat R=\sum_{r\le j}h_r\,\Delta_j^2/12$. Ba suffix sum cho số đếm, moment bậc 1 và bậc 2. Chọn cạnh tối thiểu $\lambda\widehat C+\widehat R$. | $\lambda=5$ là cấu hình chính, $\lambda=1$ là đối chứng. Hai cạnh đổi thứ hạng khi phần tăng rounding chia phần giảm clipping vượt qua trọng số phạt tương ứng. $\lambda=5$ thắng 1 về NLL trong run ghép cặp, chưa có khẳng định tối ưu toàn bộ $\lambda$ trên test. Ghi riêng khoảng cách đến oracle thực trên cùng lưới. |
| **Group128** | Chia tensor flatten thành $K=\lceil N/G\rceil$ nhóm liên tiếp, $G=128$; $c_g=\max_{i\in I_g}\lvert w_i\rvert$; mỗi nhóm dùng $\Delta_g=c_g/q_{\max}$. Trên đường quét, giữ $G$ và đo $c_g(p)=Q_p(\lvert w_{I_g}\rvert)$ từng nhóm. Trên quét cỡ nhóm, giữ P100. | Mỗi nhóm có scale riêng nên outlier chỉ chi phối bước lượng tử nhóm của nó. Nếu mọi nhóm có cùng cực đại, so với MinMax toàn tensor sẽ cùng lưới. Nhóm nhỏ lưu nhiều scale hơn. Chỉ số threshold của Group128 thường là **trung bình các ngưỡng nhóm**, không dùng như một scale chung. |

Nguồn cơ chế là [src/strategies.py](src/strategies.py). Phần tham chiếu bài báo cho ACIQ là [Banner và cộng sự, NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/file/c0a62e133894cdce435bcb4a5df1db2d-Paper.pdf). Mô hình dùng ở đây áp dụng ý tưởng Laplace cho trọng số.

### 3.3 Các đồ thị cần giữ để trả lời A3

1. **Quét phân vị per-tensor** cho INT4 và INT8. Vẽ $C,R,D$ theo $c$ và đánh dấu ngưỡng PP1–PP3 cùng cực tiểu thực đo. Ba quy tắc cùng một quantizer, nên chia sẻ đường cong trên cùng tensor.
2. **Quét phân vị trong Group128** cho INT4 và INT8. Trục $p$ biểu thị một bộ ngưỡng $\{c_g$p$\}$ trên toàn tensor. Vẽ $C(128,p),R(128,p),D(128,p)$, đánh dấu P100 và cực tiểu trên lưới.
3. **Quét $\lambda$** là phân tích bổ sung. Đường $C_\lambda,R_\lambda,D_\lambda$ được đo tại ngưỡng do selector chọn. Đường $\widehat J_\lambda$ là điểm ước lượng để chọn ngưỡng. $\lambda C+R$ là mục tiêu có trọng số và $C+R$ là tổng MSE lý tưởng. Giữ đúng tên các cột khi vẽ.
4. **Quét $G$** ở P100 là phân tích chi phí scale. Cực tiểu quét $G$, cực tiểu lưới phân vị và cực tiểu cạnh histogram là những phép tìm trên các lưới khác nhau. Ghi rõ $N,b,B,G,\lambda$ và lưới khi trích số.

[Hình chính](results/a3/threshold_curves.png) · [CPU percentile sweep](results/a3/percentile_sweep.csv) · [Các điểm cực tiểu](results/a3/threshold_minima.csv)

## 4. Sơ đồ chạy code và file cần mở

| File | Trách nhiệm và điểm kiểm tra khi sửa |
|---|---|
| [config.yaml](config.yaml), [src/config.py](src/config.py) | Lưu model/dataset revision, bit-width, người phụ trách, lưới, seed, chunk, số vòng lặp, Modal volumes và path. `Config.load` kiểm schema, tạo fingerprint SHA-256 từ JSON chuẩn hóa. `target_tensor_names()` liệt kê tensor mục tiêu. `Config.path` dùng đường dẫn tương đối với file config. |
| [src/strategies.py](src/strategies.py) | `ThresholdRequest` chứa tensor, bit-width, stats cache và chunk. `ClipStrategy.quantize` dùng threshold và backend chung. `build_all_strategies` dựng đủ bốn selector. |
| [src/ops.py](src/ops.py), [src/quantize.py](src/quantize.py) | NumPy/PyTorch thống kê, histogram, lượng tử và SSE. `QuantResult` trả codes và restored, `ErrorBreakdown` giữ SSE tích lũy. INT4 pack hai mã trên một byte, unpack cắt về shape thật. PP4 quét phân vị theo nhóm trong nhánh CPU; nhánh GPU hiện dùng MinMax mỗi nhóm. |
| [src/a3_studies.py](src/a3_studies.py) | Kiểm checksum fixture, đo 4 phương án, quét phân vị hai kiểu granularity, quét cỡ nhóm, so ACIQ proxy và sai số thật, chấm lại cạnh histogram, thí nghiệm tỷ lệ × biên độ outlier, bootstrap theo hàng của fixture và vẽ hình chính. |
| [src/tv3_studies.py](src/tv3_studies.py), [src/studies.py](src/studies.py) | Bootstrap theo tài liệu, mô phỏng độ bao phủ, benchmark CPU, đảo hạng grid-aligned và hồi quy log–log. File `studies.py` còn hàm bootstrap chênh PPL. Phép phân tích $\lambda$ hiện dùng `interval()` trong `tv3_studies.py` cho chênh NLL/token. |
| [scripts/study_lambda.py](scripts/study_lambda.py), [scripts/plot_lambda.py](scripts/plot_lambda.py) | Phép đo TV3 trên fixture và outlier, quét percentile, λ và các cạnh bin, vẽ đường cong riêng PP3. Giá trị CPU 128 bin khác cấu hình GPU 2.048 bin. |
| [src/checkpoint.py](src/checkpoint.py) | Chuẩn bị dữ liệu ghim revision, tách bài WikiText bằng tiêu đề, duyệt tensor từ safetensors, lưu và khôi phục biến thể với metadata shape, scale và bit-width. |
| [src/evaluator.py](src/evaluator.py) | Tạo `TokenWindow` theo tài liệu, kiểm vị trí scored không chấm lặp/thiếu, gom cửa sổ theo độ dài, tính tổng NLL và token từng tài liệu. PPL bằng $\exp(\sum\mathrm{NLL}/\sum\mathrm{tokens})$. Logits L2 là chuẩn trên **vị trí logits được lưu mẫu**, cùng chỉ số giữa các cấu hình. Hàm timing có warmup, đồng bộ CUDA, lưu thời gian lặp forward. |
| [src/runner.py](src/runner.py), [scripts/run_modal.py](scripts/run_modal.py) | `WeightSweeper` duyệt tensor trên GPU, lưu thresholds và MSE. `EvaluationStage` chấm FP32 và các biến thể, khôi phục gốc giữa lượt, ghi byte từ tệp và thời gian forward. `SnapshotStore` và CLI xuất JSON + manifest SHA-256. `matrix` chạy 10 cấu hình. `lambda_pair` chạy hai cấu hình Histogram INT4 với λ=1 và 5. |
| [scripts/analyze_pair.py](scripts/analyze_pair.py), [src/reporting.py](src/reporting.py), [src/io.py](src/io.py) | Xác minh snapshot, ghép tài liệu và đối chứng FP32 trong cặp λ, sinh CI, bảng ma trận và hình benchmark. I/O ghi JSON/CSV, xác minh inventory và đọc peak RSS. |
| [scripts/run_all.py](scripts/run_all.py) | Entry point CPU chính. Tạo sweep λ, gọi `run_a3`, reversal và benchmark, đọc snapshot cũ/ma trận/cặp λ, ghi `results/ket_qua.csv`. Nhánh CPU tái tạo kết quả GPU **từ snapshot đã lưu**. |
| [tests/](tests) | Test số học, evaluator, cặp λ và tích hợp 4 chiến lược. Chạy từ root bằng `python -m pytest -q`. Xem mục T1/T5 để biết điểm mạnh và test còn có thể bổ sung. |

**Định nghĩa thời gian và dung lượng** forward được đo trên mô hình khôi phục trọng số về FP32. Chỉ số timing báo trung vị của lượt forward trên tập cửa sổ dành cho timing, còn `elapsed_s` của evaluator gồm scoring. Số byte đo bằng `stat().st_size` trên tệp đã ghi. FP32/FP16 lưu state dict, INT4/8 lưu biến thể và tệp chung chứa trọng số chưa lượng tử hóa. Hai phép đo có thể dùng cho so sánh lưu trữ và đường forward hiện tại. Tăng tốc kernel số nguyên trực tiếp cần một phép đo riêng.

## 5. Chạy lại từ PowerShell

### Kết quả CPU và tái lập snapshot có sẵn

Mở PowerShell ở root. Lệnh dưới đây dùng Python Launcher 3.12 và gọi thẳng Python trong môi trường ảo.

```powershell
$py = '.\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) { py -3.12 -m venv .venv }
& $py -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Cài gói thất bại.' }
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Kiểm thử thất bại.' }
& $py scripts/run_all.py --config config.yaml
if ($LASTEXITCODE -ne 0) { throw 'Pipeline CPU thất bại.' }
Import-Csv .\results\ket_qua.csv | Group-Object bai_toan | Select-Object Name,Count
```

Chạy CPU không cần tài khoản GPU hay tải checkpoint. Chạy trong checkout sạch nếu muốn xác minh trạng thái nộp. `results/` chủ yếu là output sinh lại được. Dùng snapshot đã kiểm SHA trong `data/saved_runs/` làm đầu vào. **Lưu checksum của bảng lần thứ nhất trước khi chạy lần hai**. Nếu hash toàn file khác, so từng cột ngoài `thoi_gian_s` và `bo_nho_byte`; để chữ ký máy và thời gian RSS cho các bảng benchmark.

### Khi thật sự cần đo Modal lại

Chỉ chạy khi cần số đo mới, chẳng hạn đổi evaluator, danh sách tensor hoặc bit-width. Cài `modal==1.5.3`, dùng `python -m modal setup` một lần nếu cần. Trong PowerShell đặt `$env:PYTHONUTF8='1'` để CLI in Unicode. Sau khi đã cài requirements CPU và Modal:

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$runId = 'a3-matrix-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $py -m modal run 'scripts/run_modal.py::main' --run-id $runId --stage prepare
if ($LASTEXITCODE -ne 0) { throw 'Chuẩn bị checkpoint hoặc WikiText thất bại.' }
& $py -m modal run 'scripts/run_modal.py::matrix' --run-id $runId --stage pilot
if ($LASTEXITCODE -ne 0) { throw 'Pilot thất bại.' }
& $py -m modal run 'scripts/run_modal.py::matrix' --run-id $runId --stage full
if ($LASTEXITCODE -ne 0) { throw 'Full thất bại.' }
& $py scripts/run_all.py --config config.yaml
```

Cặp λ dùng `scripts/run_modal.py::lambda_pair` thay cho `::matrix`, giữ thứ tự pilot → xác minh → full. Để xác minh riêng, gọi `python -m scripts.analyze_pair data/saved_runs/lambda_pair/<run-id> --stage full`. Chạy bù một lượt với `--weight 1` hoặc `--weight 5` theo file còn thiếu. Hướng dẫn đầy đủ, gồm các điều kiện tái chạy, ở [README.md](README.md). Dùng run ID mới cho thí nghiệm mới và giữ nguyên manifest của run cũ.

## 6. Bản đồ kết quả và snapshot

| Nhóm đầu ra | File và cách đọc |
|---|---|
| **Bảng chính của đề** | `results/ket_qua.csv` có đúng 7 cột theo thứ tự `phuong_an,bai_toan,kich_co,sai_so,thoi_gian_s,bo_nho_byte,ghi_chu`. Dòng fixture dùng `sai_so` là MSE trọng số. Dòng cấp mô hình dùng `sai_so` là logits L2. Dòng ghép λ dùng chênh NLL/token. Luôn đọc `bai_toan` và `ghi_chu` trước khi gộp hoặc xếp hạng. |
| **Kết quả chung của bốn PP** | `results/a3/method_comparison.csv` có điểm của từng selector; `percentile_sweep.csv` có toàn bộ đường lỗi; `threshold_minima.csv` có điểm nhỏ nhất của từng ca, số bit và granularity; `threshold_uncertainty.csv` có bootstrap theo hàng nguồn trên lưới cố định; `threshold_curves.png` là hình chính. |
| **Độ nhạy và giới hạn** | `results/a3/aciq_proxy.csv` chứa từng hạng ước lượng Laplace và MSE thật. `histogram_objectives.csv` và `histogram_objective_summary.csv` đối chiếu proxy và giá trị thật trên cùng cạnh bin. `group_size_sweep.csv` ghi MSE, số nhóm, byte NPZ đo thật và bit/trọng số **của fixture**. |
| **Thí nghiệm nghịch** | `results/a3/regime_runs.csv` lưu từng seed. `decision_table.csv` lưu chênh $\mathrm{MSE}_{\mathrm{ACIQ}}-\mathrm{MSE}_{\mathrm{baseline}}$, CI ghép cặp theo seed và dấu quyết định. `results/tv3/reversal.csv` chứa ca gốc, outlier và ca nằm đúng trên lưới MinMax. |
| **Nghiên cứu TV3** | `results/tv3/lambda_sweep.csv` và `threshold_curve.png` dùng 128 bin và lưới riêng. `complexity_loglog.csv` có lần lặp; `complexity_slopes.csv` có độ dốc và $R^2$; `complexity.png` là đồ thị. `coverage.csv` và `coverage.png` ghi độ bao phủ mô phỏng. |
| **So sánh GPU cùng điều kiện** | Nguồn sống là `data/saved_runs/matrix/a3-matrix-20261206-003232/{pilot,full}/`. Sau replay đọc `results/matrix/a3-matrix-20261206-003232/full/format_comparison.csv`. Full có 10 cấu hình gồm FP32, FP16 lưu trữ, bốn chiến lược INT4 và bốn chiến lược INT8, cùng 62 tài liệu, 298.876 token và một tham chiếu FP32. GPU full là A100 80GB PCIe; pilot dùng A100-SXM4-80GB. Các cột `mse_*` của FP32/FP16 trong bảng GPU bỏ trống, không đọc thành 0. |
| **Cặp Histogram λ=1,5** | Nguồn là `data/saved_runs/lambda_pair/tv3-20261205-231213/`. Sau replay đọc `results/tv3/tv3-20261205-231213/full/{paired_metrics,uncertainty_ci,sensitivity_and_budget}.csv`. Hai lượt INT4 dùng 2.048 bin, A100-SXM4-80GB, cùng 62 tài liệu/298.876 token. `analyze_pair.py` kiểm checksum, các trường môi trường, hash cửa sổ, các ID tài liệu và số token, cùng NLL đối chứng FP32. |
| **Snapshot lịch sử** | `data/saved_runs/qwen1p7b-b2/snapshot/` lưu 11 cấu hình. `elapsed_s` của snapshot gồm evaluator và `variant_bytes` phản ánh tệp biến thể. Khi lập bảng tốc độ và dung lượng hiện tại, đọc **matrix full** với định nghĩa thời gian và byte mới. |

Các đường dẫn bắt đầu từ root. Kiểm sha theo manifest trước khi đọc JSON. Các con số trong bảng chính đặt dấu phân cách bằng dấu chấm theo CSV. Trong phần diễn giải tiếng Việt có thể đổi dấu thập phân, giữ dữ liệu máy đọc được nguyên dạng.

### Các mốc số liệu dùng để phát hiện sai kết quả sau khi replay

- **Fixture INT4 nguyên bản, lưới chung A3:** per-tensor đạt cực tiểu tại P99,25, $c\approx0{,}1174646$, $D\approx3{,}83224\times10^{-5}$. Group128 đạt cực tiểu tại P99,75 và $D\approx2{,}89405\times10^{-5}$, so với $3{,}27103\times10^{-5}$ ở P100. Cả hai cực tiểu trên lưới đều có rounding lớn hơn clipping. Hình TV3 cũ chỉ quét 7 phân vị nên ghi P99,5; khác lưới, khác điểm cực tiểu.
- **Ảnh hưởng của một outlier:** trên fixture INT4, MinMax P100 tăng tổng MSE từ $1{,}3652\times10^{-4}$ lên $1{,}4178\times10^{-3}$. Với Histogram 128 bin, $\lambda=5$ trên ca outlier, oracle mục tiêu có trọng số trên lưới cạnh bin chọn khoảng $2{,}82928$, còn selector chọn khoảng $0{,}75745$. Khi giải thích, sử dụng bảng proxy và sai số thật, tránh gọi độ lệch $J_\lambda$ là độ lệch tổng MSE.
- **Matrix full INT4:** perplexity MinMax khoảng 16,25 triệu, ACIQ 85,69, Histogram 85,90, Group128 14,50. Đối chứng FP32 là 11,58. Group128 INT4 dùng thêm 44.059.544 byte trọng số so với Histogram INT4 trong matrix full. Ở INT8, thứ hạng MSE và PPL khác nhau, thí dụ MinMax có PPL 12,35 và ACIQ 12,64 dù ACIQ có MSE thấp hơn.
- **TV3 full A100:** λ=1 → 5 làm MSE trọng số tăng từ $2{,}37232\times10^{-5}$ lên $2{,}91287\times10^{-5}$, PPL giảm 273,38 → 85,90. Chênh NLL/token là $-1{,}15767$, CI 95% từ $-1{,}19063$ đến $-1{,}12741$. Đây là so sánh hai mức đã định và một test cố định. Có thể giảm sai số clipping và tăng rounding đến mức tổng MSE tăng mà chất lượng mô hình vẫn cải thiện.
- **Mô phỏng CI:** hiệu ứng thực $0{,}1$ NLL/token, 1.000 lần lặp mỗi cỡ, 2.000 bootstrap draws. 8 tài liệu cho độ bao phủ 86,4%, Wilson CI 84,1%–88,4%. 64 tài liệu cho 94,6%, Wilson CI 93,0%–95,8%. Đọc giả định và cách sinh trước khi áp dụng sang chế độ lệ thuộc khác.

[Nguồn CPU](results/a3/threshold_minima.csv) · [Oracle Histogram](results/a3/histogram_objective_summary.csv) · [Ma trận full](results/matrix/a3-matrix-20261206-003232/full/format_comparison.csv) · [Cặp λ full](results/tv3/tv3-20261205-231213/full/paired_metrics.csv) · [Độ bao phủ](results/tv3/coverage.csv)

## 7. Rubric Xuất sắc và việc phải kiểm trước khi tuyên bố đủ

| Tiêu chí | Bằng chứng repo hiện có | Kiểm kỹ hoặc bổ sung trước nộp |
|---|---|---|
| **T1 · Tính đúng đắn, 20%** | Test tensor $[-2,0{,}5,0,1]$, 2 bit, $c=1$, clipping MSE $0{,}25$, rounding $0{,}0625$, tổng $0{,}3125$. Test ACIQ dư nghiệm, phép kiểm suffix sum trực tiếp, Group128 padding, mẫu logits cố định, tiêm cửa sổ chấm trùng. Các phương án trong matrix full dùng cùng dữ liệu, cửa sổ, cấu hình đánh giá và GPU. | Khi dùng thử lỗi mẫu số, thay chia $N$ bằng chia số clipped trong tiến trình thử và xác nhận test báo $1{,}0$ thay vì $0{,}25$. Lưu cách tái hiện nếu đưa vào báo cáo. Nếu viết “đúng tới epsilon”, chỉ rõ đại lượng và chuẩn dùng: trên cặp λ full residual của phân rã tương ứng khoảng 4 và 1 ULP tại độ lớn của MSE. Liệt kê rõ ngân sách đánh giá và công việc riêng của từng selector. |
| **T2 · Hiểu thuật toán, 25%** | Có bốn cơ chế, bảng ưu/nhược có tham chiếu các phép đo, đảo hạng Histogram–MinMax trên lưới và ACIQ–MinMax khi thay biên độ outlier. Bảng quyết định đo theo tỷ lệ và độ lớn đuôi. | Nêu điều kiện áp dụng của mỗi hàng. Với tỷ lệ outlier đặt trước 0,1%, hiệu MSE ACIQ trừ MinMax đổi dấu giữa 16σ và 32σ trên lưới đã thử. Ở 1%, ca 8σ đã cho MinMax thắng. Tập mình đo chưa xác nhận ngưỡng toàn mô hình. Đối chiếu dự đoán đã khóa theo từng phương án. Hiện file dự đoán chủ yếu ghi ba giả thuyết TV3; cần xác minh nhóm có bản dự đoán đúng mốc cho TV1/2/4 trước khi tuyên bố đáp ứng toàn nhóm. |
| **T3 · Độ chính xác và bất định, 20%** | Đo riêng SSE/MSE clipping, rounding, total, hit count và cross. CI ghép cặp theo tài liệu cho NLL đã xác minh. Mô phỏng độ bao phủ và Wilson CI có CSV. Bootstrap ngưỡng fixture theo hàng nguồn trên lưới cố định. | Viết rõ giả định tài liệu độc lập đủ và đại diện; token cùng tài liệu giữ nguyên cụm. Nêu rủi ro khi ít tài liệu, trùng văn bản hoặc độ dài cực lệch. Mô phỏng hiện kiểm một mô hình sinh với tài liệu độc lập. CI từ 5 seed trong bảng quyết định mang tính thăm dò. Khi so sánh toàn ma trận, ưu tiên các cặp đã định trước và bootstrap cùng ID tài liệu. |
| **T4 · Thời gian và bộ nhớ, 15%** | 4 phương án × 2 pha × 8 kích cỡ từ $2^{12}$ tới $2^{21}$ × 7 lượt. Mỗi pha/cỡ dùng tiến trình riêng. Dùng trung vị thời gian; peak RSS lấy giá trị đỉnh quá trình, có đầu vào và bộ nhớ nền. Hồi quy $\log y=\alpha+\beta\log N$ cho toàn dải và $N\ge2^{18}$. | Khi giải thích, dùng số đo sinh lại trên máy ghi trong báo cáo. MinMax/ACIQ quét $N$ trọng số; ACIQ thêm $I$ bước chia đôi. Histogram có bước chấm $O(B)$ sau histogram; CPU NumPy có chi phí dựng histogram khác Torch. Group128 tạo $O(N/G)$ scale và quét $N$ phần tử. Thời gian `quantize` của Group128 gồm lấy scale theo nhóm, ba PP per-tensor dùng ngưỡng có sẵn. Benchmark dùng $B,G$, chunk cố định, đo theo $N$ trên CPU. Giải thích RSS nền làm độ dốc quan sát thấp hơn tăng thêm theo trọng số; tránh suy diễn tốc độ kernel INT4. |
| **T5 · Tổ chức, tái lập, 20%** | Có cấu trúc root, lệnh CPU duy nhất, requirements CPU ghim version, phân công và owner, có report nguồn/PDF, số liệu GPU nguồn được bọc bằng manifest. `ket_qua.csv` đủ 7 cột. | Chạy lại từ bản nộp sạch và đối chiếu các trường tất định. Chạy pytest trên môi trường cài gói như người chấm. Kiểm từng số thực nghiệm trong report qua `results/`, ưu tiên dùng bảng sinh tự động nếu số liệu thay. Kiểm nguồn dữ liệu, đường dẫn tương đối trong phần chạy, dtype của scale, hạn 15 phút trên CPU phòng thực hành, test dưới 3 phút và ZIP dưới 100 MB. |

### Điều kiện tối thiểu trước khi gửi

1. Sau khi cài `requirements.txt`, `python scripts/run_all.py --config config.yaml` sinh lại các kết quả từ root trên CPU, không đòi mạng.
2. `pytest -q` thành công.
3. `results/ket_qua.csv` đủ 7 cột. Dùng thứ tự rubric, không đổi tên các cột.
4. Có `report/du_doan.md` đúng lịch và có căn cứ thời điểm. Giữ Git history hoặc bằng chứng nộp. Mọi giả thuyết bổ sung được ghi với thời điểm thật.

Checklist chi tiết: đề §5.2–5.6 và §6.2–6.8, §8. [Test hiện tại](tests) · [Dự đoán đang lưu](report/du_doan.md) · [Báo cáo hiện tại](report/bao_cao.md)

## 8. Câu bảo vệ và số liệu cần mở

| Thầy hỏi | Cách trả lời dựa trên kết quả |
|---|---|
| **Phương án của em khác phần còn lại thế nào?** | Giải thích cơ chế chọn ngưỡng, đơn vị của scale và ca phản ví dụ. MinMax cho clipping bằng 0, ACIQ dùng giả định phân phối, Histogram ước lượng lỗi từ bin và chỉnh trọng số clipping, Group128 cô lập outlier theo nhóm nhưng thêm scale. Chỉ trực tiếp một hàng cùng tensor hoặc cùng ma trận GPU. |
| **Nếu dải động xấu đi 10 lần thì sao?** | Nêu phép thử nhân 10 đúng một trọng số cực trị. Dùng hình/bảng trước–sau trên fixture. Giải thích clipping có thể chi phối tại ngưỡng tối ưu per-tensor INT4 khi outlier bị tăng. Phân biệt tăng một outlier với nhân đều cả tensor. |
| **Có con số được tin mà chưa kiểm đủ?** | ACIQ giả định đuôi Laplace và Histogram dùng (Delta^2/12); đã có bảng so với sai số đo. Giới hạn còn lại là khả năng suy rộng theo tensor/mô hình và mức độ CI đại diện cho tập khác. Thời gian forward được đo sau khi phục hồi FP32. |
| **Nếu ngân sách tính toán còn 1/10?** | Định nghĩa rõ đơn vị là thời gian trong hàm GPU trên cặp λ. Pilot 49,15 s, full 509,51 s, tỷ lệ khoảng 9,65%. Giữ phép quét trọng số và FP32, giảm số cửa sổ để kiểm kỹ thuật. Kết luận PPL/CI toàn tập cần kết quả full đã lưu. GPU-function seconds chưa gồm cấp phát container hoặc chi phí hóa đơn. |

Mỗi thành viên chuẩn bị thêm ít nhất một câu ngoài phần của mình. Tập bảo vệ theo 20 phút trình bày, 15 phút hỏi đáp. [Ghi chú TV3](report/bao_ve_tv3.md) · [Bảng ngân sách](results/tv3/tv3-20261205-231213/full/sensitivity_and_budget.csv)

## 9. Hợp đồng báo cáo và đóng gói

- `report/bao_cao.md` là nguồn, `report/bao_cao.pdf` là bản xuất. Giữ đúng 8 mục và thứ tự theo đề: bài toán/dữ liệu/đối chứng; phương án; độ chính xác; độ phức tạp; ưu nhược; quyết định và đảo hạng; bất định; hạn chế/dự đoán sai/điều sẽ làm khác. Báo cáo tối đa 12 trang không tính phần nguồn. Mục 3–5 chiếm ít nhất nửa. Có đúng một hình hoặc bảng chính được đánh dấu. Bản PDF hiện 5 trang, các mục 3–5 nằm ở trang 2–4. Kiểm lại PDF nếu tái xuất.
- Mỗi con số thực nghiệm cần có đường tới file sinh dưới `results/`. Khi phát hiện hai số khác nhau, kiểm lưới, cấu hình, run, dtype, phép chuẩn hóa và đơn vị trước khi sửa báo cáo. Các phép đo CPU và số trong báo cáo cần được đối chiếu lại nếu rerun ở cấu hình mới.
- README cần tên đề, phân công, cách cài/chạy, thời gian đã đo, thư viện, kết quả chính và giới hạn. GPU package trong requirements GPU là khoảng phiên bản; snapshot lưu phiên bản GPU thực tế. Khi cần tái lập GPU bit-by-bit, dùng lại thư viện và phần cứng được ghi trong run hoặc ghi rõ độ lệch chấp nhận được.
- Nén dưới 100 MB và giữ cấu trúc thư mục mục 4. Loại `.venv`, cache Python và checkpoint lớn. Giữ snapshot GPU nhỏ, manifest, fixture, thông tin giấy phép, code, config, PDF và nguồn. Dùng $c,\Delta,q_{\max}$, zero-point và số bit mũ/định trị/epsilon trong giải thích định dạng.
- Khi nghiệm thu, đối chiếu thời gian ở CPU phòng thực hành. Số trên máy phát triển là mốc tham khảo. Kho nộp cần có `results/ket_qua.csv` tái sinh từ code. Chọn rõ các kết quả sinh sẵn được đưa vào ZIP nếu giảng viên cần xem ngay các bảng/hình mà không chạy.

## 10. Thứ tự làm tiếp để nhắm mức Xuất sắc

1. **Khóa bản tái lập.** Kiểm schema 7 cột, số dòng và các cột tất định trên bản nộp sạch. Kiểm SHA cho mọi snapshot được dùng. So kết quả trước và sau trên cùng cấu hình; các số benchmark lệ thuộc máy.
2. **Khóa nguồn của từng con số trong report.** Rà đường link CSV, kết quả đo và các phép tính phần trăm. Chốt bảng GPU theo run matrix full. Ghi rõ FP16 lưu trữ rồi forward FP32. Logits L2 hiện trên các vị trí mẫu; nếu giảng viên yêu cầu chuẩn toàn logits, cần đo và ghi rõ thêm.
3. **Tăng độ chắc của T2/T3.** Xác minh dự đoán toàn nhóm từ thời điểm trước thí nghiệm. Chốt ba hàng bảng quyết định có vùng áp dụng, và CI chỉ trên cặp đo cùng điều kiện. Nếu bổ sung ca trên tensor khác, dùng cùng bit-width, quy tắc và số ngưỡng. Giữ kết luận thăm dò riêng với kết quả đã xác minh.
4. **Tăng độ chắc của T4.** Gắn các độ dốc thực đo của cả bốn PP với pha và $N$, giải thích độ chênh bằng mảng trung gian, cache hoặc baseline bộ nhớ. Đừng dùng số byte NPZ của fixture làm dung lượng toàn mô hình. Chỉ chạy Modal lại nếu có thay đổi ảnh hưởng phép đo.
5. **Duyệt bản nộp từ một checkout mới.** Verify Python 3.12, dependency, test, hai lượt CPU, PDF, ZIP, checksum và phần phân công. Không sửa tay CSV, không cập nhật số liệu trong PDF mà bỏ qua bản nguồn. Cập nhật chỉ mục tài liệu và mốc số liệu cho người bảo vệ khi đổi kết quả chính.

### Quy tắc làm việc cho agent tiếp theo

- Bắt đầu bằng `git status -sb`. Các file trong `results/` có thể là output người dùng vừa chạy. Khi sửa một phương pháp, giới hạn thay đổi theo các file điểm vào, cơ chế, test, cấu hình và báo cáo có liên quan. Tạo commit theo phạm vi và giữ snapshot thí nghiệm không đổi.
- Hỏi “đây là fixture, dữ liệu sinh hay GPU full?” trước khi trích số. Ghi lưới, bit-width và dấu chênh lệch khi diễn giải. Đừng trộn CPU 128 bin với Modal 2.048 bin trong cùng một kết luận.
- Khi người dùng yêu cầu code/chạy, nghiệm thu thực tế bằng pytest và entry point CPU. Lần chạy Modal phát sinh tài nguyên; chạy với run ID riêng khi được giao và chờ tới khi artifact và manifest tải xuống. Khi chỉ phân tích kết quả đã chạy, dùng snapshot hiện có.
- Dẫn link file/CSV/JSON đúng phép đo trong câu trả lời. Tiêu chí chưa có bằng chứng phải được ghi là còn mở. Việc có kết quả chạy được thể hiện bằng log, checksum và file; điểm số của giảng viên là một quyết định riêng.


## 11. Kiểm chứng sau khi gỡ thí nghiệm

Kiểm ở bản code 6d6e4bf ngày 06/12/2026. Sau khi gỡ phương pháp thử nghiệm, 19 test đạt và CLI Modal matrix vẫn nạp đúng. Đã chạy pipeline CPU một lượt trong checkout làm việc và một lượt từ bản Git archive sạch bằng bộ Python 3.12 đang cài. Lượt archive sạch mất khoảng 106 giây trên máy phát triển. Hai lượt sinh 609 dòng với 7 cột, không có dòng của phương pháp đã gỡ. SHA-256 toàn bảng khớp từng byte:

    4502b2bcee9acceedb55d3c7449ce4213f97b6dce2037390b0ab9ec0be49059b

Kết quả kiểm này áp dụng cho các snapshot có sẵn và máy phát triển. Khi đóng gói bản cuối, xác nhận lại trên máy chấm hoặc môi trường tương đương và lưu kết quả kiểm cùng hồ sơ nộp.
