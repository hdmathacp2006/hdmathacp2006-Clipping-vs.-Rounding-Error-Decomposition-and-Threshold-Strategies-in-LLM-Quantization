# A3 · Cắt biên hay làm tròn?

Nhóm 01 · Phương pháp số cho Khoa học Dữ liệu

## 1. Bài toán, dữ liệu và sự thật đối chứng

Giữ cố định Qwen3-1.7B-Base, WikiText-2 raw test và các projection được lượng tử. Sai số số học có đối chứng là trọng số gốc; logits và NLL có đối chứng là forward FP32 trên cùng cửa sổ. Đo thêm dung lượng tệp và thời gian. [Cấu hình](../config.yaml) · [Ma trận full](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv)

Mẫu CPU phủ 196 tensor, đủ bảy projection trên mỗi lớp. Mỗi tensor lấy 16 hàng theo bốn vùng và một khối 512 trọng số liền kề, căn theo nhóm, trên mỗi hàng. Sáu lớp chọn ngưỡng và 22 lớp còn lại đánh giá. Khi thử dải động, nhân 10 toàn bộ một khối có năng lượng lớn nhất trong từng mẫu. Tệp lưu nguyên bit BF16 và ghi đủ offset cùng checksum. [Nguồn mẫu](../data/blocks/parent.json) · [Quét trên các khối](../results/a3/block_percentile_sweep.csv)

Kiểm thử có đáp số NLL = ln số lớp với logits đồng đều, hai nhóm có scale 1/7 và 2/7, cận nửa bước, cùng phép cố ý chèn token trùng và đổi cửa sổ. Đối chiếu NumPy/PyTorch, miền và nhóm cùng dấu. [Kiểm thử mẫu và ca tính tay](../tests/test_aligned_studies.py) · [Kiểm thử evaluator](../tests/test_evaluation.py)

## 2. Các phương án số học được so sánh

Gọi w là trọng số gốc, x là giá trị đã cắt và ŵ là giá trị khôi phục. Đặt e꜀ = w − x và eᵣ = x − ŵ. Tổng SSE bằng SSE cắt + SSE tròn + 2Σe꜀eᵣ. Các MSE chia cho cùng N. Khi biên biểu diễn được nằm đúng trên lưới, phần tử bị cắt khôi phục đúng tại biên trong số học chính xác, nên hạng chéo bằng 0. [Cài đặt phân rã](../src/quantize.py)

| Phương án | Cơ chế và bước lượng tử |
| --- | --- |
| TV1 · MinMax | Trên tensor, c = max abs(w), Q = 2^(b−1) − 1, s = c/Q và z = 0. Cắt vào [−c,c], dùng round-half-even. |
| TV2 · ACIQ-Laplace | β = mean abs(w), c = min(uβ,max abs(w)), với u exp(u) = 12Q². Dùng s = c/Q và z = 0. |
| TV3 · Group128Asym | Với mỗi nhóm, L = min(0,min w), U = max(0,max w), M = 2^b−1, s = (U−L)/M. Chọn z = clamp(round-even(−L/s),0,M). Miền thực [−zs,(M−z)s] có thể dịch sau làm tròn z. |
| TV4 · Group128 | Chia các dãy liền kề thành nhóm G=128. Dùng c_g = max abs(w_g), s_g = c_g/Q, z = 0. Một ngoại lai chỉ đổi bước trong nhóm chứa nó. |

ACIQ tối thiểu hóa xấp xỉ 2β²exp(−c/β) + s²/12. Hạng thứ nhất mô hình hóa đuôi Laplace, hạng thứ hai giả sử phần dư làm tròn đều trong một ô. Đối chiếu hai giả định bằng sai số thật. INT4 đối xứng dùng 15 mức, bất đối xứng dùng 16 mã. Nhóm toàn 0 khôi phục bằng 0 với bước mặc định 1. [Proxy ACIQ](../results/a3/aciq_proxy.csv) · [Mã backend](../src/ops.py)

| Phần tính toán | Thư viện và phiên bản |
| --- | --- |
| Quét, round-even, quantile và thống kê CPU | NumPy 2.5.4 |
| Quantile, round, forward GPU | PyTorch 2.15.0 và Transformers 4.57.6 |
| Tệp trọng số đã lưu | Safetensors 0.8.0 |
| Đường kernel thử nghiệm | Triton 3.9.0 |

[Mã bốn phương án](../src/strategies.py) · [Phân công](phan_cong.md) · [Môi trường CPU](../requirements.txt) · [Môi trường GPU](../requirements-gpu.lock.txt)

<div class="page-break"></div>

## 3. Độ chính xác: sai số đo được và nguồn gốc

### 3.1 Kết quả chính

![Kết quả chính: sai số trên các khối Qwen liền kề](../results/a3/block_threshold_curves.png)

Mỗi đường là trung bình MSE chuẩn hóa theo mean(w²) của các tensor giữ lại. Tọa độ ngang là 1−p; 0 ứng với P100. Dấu sao đánh dấu cực tiểu đo được, tam giác sát trục biểu thị giá trị bằng 0. Mẫu đối xứng quét phân vị abs(w); Asym quét hai đầu mút phân vị trung tâm rồi tính biên thực. MinMax và ACIQ nằm trên cùng họ lưới đối xứng toàn tensor. [Dữ liệu từng điểm](../results/a3/block_percentile_sweep.csv)

<div class="page-break"></div>

<!-- table:aligned -->

Group128 đối xứng INT4 chọn P99 từ sáu lớp và giảm 8,48% MSE chuẩn hóa so với P100 trên 22 lớp giữ lại. Cực tiểu quan sát sau khi quét toàn bộ lưới giữ lại là P99,5. Hai giá trị khác nhau vì dùng hai tập lớp khác nhau. INT8 chọn P100 trong ba họ lưới; P100 của Asym vẫn có thể cắt nếu biên thực dịch khi làm tròn z. [Kết quả calibration](../results/a3/block_calibration.csv) · [Cực tiểu và CI](../results/a3/block_threshold_ci.csv)

### 3.2 Định dạng dấu phẩy động và cận epsilon

| Định dạng | Bit mũ | Bit định trị gồm bit ẩn | Machine epsilon | Unit roundoff |
| --- | --- | --- | --- | --- |
| FP32 | 8 | 24 | 2⁻²³ | 2⁻²⁴ |
| FP16 | 5 | 11 | 2⁻¹⁰ | 2⁻¹¹ |
| BF16 | 8 | 8 | 2⁻⁷ | 2⁻⁸ |

FP16 có giá trị hữu hạn lớn nhất 65504. BF16 có cùng số bit mũ với FP32 nhưng bước làm tròn thô hơn. Đối chứng tối đa nửa bước với số chuẩn và cả ca dưới chuẩn. Trên mẫu BF16 gốc, chuyển BF16 về FP32 khôi phục đúng mẫu. Cận trọng số ở đây kiểm trực tiếp trên trọng số vì cận logits còn phụ thuộc độ nhạy từng lớp. [Số đo cận và tràn](../results/a3/float_storage.csv)

<!-- table:float -->

<div class="page-break"></div>

### 3.3 So sánh trên toàn mô hình

<!-- table:model -->

Ma trận đã lưu gồm 11 cấu hình cùng A100 PCIe, 62 tài liệu và 298.876 token. Group128Asym có PPL thấp nhất trong bốn chiến lược ở INT4 và INT8. Với INT8, ACIQ có MSE khoảng một phần tư MinMax nhưng PPL 12,639 so với 12,352. ACIQ cắt khoảng 0,00282% trọng số đã lượng tử. Đảo hạng này cho thấy cần đo tác động lên mô hình ngoài MSE trọng số. [Ma trận](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv) · [Tỷ lệ cắt](../data/saved_runs/matrix/a3-final-20261206-232708/full/matrix.json)

<div class="page-break"></div>

### 3.4 Đo riêng tác động của clipping và rounding

Để đo tác động, dùng cùng biên c, bước s và evaluator cho bốn arm FP32, chỉ cắt, chỉ làm tròn và cắt rồi làm tròn. Nhánh chỉ làm tròn giữ mã ngoài ±Q. Nếu L_ab là NLL/token với a chỉ việc cắt và b chỉ việc làm tròn, hạng tương tác là L₁₁ − L₁₀ − L₀₁ + L₀₀. So thêm Group128 P99 với P100 trên nhóm thật. [Giao thức](protocol_gpu.md) · [Cài đặt](../src/interventions.py)

<!-- table:intervention -->

Trên cùng 62 tài liệu, ACIQ INT8 chỉ cắt làm NLL/token tăng 0,07027, chỉ làm tròn tăng 0,01100. Hiệu ứng clipping lớn gấp 6,39 lần dù MSE trọng số của riêng clipping thấp hơn. Hạng tương tác là +0,00631, CI 95% [0,00526; 0,00736]. Kết luận áp dụng cho lưới và mô hình trong lượt đo này. Với Group128 INT4, P99 giảm MSE trọng số toàn mô hình 9,02% so với P100, nhưng PPL tăng từ 14,497 lên 119,787. [Sai số từng nhánh](../results/ablation/a3-ablation-20261207-233912/full/model_error.csv) · [CI ghép cặp](../results/ablation/a3-ablation-20261207-233912/full/paired_ci.csv)

<div class="page-break"></div>

## 4. Độ phức tạp và chi phí

MinMax đọc N phần tử, ACIQ thêm K vòng chia đôi. Nhánh P100 của Group128 đọc N phần tử và tạo O(⌈N/G⌉) scale; Asym thêm cùng số zero-point. Với phân vị thấp hơn P100, cách sắp xếp mỗi nhóm có cận O(N log G); cách thực hiện của `quantile` phụ thuộc backend. Mã, khôi phục và mảng tạm của triển khai vector hóa dùng bộ nhớ O(N). [Backend](../src/ops.py) · [Benchmark](../src/experiments.py)

<!-- table:complexity -->

Hồi quy ghi riêng peak RSS toàn tiến trình và cấp phát truy vết. RSS nền đã gồm trình thông dịch, NumPy và đầu vào nên độ dốc nhỏ có thể thấp hơn số đo mảng tạm. So thông lượng theo cỡ chỉ kiểm giả thuyết về truy cập bộ nhớ; cột byte/giây là số byte logic vào và ra chia cho thời gian, phù hợp so trong cùng máy. [Thời gian, RSS và nền](../results/tv3/complexity_summary.csv) · [Log–log và R²](../results/tv3/complexity_slopes.csv)

<div class="page-break"></div>

### 4.1 Khôi phục và dung lượng

<!-- table:restore_slopes -->

Đo CPU riêng cho unpack INT4 rồi nhân scale, INT8 nhân scale, FP16→FP32 và BF16→FP32. Mỗi định dạng dùng cùng dải N. Tệp toàn mô hình gồm cả tensor không lượng tử, dữ liệu và metadata. Payload INT4 theo nhóm có chi phí 4 + 32/G bit mỗi trọng số, Asym thêm 8/G; các số byte payload mẫu và kích cỡ tệp mô hình được ghi ở nguồn riêng. [Benchmark khôi phục](../results/a3/restore_benchmark.csv) · [Máy đo và cache](../results/a3/restore_host.csv) · [Quét G trên khối liền kề](../results/a3/block_group_tradeoff.csv)

<div class="page-break"></div>

### 4.2 Suy luận

Ma trận đã lưu đo forward sau khôi phục FP32, cùng 8 cửa sổ, batch 1, không dùng KV cache. Thời gian khôi phục 1,03–1,60 giây gồm đọc và đưa trọng số vào mô hình. Phép đo native kiểm các mã q, scale s và zero-point z so với dense control cùng dtype activation; kernel giải mã theo tile, với phép nhân BF16 hoặc FP16 và tích lũy FP32. [Số liệu ma trận](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv) · [Đường benchmark native](../src/native_evaluation.py)

<!-- table:native -->

Trên A100-SXM4-80GB, 7/8 cấu hình packed đạt RMS logits ≤ 0,08. MinMax INT4 có RMS projection 0,000126 trên cửa sổ kiểm tra và RMS logits 1,109 trên tám cửa sổ nên bị loại khỏi phép đo thời gian. Kết quả cấp mô hình chưa xác định được lớp gây sai lệch. Cả bảy cấu hình đạt đều chậm hơn dense BF16 dùng cùng trọng số đã giải mã. MinMax INT8 mất 44,9 ms/cửa sổ so với 37,3 ms, còn Group128 đối xứng INT4 mất 517 ms so với 37,3 ms. [Đo native và dense](../results/native/a3-native-20261208-001437/full/inference.csv)

<div class="page-break"></div>

## 5. Ưu điểm và nhược điểm

| Cơ chế | Ưu điểm quan sát được | Nhược điểm quan sát được |
| --- | --- | --- |
| MinMax toàn tensor | INT8 có PPL 12,352, tốt hơn ACIQ trên ma trận đã lưu. | INT4 có PPL khoảng 1,63×10⁷, dù clipping MSE bằng 0. |
| ACIQ-Laplace | INT4 giảm PPL xuống 85,689 so với MinMax. | INT8 cắt khoảng 0,00282% trọng số, nhưng PPL 12,639 và kém MinMax. |
| Group128Asym | INT4 giảm MSE 28,67% so với Group128 đối xứng, PPL 14,151. | Với lưới đối xứng khớp sẵn tại độ dịch 0, MSE Asym khoảng 0,001687 còn đối xứng gần 0. |
| Group128 đối xứng | INT4 đạt PPL 14,497 và clipping MSE bằng 0 tại P100. | Ở 4σ, G=128 và pG=2, Δ MSE so với ACIQ khoảng +0,000664. |

[Ma trận](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv) · [Dịch tâm](../results/a3/midpoint_shift.csv) · [Đổi hạng](../results/a3/outlier_reversal_summary.csv)

Trên mẫu khối liền kề, tỷ lệ giá trị khôi phục 0 trung bình theo tensor ở INT4 là 33,63% MinMax, 23,32% ACIQ, 17,86% Group128 và 15,18% Asym. Khoảng toàn tensor có thể làm bước lớn, đưa nhiều giá trị nhỏ về 0. Tỷ lệ này là bằng chứng về cơ chế trên trọng số; ablation và phép giữ lại lớp FP32 là cách kiểm ảnh hưởng cụ thể lên NLL. [Thống kê từng tensor](../results/a3/block_tensor_statistics.csv)

<div class="page-break"></div>

## 6. Bảng quyết định và thí nghiệm nghịch

| Đặc tính đã đo | Chọn trong miền đã thử | Bằng chứng |
| --- | --- | --- |
| Mẫu tổng hợp 4σ, G=128, pG=0,5 | Group128 đối xứng | CI của MSE Group128 − ACIQ nằm dưới 0. |
| Mẫu tổng hợp 4σ, G=128, pG=1 | Giữ cả hai ứng viên | CI chứa 0. |
| Mẫu tổng hợp 4σ, G=128, pG=2 | ACIQ | CI của MSE Group128 − ACIQ nằm trên 0. |
| Mẫu tổng hợp 8σ, G=128, pG=4 | Group128 đối xứng hoặc Asym | Cả hai có MSE thấp hơn ACIQ qua 30 seed. |
| Mẫu nằm trên lưới INT4 đối xứng | Group128 đối xứng | Dịch tâm 0 cho sai số gần 0; các điểm dịch dương đã thử ưu tiên Asym. |
| Khối Qwen giữ lại và ưu tiên MSE ở INT8 | P100 trong họ lưới tương ứng | P100 là cực tiểu quan sát trên cả ba họ lưới; hệ quả lên PPL cần cặp mô hình. |

[Quét mật độ](../results/a3/outlier_reversal_summary.csv) · [Dịch tâm](../results/a3/midpoint_shift.csv) · [Phân vị](../results/a3/block_threshold_minima.csv)

<img class="compact-figure" src="../results/a3/outlier_reversal.png" alt="Đổi hạng giữa Group128 và ACIQ, với CI theo seed">

Mật độ và biên độ ngoại lai có tác động khác nhau. Khi nhiều nhóm có ngoại lai, scale của Group128 tăng; ở 8σ, cắt đuôi của ACIQ có thể đắt hơn. Nếu vị trí ngoại lai độc lập, xác suất nhóm gặp ít nhất một điểm là 1−(1−p)^G. Mẫu Qwen có 171/196 tensor với max/σ trong [4,8), và tất cả có p₄G dưới 1 trên các khối lấy mẫu. Phổ này dùng để khoanh miền cần thử, vì vị trí và biên độ thực có thể khác giả định cấy đều. [Phổ Qwen](../results/a3/block_weight_profile.csv) · [Dữ liệu theo seed](../results/a3/outlier_reversal_runs.csv)

<div class="page-break"></div>

## 7. Định lượng bất định

<!-- table:model_ci -->

Lấy lại ID tài liệu theo cặp, giữ nguyên token trong mỗi tài liệu, báo CI bootstrap percentile với 2.000 lượt. Thống kê chênh NLL/token là tổng chênh NLL chia tổng token. Lần lặp FP32 trên A100 cho chênh lớn nhất theo tài liệu bằng 0. Mô phỏng báo độ phủ 86,4% trên 8 tài liệu và 94,6% trên 64 tài liệu. Ít cụm, bài phụ thuộc và lệch miền làm giảm độ tin cậy. [CI](../results/matrix/a3-final-20261206-232708/full/paired_ci.csv) · [Độ phủ và Wilson CI](../results/tv3/coverage.csv)

<!-- table:aligned_ci -->

Đối với vị trí cực tiểu, lấy lại cả cụm lớp ở 22 lớp giữ lại, giữ các projection chung lớp đi cùng nhau. CI phụ thuộc lưới 14 phân vị và checkpoint đang xét. Nếu chọn P100 trong mọi lượt thì CI dính biên lưới, chưa đo được ngoài miền đã quét. Phân bố theo 196 tensor mô tả các mẫu từ checkpoint này. [CI theo lớp](../results/a3/block_threshold_ci.csv) · [Cực tiểu từng tensor](../results/a3/block_threshold_minima.csv)

<div class="page-break"></div>

## 8. Hạn chế, dự đoán sai và điều sẽ làm khác

| Dự đoán theo hồ sơ | Kết quả | Bằng chứng và cơ chế |
| --- | --- | --- |
| λ1 · Tăng λ làm biên không giảm và clipping không tăng | Đúng trên lưới đã thử | Trọng số clipping lớn hơn chọn ứng viên có ít lỗi đuôi hơn. [Quét λ](../results/tv3/lambda_sweep.csv) |
| λ2 · λ=5 giảm clipping, hy sinh MSE INT4; outlier ×10 tăng bước | Đúng trên hai mẫu đã thử | MSE tổng tăng, clipping giảm và bước của λ=5 tăng trên mẫu ×10. [Quét λ](../results/tv3/lambda_sweep.csv) · [Mô hình](../results/tv3/tv3-20261206-160353/full/paired_metrics.csv) |
| λ3 · λ=5 giảm NLL/token so với λ=1 | Đúng trên cặp Modal lưu | Giảm NLL/token ghép cặp dù MSE tổng tăng. [CI](../results/tv3/tv3-20261206-160353/full/uncertainty_ci.csv) |
| TV1 · Group128 giảm ít nhất 50% MSE so với MinMax khi p=0 | Đúng | Giảm khoảng 65% trên mẫu Laplace sạch. [Mật độ](../results/a3/outlier_reversal_summary.csv) |
| TV2 · Ở 8σ, ACIQ thắng ở pG=1 | Sai | Hiệu MSE Group128 − ACIQ khoảng −0,101, vì lỗi cắt tăng mạnh. [Mật độ](../results/a3/outlier_reversal_summary.csv) |
| TV3 · Dịch tâm dương ưu tiên Asym | Đúng trên lưới dịch đã thử | Zero-point và scale phù hợp vùng lệch; ở dịch 0, lưới đối xứng đã khớp sẵn. [Dịch tâm](../results/a3/midpoint_shift.csv) |
| TV4 · Ở 8σ và pG=4, trên 95% nhóm thấy ngoại lai và MSE cách MinMax dưới 5% | Đúng | Đo khoảng 98,2% nhóm và chênh MSE khoảng 2,2%. [Mật độ](../results/a3/outlier_reversal_summary.csv) |

Một phần số liệu cũ đã được xem trước khi thiết kế bổ sung, như ghi trong [tệp dự đoán gốc](du_doan.md). Thí nghiệm GPU mới ghi giao thức riêng trước khi chạy. Thứ hạng MSE và PPL đã đảo giữa MinMax và ACIQ INT8. Ablation xác nhận clipping và rounding gây mức tăng NLL khác nhau ở lưới ACIQ INT8. Với Group128, ngưỡng tối ưu theo MSE trọng số cần được kiểm riêng bằng NLL. [Giao thức GPU](protocol_gpu.md) · [Ma trận](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv)

**Ngân sách một phần mười.** Ma trận đã lưu cho trần khoảng 156,7 giây GPU-function trên cùng loại GPU. Giữ FP32 và cùng tập con cho các nhánh. Dùng pilot cùng SKU để đo phần cố định trước khi giảm cửa sổ. [Ngân sách CSV](../results/a3/gpu_budget.csv)
