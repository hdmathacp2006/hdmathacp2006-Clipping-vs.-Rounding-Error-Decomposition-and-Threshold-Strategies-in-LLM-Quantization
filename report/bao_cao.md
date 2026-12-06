# A3 · Cắt biên hay làm tròn?

Nhóm 01 · Phương pháp số cho Khoa học Dữ liệu

## 1. Bài toán, dữ liệu và đối chứng

Giữ cố định checkpoint Qwen3-1.7B-Base và WikiText-2 raw test. Biến số là lưới lượng tử và cách chọn biên clipping. Dữ liệu CPU gồm 8.192 trọng số BF16 đã chuyển chính xác sang FP32, lấy mỗi trọng số thứ 256 từ k_proj lớp đầu, và một bản sao có độ lớn của trọng số cực đại nhân 10. Phép quét trên fixture cho phép đo trực tiếp từng nguồn sai số. Phép đo cấp mô hình lượng tử các projection đã định trong cấu hình. Đối chứng cấp mô hình là forward FP32 trên cùng các cửa sổ.

Giữ nguyên seed và số lượt trong từng thiết kế. Sai số trọng số dùng trọng số gốc làm chuẩn. Với logit đồng đều, đáp số kiểm thử của NLL trên một token là ln(V), với V là số lớp. Kiểm thử cố ý chèn một cửa sổ trùng và thay cấu hình của hai lượt cần ghép. Hai lỗi làm phép kiểm dừng. [Nguồn fixture](../data/tv3/parent.json) · [Cấu hình](../config.yaml) · [Đối chứng evaluator](../tests/test_evaluation.py)

## 2. Bốn phương án số học

Viết w cho trọng số gốc, x cho giá trị sau khi cắt, q cho mã và ŵ cho giá trị khôi phục. Với lưới đều có bước s và zero-point z, đặt q = clip(round-even(x/s + z), qmin, qmax) và ŵ = s(q − z). Hai sai số có dấu là e꜀ = w − x và eᵣ = x − ŵ. Trên N trọng số, SSE tổng bằng SSE cắt + SSE tròn + 2Σ e꜀eᵣ. Mỗi MSE chia cho cùng N. Khi hai biên thực nằm trên lưới, mỗi phần tử có ít nhất một sai số bằng 0 trong số học chính xác. Sai lệch do tính hữu hạn được theo dõi bằng hạng chéo và phần dư. [Mã phân rã](../src/quantize.py)

| Phương án | Chọn biên và bước lượng tử |
| --- | --- |
| TV1 · MinMax | Trên toàn tensor, c = max abs(w). Cắt vào [−c,c], s = c / Q, z = 0, Q = 2^(b−1) − 1. Sai số clipping bằng 0. |
| TV2 · ACIQ-Laplace | Ước lượng độ đo Laplace β = mean abs(w), rồi dùng c = min(uβ, max abs(w)). Giải u exp(u) = 12Q² bằng chia đôi. Bước s = c / Q, z = 0. |
| TV3 · Group128Asym | Với nhóm g, L = min(0,min w_g), U = max(0,max w_g), M = 2^b − 1, s = (U−L)/M và z = clip(round-even(−L/s),0,M). Biên thực là [−zs,(M−z)s]. Mỗi nhóm lưu s và z. |
| TV4 · Group128 | Với mỗi nhóm, c_g = max abs(w_g), s_g = c_g / Q, z = 0. Một ngoại lai làm đổi bước lượng tử của nhóm chứa nó. |

ACIQ giải bài toán xấp xỉ với MSE cắt = 2β² exp(−c/β) và MSE tròn ≈ s²/12. Hạng đầu xuất phát từ tích phân phần đuôi của Laplace đối xứng. Hạng thứ hai giả sử phần dư phân bố đều trên một ô lượng tử. Do đó nghiệm của mô hình ACIQ và cực tiểu MSE đo trực tiếp có thể lệch nhau. [Đối chiếu proxy](../results/a3/aciq_proxy.csv)

Các nhóm lấy liên tiếp theo thứ tự flatten từng hàng, với G = 128. INT4 đối xứng có 15 mức (−7,…,7), còn bất đối xứng có 16 mã (0,…,15). Mã bất đối xứng chứa 0 chính xác; việc làm tròn z có thể dịch biên gây clipping ngay tại P100. Đưa số 0 vào miền xác định bước giúp nhóm cùng dấu vẫn được bao phủ. Nhóm toàn 0 có bước mặc định 1 và được tái tạo đúng. [Cài đặt NumPy và PyTorch](../src/ops.py)

<div class="page-break"></div>

## 3. Độ chính xác và nguồn sai số

### 3.1 Kết quả chính

![Kết quả chính. Đường sai số trên fixture gốc](../results/a3/threshold_curves.png)

*Đường cong theo ngưỡng đối xứng toàn tensor hoặc phân vị trong nhóm. Dấu sao là điểm MSE tổng thấp nhất trên lưới đã thử. Các điểm có nhãn là cấu hình cơ sở của bốn phương án.*

Với tensor hoặc nhóm đối xứng, p chọn phân vị của abs(w). Với bất đối xứng, p giữ khoảng trung tâm từ phân vị (1−p)/2 đến (1+p)/2 trong từng nhóm; tiếp đó đưa số 0 vào miền và tính biên thực bằng zero-point. Cả ba đường quét đo trực tiếp e꜀ và eᵣ. Hai phương án TV1 và TV2 được đặt trên cùng đường per-tensor vì hai phương án chỉ khác cách chọn biên. [Dữ liệu đường cong](../results/a3/percentile_sweep.csv)

<!-- table:threshold -->

<div class="page-break"></div>

### 3.2 Fixture gốc và ngoại lai

<!-- table:methods -->

Ở fixture gốc INT4, cực tiểu TV4 tại P99,75 giảm MSE 11,5% so với điểm P100. Với TV3, lưới mới cho cực tiểu P99,75, MSE 2,0031e−5, so với 2,0761e−5 ở cấu hình min–max bất đối xứng. Sai số làm tròn chiếm phần lớn ở các cực tiểu INT4 của fixture gốc. Khi tăng biên độ ngoại lai của fixture, ACIQ chuyển sang clipping chi phối, còn TV4 và TV3 tiếp tục có rounding chi phối. [Cực tiểu và các thành phần](../results/a3/threshold_minima.csv) · [Điểm từng cấu hình](../results/a3/method_comparison.csv)

### 3.3 Định dạng và epsilon

FP16 có unit roundoff u = 2⁻¹¹, epsilon = 2⁻¹⁰ và giá trị hữu hạn lớn nhất 65504. BF16 có u = 2⁻⁸, epsilon = 2⁻⁷ và 8 bit mũ. Với giá trị hữu hạn, cận dùng cho số chuẩn là u·abs(w); gần 0 dùng thêm nửa bước của số dưới chuẩn. Fixture bắt nguồn từ BF16 nên đọc lại dữ liệu BF16 về FP32 khôi phục đúng toàn bộ mẫu. Điểm FP16 thay đổi nằm trong cận dưới chuẩn. Ca thử dải động đưa một đầu vào vượt miền FP16 để kiểm cả phát hiện tràn.

<!-- table:float -->

Logits L2 được đo từ forward. Cận làm tròn trên trọng số muốn chuyển thành cận ở logits cần thêm cận độ nhạy theo trọng số cho từng lớp. Vì vậy phép kiểm epsilon ở trên đặt trực tiếp lên trọng số và có một đáp số tính tay trong kiểm thử NLL. [Số đo và cận](../results/a3/float_storage.csv) · [Kiểm thử NLL](../tests/test_lambda_pair.py)

<div class="page-break"></div>

### 3.4 Đo trên toàn mô hình

<!-- table:model -->

Ma trận full chạy đủ 11 cấu hình trên cùng một A100 80GB PCIe, với 62 tài liệu, 298.876 token và một đối chứng FP32 chung. Group128Asym có PPL thấp nhất trong bốn chiến lược ở cả INT4 (14,151) lẫn INT8 (11,589). Ở INT4, TV3 giảm MSE trọng số 28,67% so với Group128 đối xứng. BF16 lưu trữ có logits L2 bằng 0 và NLL/token bằng FP32 trong lượt đo. [Ma trận full](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv) · [Snapshot và cấu hình](../data/saved_runs/matrix/a3-final-20261206-232708/full/matrix.json)

Forward chạy trên trọng số đã khôi phục về FP32. Thời gian khôi phục, gồm đọc và chép trọng số, nằm trong khoảng 1,03–1,60 giây cho các biến thể. Peak CUDA được cấp phát là 32,71 GB ở các biến thể và 27,08 GB ở lần lặp FP32; phép đo biến thể diễn ra khi buffer giữ trọng số gốc đã được cấp phát. So sánh tốc độ kernel INT4 cần phép đo thực thi trực tiếp bằng kernel đó. [Telemetry](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv) · [Đường đánh giá](../src/experiments.py)

<div class="page-break"></div>

## 4. Độ phức tạp và chi phí tính toán

MinMax đọc N phần tử. ACIQ đọc N phần tử và thực hiện K vòng chia đôi, nên chi phí chọn biên là O(N+K). Mỗi phương án theo nhóm quét N phần tử và tính O(⌈N/G⌉) scale, TV3 thêm cùng số zero-point. Khôi phục và phân rã sai số trên N giá trị cần thời gian O(N). Kết quả khôi phục, mã và các mảng trung gian của bản NumPy vector hóa cần bộ nhớ O(N). Bộ giảm min/max thuần có thể làm với O(1) trạng thái; đường gọi hiện tại tính thêm thống kê nên có mảng tạm O(N) ngay trong pha select. [Mã benchmark](../src/experiments.py)

<!-- table:complexity -->

Benchmark báo cáo trung vị thời gian, peak RSS toàn tiến trình và đỉnh cấp phát trong một lượt tracemalloc riêng sau khi có đầu vào. Quét từ 4.096 đến 16.777.216 trọng số, dải lớn bắt đầu tại 262.144. Ở cỡ lớn nhất, pha quantize của Asym có peak RSS khoảng 306 MB trước thao tác và 1.135 MB sau thao tác, với 964 MB cấp phát truy vết. Nền Python, NumPy và đầu vào làm độ dốc RSS thấp hơn độ dốc cấp phát thêm. Thời gian gồm hằng số cấp phát và truy cập bộ nhớ; độ dốc vượt 1 trong dải lớn có thể xảy ra khi mảng vượt cache. Bảng hồi quy ghi cả R² để đánh giá mức phù hợp của cách diễn giải theo lũy thừa. [Trung vị và RSS nền](../results/tv3/complexity_summary.csv) · [Đồ thị log–log](../results/tv3/complexity.png) · [Hồi quy](../results/tv3/complexity_slopes.csv)

### 4.1 Byte lưu trữ, cỡ nhóm và thời gian

Với N chia hết cho G, mã b bit và một scale FP32 mỗi nhóm tốn b + 32/G bit mỗi trọng số, nếu đổi scale sang FP16 thì b + 16/G. Group128Asym thêm 8/G cho zero-point uint8. Tệp còn chứa header, shape và trọng số giữ nguyên. Ở fixture INT4, đổi G từ 32 sang 128 giảm kích cỡ NPZ từ 6386 xuống 5618 byte và tăng MSE từ 1,736e−5 lên 3,271e−5. G=128 thuộc biên Pareto trong lưới đo được vì giảm MSE bằng G nhỏ hơn đi kèm tăng byte tệp. [Quét cỡ nhóm](../results/a3/group_size_sweep.csv)

<img class="compact-figure" src="../results/a3/group_size_tradeoff.png" alt="Đồ thị byte và MSE khi đổi cỡ nhóm">

<div class="page-break"></div>

## 5. Ưu điểm, nhược điểm và dạng dữ liệu

| Cơ chế | Ưu điểm đo được | Nhược điểm đo được |
| --- | --- | --- |
| MinMax toàn tensor | INT4 fixture gốc có MSE clipping bằng 0. | MSE tổng tăng từ 1,365e−4 lên 1,418e−3 khi có ngoại lai. |
| ACIQ-Laplace | Trên fixture INT4 gốc, MSE 4,111e−5, thấp hơn MinMax. | Trên fixture ngoại lai, riêng MSE clipping là 9,030e−4. |
| Group128Asym | Fixture gốc INT4 có MSE 2,076e−5, khoảng 36,5% thấp hơn Group128. | Nhóm lưới đối xứng tại độ dịch tâm 0 có MSE khoảng 1,687e−3, trong khi đối xứng có MSE gần 0. |
| Group128 đối xứng | Ngoại lai làm MSE fixture tăng 56%, thấp hơn mức tăng 10,4 lần của MinMax. | Ở G=128, ngoại lai 4σ và pG=2, chênh MSE so với ACIQ dương khoảng 6,64e−4. |

[Số đo fixture](../results/a3/method_comparison.csv) · [Dịch tâm có kiểm soát](../results/a3/midpoint_shift.csv) · [Kết quả theo mật độ](../results/a3/outlier_reversal_summary.csv)

Để tách hiệu ứng số mã, thử hai lưới affine có cùng hai đầu mút với 14 và 15 khoảng. Khi phần dư gần đều, độ lớn rounding xấp xỉ tỉ lệ với bình phương bước, cho dự báo tỉ lệ (14/15)². Trên mẫu cố ý nằm trên 15 mức đối xứng, lưới 14 khoảng tái tạo gần đúng tuyệt đối, còn lưới 15 khoảng làm lệch các vị trí nội suy. Do đó hiệu ứng thêm mã phụ thuộc vị trí trọng số so với lưới. Hai cột affine và cột Asym có zero-point nguyên trong bảng giúp tách thí nghiệm số mã khỏi thí nghiệm dịch tâm. [Đối chiếu lưới](../results/a3/midpoint_shift.csv)

<div class="page-break"></div>

## 6. Bảng quyết định và thí nghiệm nghịch

| Điều kiện quan sát | Lựa chọn trong phạm vi phép đo |
| --- | --- |
| Fixture INT8, cả ba đường | P100 là cực tiểu trong lưới đã quét. |
| Fixture INT4, cần scale mỗi tensor | Quét quanh P99,25; ACIQ cho một lựa chọn theo mô hình, có thể đối chiếu đường đo. |
| 4σ, G=128, pG=0,5 | Group128 thắng ACIQ; CI của Δ MSE nằm dưới 0. |
| 4σ, G=128, pG=1 | CI chứa 0; giữ cả hai ứng viên. |
| 4σ, G=128, pG=2 | ACIQ thắng Group128; CI nằm trên 0. |
| 8σ, G=128, pG=4 | Group128 và Asym thắng ACIQ; clipping đuôi lớn đổi thứ tự ưu tiên. |
| Mẫu khớp sẵn lưới đối xứng | Giữ Group128. Với các độ dịch dương đã thử, Asym thắng trên bộ mẫu này. |

[Nguồn quyết định theo mật độ](../results/a3/outlier_reversal_summary.csv) · [Nguồn phân vị](../results/a3/threshold_minima.csv) · [Nguồn dịch tâm](../results/a3/midpoint_shift.csv)

<!-- table:density -->

<img class="compact-figure" src="../results/a3/outlier_reversal.png" alt="Chênh lệch MSE khi quét pG ở hai biên độ ngoại lai">

¹ Δ MSE = MSE Group128 − MSE ACIQ trên cùng seed. Nếu cấy độc lập, xác suất nhóm có ngoại lai là 1−(1−p)^G. Thí nghiệm giữ đúng số ngoại lai nên dùng tỷ lệ nhóm có ngoại lai đo trực tiếp. Vị trí đổi hạng quan sát được nằm giữa pG=0,5 và pG=2 ở 4σ, với pG=1 chưa phân biệt được. Khi mỗi nhóm có xác suất gặp ngoại lai cao, nhiều scale bị giãn; song nếu biên độ ngoại lai lớn, bản thân việc cắt đuôi có thể đắt hơn giãn scale. Vì vậy quy tắc quyết định cần hai trục mật độ và biên độ. [Phép đo từng seed](../results/a3/outlier_reversal_runs.csv)

<div class="page-break"></div>

## 7. Định lượng bất định

<!-- table:model_ci -->

Với mỗi tài liệu i, lấy ΔLᵢ là tổng NLL của B trừ A và nᵢ là số token được chấm. Thống kê là ΣΔLᵢ/Σnᵢ. Bootstrap percentile 95% lấy lại 62 ID theo cặp trong 2.000 lượt, giữ token trong tài liệu cùng nhau. Với Group128Asym trừ Group128, CI là [−0,03040; −0,01752] ở INT4 và [−0,00378; −0,00305] ở INT8. Lần lặp FP32 trên cùng GPU cho chênh lệch NLL/token lớn nhất theo tài liệu bằng 0. [CI và số liệu lặp](../results/matrix/a3-final-20261206-232708/full/paired_ci.csv) · [Telemetry](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv)

CI giả định tài liệu đủ độc lập và đại diện. Mô phỏng với hiệu ứng đã biết cho độ phủ 86,4% ở 8 tài liệu và 94,6% ở 64 tài liệu. Độ phủ suy giảm khi số tài liệu ít, có phụ thuộc giữa bài hoặc lệch miền. [Mô phỏng coverage](../results/tv3/coverage.csv) · [Hàm ghép](../src/model_comparisons.py)

<!-- table:threshold_ci -->

CI vị trí ngưỡng trên fixture lấy lại các hàng nguồn trên một lưới ngưỡng cố định, rồi tìm cực tiểu trong mỗi lần lấy lại. Đối với so sánh ngoại lai tổng hợp, đơn vị ghép là seed. Bảng quyết định dùng 30 seed cho mỗi điểm. [Các lần đo theo seed](../results/a3/regime_runs.csv)

## 8. Dự đoán sai, giới hạn và điều sẽ làm khác

Dự đoán TV2 sai tại 8σ và pG=1: Δ MSE Group128 − ACIQ ≈ −0,101, vì lỗi cắt của ACIQ tăng nhanh hơn lợi ích giảm rounding. TV1 đúng ở p=0 với mức giảm MSE khoảng 65%. TV3 đúng tại các độ dịch dương đã thử. TV4 đúng ở 8σ và pG=4: 98,2% nhóm chứa ngoại lai, MSE cách MinMax khoảng 2,2%. [Dự đoán](du_doan.md) · [Mật độ](../results/a3/outlier_reversal_summary.csv) · [Dịch tâm](../results/a3/midpoint_shift.csv)

Ở INT8, MinMax có MSE cao hơn ACIQ nhưng PPL thấp hơn. Khi thiết kế lần tiếp theo, giữ MSE để giải thích nguồn sai số và dùng NLL ghép cặp để đánh giá tác động tới mô hình. [Ma trận full](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv)

**Ngân sách một phần mười.** Trần theo thời gian GPU-function là 156,7 giây trên cùng loại GPU. Giữ FP32, dùng cùng tập con và giảm số cửa sổ dựa trên pilot cùng phần cứng. [Thời gian và cấu hình](../results/kiem_chung.md)
