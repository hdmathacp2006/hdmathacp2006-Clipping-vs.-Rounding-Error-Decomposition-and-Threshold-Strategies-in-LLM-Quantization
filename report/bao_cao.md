# A3 · Cắt biên hay làm tròn?

Nhóm 01 · Phương pháp số cho Khoa học Dữ liệu · Phân công ở [phan_cong.md](phan_cong.md)

## 1. Bài toán, dữ liệu và sự thật đối chứng

Giữ cố định checkpoint Qwen3-1.7B-Base và WikiText-2 raw test; biến độc lập là lưới lượng tử và cách chọn biên cắt. Dữ liệu CPU chính là 21 khối liền kề (lớp 0, 13, 27 × 7 phép chiếu, mỗi khối 32 hàng nguyên quanh hàng chứa max abs(w), lưu BF16 gốc). Fixture 8.192 trọng số lấy cách 256 từ k_proj lớp đầu, cùng bản sao có trọng số lớn nhất nhân 10, dùng cho các ca kiểm tay và stress. Phép đo cấp mô hình lượng tử 196 projection. Sự thật đối chứng: trọng số gốc cho sai số trọng số; forward FP32 trên cùng cửa sổ cho chất lượng mô hình (lặp lại FP32 cho chênh NLL bằng 0); kiểm thử có đáp số tính tay (NLL của logit đồng đều bằng ln V, phân rã 4 phần tử, Group128 hai nhóm với MSE tròn = 126/39200). [Khối](../data/blocks/README.md) · [Cấu hình](../config.yaml) · [Kiểm thử](../tests/test_numerics.py)

**Trả lời bốn câu hỏi của học phần.**

1. *Cơ chế.* Bốn phương án chỉ khác cách đặt biên c và bước s: MinMax không cắt; ACIQ cắt theo nghiệm tối ưu của mô hình Laplace; Group128 đặt bước riêng cho mỗi 128 trọng số; Group128Asym thêm zero-point để lưới bám miền lệch tâm (§2.1).
2. *Độ chính xác và nguồn sai số.* Phép tách đo đúng tới cận làm tròn float64 (phần dư ≤ 3,3·10⁻⁵ lần cận γ, §3.1). Tại cực tiểu INT4 trên 21 khối, làm tròn chiếm 89% MSE (Group128), nhưng mỗi đơn vị MSE cắt làm tăng NLL/token gấp 5,1 lần (Group128) đến 16,9 lần (ACIQ) một đơn vị MSE tròn (§3.4). Theo tác hại lên mô hình, cắt là nguồn lớn hơn.
3. *Chi phí.* Mọi pha là O(N) thời gian và c·N byte bộ nhớ; c đếm từ mã khớp tracemalloc tới 0,01% (§4.1). Độ dốc thời gian dải lớn từ 0,87 đến 1,40.
4. *Mạnh, yếu.* Theo nhóm thắng khi ngoại lai ≥ 8σ, tức 91% tensor Qwen. ACIQ chỉ thắng khi ngoại lai nhỏ (4σ) mà dày (pG ≥ 2). Asym thắng 21/21 khối thật ở mọi G, nhưng thua lưới đối xứng khi nhóm đã nằm đúng trên lưới đó (§6). [Bảng quyết định trên khối](../results/a3/blocks_decision.csv)

## 2. Các phương án số học được so sánh

### 2.1 Cơ chế

Viết w cho trọng số gốc, x cho giá trị sau khi cắt, q cho mã và ŵ cho giá trị khôi phục. Với lưới đều có bước s và zero-point z, q = clip(round-even(x/s + z), qmin, qmax) và ŵ = s(q − z). Hai sai số có dấu là e꜀ = w − x và eᵣ = x − ŵ. Trên N trọng số, SSE tổng = SSE cắt + SSE tròn + 2Σe꜀eᵣ; mọi MSE chia cho cùng N. Khi hai biên nằm trên lưới, mỗi phần tử có ít nhất một sai số bằng 0, nên hạng chéo chỉ còn sai số làm tròn của số học hữu hạn. [Mã phân rã](../src/quantize.py)

| Phương án | Chọn biên và bước lượng tử |
| --- | --- |
| TV1 · MinMax | Toàn tensor, c = max abs(w), s = c/Q, z = 0, Q = 2^(b−1) − 1. Không cắt. |
| TV2 · ACIQ-Laplace | β = mean abs(w), c = min(uβ, max abs(w)), u giải u·e^u = 12Q² bằng chia đôi; s = c/Q, z = 0. |
| TV3 · Group128Asym | Mỗi nhóm: L = min(0, min w_g), U = max(0, max w_g), M = 2^b − 1, s = (U−L)/M, z = clip(round-even(−L/s), 0, M). Biên thực [−zs, (M−z)s]. |
| TV4 · Group128 | Mỗi nhóm: c_g = max abs(w_g), s_g = c_g/Q, z = 0. Ngoại lai chỉ giãn bước của nhóm chứa nó. |

ACIQ cực tiểu proxy 2β²e^(−c/β) + s²/12, nên nghiệm proxy có thể lệch cực tiểu đo trực tiếp. Nhóm lấy liên tiếp theo thứ tự flatten từng hàng, G = 128. INT4 đối xứng có 15 mức, bất đối xứng 16 mã; làm tròn z có thể dịch biên và gây cắt ngay tại P100. [Đối chiếu proxy](../results/a3/aciq_proxy.csv)

### 2.2 Cài đặt lấy từ đâu

| Phần | Hàm thư viện | Phiên bản |
| --- | --- | --- |
| Làm tròn, cắt, phân vị (CPU) | `numpy.rint` (half-even), `numpy.clip`, `numpy.quantile` (nội suy tuyến tính), tổng float64 | NumPy 2.5.4 |
| Cùng các phép trên GPU | `torch.round`, `torch.clamp`, `torch.quantile`; parity với NumPy được kiểm thử | PyTorch 2.15.0, CUDA 13.2 |
| Checkpoint, mô hình | `safetensors`, `AutoModelForCausalLM` (SDPA) | safetensors 0.8.0, transformers 4.57.6 |
| Nhóm tự viết | Phân rã SSE, chia đôi ACIQ, codec INT4, bootstrap ghép cặp, benchmark, hồi quy log–log | [src/](../src/sweep.py) |

Phiên bản GPU lấy từ [snapshot](../data/saved_runs/matrix/a3-final-20261206-232708/full/matrix.json); phiên bản CPU ghim trong [requirements.txt](../requirements.txt).

## 3. Độ chính xác: sai số đo được và nguồn gốc

### 3.1 Kết quả chính

![Kết quả chính: MSE cắt, tròn và tổng trên 21 khối liền kề](../results/a3/blocks_threshold_curves.png)

*Kết quả chính của đồ án. Trung vị MSE/σ² của từng nguồn trên 21 khối liền kề, dải là P10–P90 giữa các tensor; trục x là phần trăm abs(w) nằm trên ngưỡng (symlog), đường chấm là trung vị ngưỡng tối ưu p\*.*

<!-- table:blocks -->

Ở INT4, ngưỡng tối ưu nằm trong P98,5–P99,95 tùy tensor; tại đó làm tròn chiếm 89% MSE ở Group128 và 54% ở per-tensor. Ở INT8, trung vị p* là P99,999 và chỉ 5–19% tensor có p* = P100. Biên độ max/σ của khối từ 6 (v_proj) đến 52 (27.k_proj) giải thích độ trải p*. Với lưới bất đối xứng, p giữ khoảng trung tâm từ phân vị (1−p)/2 đến (1+p)/2 trong từng nhóm. [Đường từng khối](../results/a3/blocks_sweep.csv) · [Hình phụ trên fixture](../results/a3/threshold_curves.png)

Phép đo được kiểm bằng cận làm tròn của chính nó. Phần dư của đồng nhất SSE trên 2.208 hàng quét nhỏ hơn cận γ_(n+10) (u = 2⁻⁵³) ít nhất 3.700 lần. Mô hình khôi phục ŵ ở FP32 còn MSE đo ở FP64; trên 21 khối, chênh lệch nằm trong cận (2u₃₂ + u₃₂²)·abs(ŵ) ở mọi phần tử và MSE chỉ đổi tối đa 2·10⁻⁷ tương đối. Vì vậy MSE đo ở FP64 chính là MSE mô hình thấy.

<!-- table:bounds -->

### 3.2 Fixture gốc, ngoại lai và mã 0

<!-- table:methods -->

Trên fixture INT4, cực tiểu Group128 tại P99,75 giảm MSE 11,5% so với P100; đây là đặc thù của fixture, vì trung vị trên 21 khối là P99,5. Khi tăng biên độ ngoại lai, ACIQ chuyển sang cắt chi phối, còn hai phương án theo nhóm vẫn do làm tròn chi phối. Cột "tỉ lệ về mã 0" cho cơ chế của sai số tròn ở INT4 per-tensor: fixture có max/σ ≈ 7,5, bước MinMax s = max/7 gần bằng σ, nên 45,6% trọng số bị làm tròn về 0 (ACIQ 23,9%, Group128 22,2%, Asym 18,2%). Tensor thật có max/σ trung vị gần gấp đôi (§6.1), bước MinMax còn thô hơn; đó là cơ chế dẫn tới PPL 1,6·10⁷ ở §3.4. [Cực tiểu](../results/a3/threshold_minima.csv) · [Từng cấu hình](../results/a3/method_comparison.csv)

### 3.3 Định dạng và epsilon

FP16 có u = 2⁻¹¹, epsilon 2⁻¹⁰, giá trị hữu hạn lớn nhất 65504. BF16 có u = 2⁻⁸, epsilon 2⁻⁷ và 8 bit mũ như FP32, nên không tràn nhưng mất chữ số. Cận cho số chuẩn là u·abs(w); gần 0 thêm nửa bước số dưới chuẩn. Checkpoint gốc là BF16, và "FP32" trong đồ án là BF16 chuyển chính xác lên FP32. Vì vậy lưu BF16 khôi phục đúng từng bit (logits L2 = 0 ở §3.4). Trên fixture, FP16 đổi 1 giá trị và BF16 không đổi giá trị nào. Ca stress đưa một đầu vào vượt 65504: FP16 tràn đúng 1 lần, BF16 không tràn. Không có vi phạm cận nào. [Số đo và cận](../results/a3/float_storage.csv)

### 3.4 Đo trên toàn mô hình

<!-- table:model -->

Ma trận full chạy 11 cấu hình trên cùng A100 80GB PCIe, 62 tài liệu, 298.876 token, một đối chứng FP32 chung. Group128Asym có PPL thấp nhất ở INT4 (14,151) và INT8 (11,589). FP16 có logits L2 0,244 nhưng PPL không đổi. Lượt kiểm quy tắc k (§6.1) đo thêm sai số đầu ra trên 18.438 vị trí logit: Group128 INT4@P100 có L2 tương đối 0,146 và KL(FP32 ‖ lượng tử) 0,287 nat/vị trí. ΔNLL của nó (0,2247) khớp ma trận full trên một biến thể A100 khác. [Ma trận full](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv)

**MSE trọng số không dự báo được PPL, vì mỗi đơn vị MSE cắt đắt hơn nhiều so với MSE tròn.** ACIQ INT8 có MSE thấp hơn MinMax INT8 khoảng 4 lần và chỉ cắt 0,0028% trọng số, nhưng NLL/token tăng 0,023 (CI 95% [0,018; 0,028]). Để đo từng nguồn, một lượt GPU riêng (cùng 62 tài liệu) dựng hai biến thể từ phép phân rã ở §2.1: chỉ cắt, ŵ = x, mang đúng e꜀; và chỉ làm tròn, ŵ = ŵ_đủ + e꜀, mang đúng eᵣ. Kiểm thử xác nhận SSE của hai biến thể bằng đúng SSE cắt và SSE tròn. Với k = ΔNLL/MSE, k_cắt/k_tròn là 16,9 [16,2; 17,6] ở ACIQ INT4, 11,1 [10,2; 12,1] ở ACIQ INT8, và 5,1 [4,7; 5,5] ở Group128 INT4. [Lượt GPU](../data/saved_runs/decompose/e2-20261207/full/decompose.json) · [Mã biến thể](../src/decompose.py)

<!-- table:sources -->

**Cơ chế, đo trên 21 khối.** Với đầu vào x ~ N(0, I), sai số đầu ra của lớp do cắt, E꜀·x, tương quan dương với tín hiệu W·x: trung vị +0,23 (ACIQ INT4, khoảng +0,08 đến +0,46) và +0,22 (Group128). Sai số do làm tròn không tương quan (trung vị trong ±0,012). Cắt luôn kéo trọng số lớn nhất về 0 nên co đầu ra theo đúng hướng tín hiệu; sai số tròn là nhiễu không dấu và triệt tiêu trong tích vô hướng. Đó là lý do k_cắt > k_tròn. Trong một lớp tuyến tính, hai nguồn cộng tính (tỉ số tương tác R = 0,999–1,001). Phần siêu cộng tính đo trên mô hình (ΔNLL đủ − tổng hai biến thể = +0,669 [0,648; 0,690] ở ACIQ INT4, chỉ +0,014 ở Group128 INT4) vì vậy sinh ra khi sai số lan qua nhiều lớp phi tuyến, không phải trong từng phép nhân ma trận. [Số đo](../results/a3/signal_correlation.csv)

<!-- table:signal -->

## 4. Độ phức tạp và chi phí

### 4.1 Chọn biên và lượng tử

MinMax đọc N phần tử; ACIQ đọc N rồi chia đôi K vòng, O(N + K); phương án theo nhóm quét N phần tử và tính ⌈N/G⌉ scale, O(N). Nhánh phân vị trong nhóm dùng introselect, O(G) trung bình mỗi nhóm. Bộ nhớ được đếm trước khi đo từ các mảng trung gian trong [src/ops.py](../src/ops.py). Pha chọn biên per-tensor chỉ giữ một bản abs(w) float64: c = 8 byte/trọng số. Lượng tử per-tensor giữ clipped, restored và ba mảng sai số float64 (40 B), mã int64 (8 B) và hai mặt nạ bool (2 B): c = 50. Group128 cộng thêm scale và mảng phân vị theo nhóm (49 + 16/G), Asym thêm zero-point (57 + 56/G). Hệ số góc của peak tracemalloc giữa hai cỡ lớn nhất khớp c lý thuyết tới 0,01%. Peak RSS toàn tiến trình có độ dốc thấp hơn (0,1–0,6) vì có nền cố định của Python và NumPy.

<!-- table:complexity -->

Benchmark đo trung vị 5 lần mỗi cỡ, trong tiến trình riêng, ở 9 cỡ từ 4.096 đến 4.194.304; dải lớn bắt đầu tại 262.144. Cỡ 8M và 16M chạy riêng bằng [bench_large.py](../scripts/bench_large.py). CI độ dốc lấy lại các lần lặp của từng cỡ rồi hồi quy lại trên trung vị. Pha chọn biên có độ dốc 0,87–1,09; ba trong bốn CI chứa 1 hoặc nằm dưới 1 (riêng ACIQ [1,07; 1,14]). Pha lượng tử có độ dốc 1,08–1,40, ba trong bốn CI nằm trên 1. Số đo giải thích chênh lệch này bằng bộ đệm. Bộ làm việc của pha lượng tử (8 + c ≈ 58–65 byte/trọng số) vượt L2 (14 MiB) và L3 (18 MiB) của máy ở N ≈ 224.000–330.000, ngay đầu dải lớn. Ngoài L3, ns/trọng số của mọi pha lượng tử tăng 1,2–2,2 lần so với trong L2. Pha chọn biên (16–24 byte/trọng số) chỉ vượt L3 ở N ≈ 0,8–1,2 triệu và không có bước tăng nhất quán. Lượt thứ hai độc lập ([bench_large.py](../scripts/bench_large.py), 11 cỡ tới 16.777.216) cho cùng kết luận. Pha lượng tử chậm 1,17–1,40 lần ngoài L3, pha chọn biên không có bước tăng (0,58–1,07 lần). Khi mọi điểm của dải lớn đã ra ngoài bộ đệm, độ dốc trở về 0,85–1,05. Vậy độ dốc > 1 ở dải tới 4 triệu là do đầu dải còn nằm trong bộ đệm, không phải do thuật toán. Hai lượt đều chạy khi máy chỉ còn 1–1,5 GB RAM trống, nên từng điểm còn nhiễu; kết luận dựa trên trung vị nhiều cỡ ở mỗi phía mốc. [Lượt lớn](../results/tv3/large/complexity_slopes.csv) [Mốc bộ đệm](../results/tv3/cache_levels.csv) · [Đồ thị](../results/tv3/ns_per_weight.png) · [log–log](../results/tv3/complexity.png)

### 4.2 Giải lượng tử và nhân ma trận theo định dạng

Khôi phục về FP32 đọc payload và ghi 4N byte, O(N) cho mọi định dạng; khác nhau ở hằng số. INT4 phải tách hai mã mỗi byte rồi nhân scale theo nhóm; INT8 đổi kiểu rồi nhân scale; FP16/BF16 chỉ đổi kiểu.

<!-- table:dequant -->

Chi phí suy luận theo định dạng đo bằng một phép y = W·X cỡ projection thật trên CPU. FP16, BF16 và INT8 đều tốn khoảng 7 lần FP32 vì phải khôi phục 12,6 triệu trọng số trước khi nhân; INT4 tốn 12 lần vì thêm bước tách mã. Phép nhân trực tiếp trên FP16 chậm 224 lần, vì NumPy không có kernel FP16. Sai số tương đối của y tăng từ 2·10⁻⁴ (FP16) lên 0,12 (INT4). Trên GPU, ma trận khôi phục về FP32 trước forward, nên forward của mọi biến thể gần như bằng nhau (0,52 s); chỉ thời gian khôi phục từ tệp khác nhau (1,03–1,60 s). [Mã đo](../src/complexity.py)

<!-- table:matmul -->

### 4.3 Byte lưu trữ và cỡ nhóm

Với N chia hết cho G, mã b bit và một scale FP32 mỗi nhóm tốn b + 32/G bit/trọng số; Group128Asym thêm 8/G cho zero-point uint8. Trên nhóm liền kề thật, MSE của Asym bằng 0,67–0,72 lần lưới đối xứng (trung vị theo G), thấp hơn ở cả 21 khối với mọi G. G = 32 → 512 làm MSE INT4 tăng khoảng 2,5 lần trong khi chỉ bớt 0,94 bit/trọng số. Asym G = 256 (4,16 bit) có MSE thấp hơn đối xứng G = 128 (4,25 bit). [Đồ thị](../results/a3/blocks_group_size_tradeoff.png) · [Từng khối](../results/a3/blocks_group_grids.csv)

<!-- table:group_grid -->

## 5. Ưu điểm và nhược điểm

### 5.1 Bảng đối chiếu

| Cơ chế | Ưu điểm đo được | Nhược điểm đo được |
| --- | --- | --- |
| MinMax toàn tensor | MSE cắt = 0; INT8 cho PPL 12,35, tốt hơn ACIQ INT8 (12,64) dù MSE cao hơn khoảng 4 lần. | INT4: 45,6% trọng số fixture về mã 0, PPL 1,6·10⁷. Ngoại lai ×10 làm MSE fixture tăng 10,4 lần. |
| ACIQ-Laplace | MSE fixture INT4 thấp hơn MinMax 3,3 lần; chọn biên O(N + K). | Cắt 0,0028% trọng số ở INT8 mà NLL/token tăng 0,023; mỗi đơn vị MSE cắt hại gấp 11–17 lần MSE tròn. |
| Group128Asym | MSE INT4 thấp hơn Group128 25–37% (trung vị 30%) trên 21/21 khối; PPL thấp nhất ở INT4 và INT8. | Thêm 8/G bit/trọng số; trên nhóm đã khớp lưới đối xứng (dịch tâm 0) MSE 1,687e−3 so với gần 0. |
| Group128 đối xứng | Ngoại lai ×10 chỉ làm MSE fixture tăng 56%; MSE cắt = 0. | Với ngoại lai 4σ và pG = 2, MSE cao hơn ACIQ 6,64e−4 (CI > 0). |

[Số đo fixture](../results/a3/method_comparison.csv) · [Ma trận full](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv) · [Dịch tâm](../results/a3/midpoint_shift.csv) · [Theo mật độ](../results/a3/outlier_reversal_summary.csv)

### 5.2 Số mã và dịch tâm

Thử hai lưới affine cùng hai đầu mút với 14 và 15 khoảng. Khi phần dư gần đều, MSE tròn tỉ lệ với s² nên dự báo tỉ lệ (14/15)². Trên mẫu 128 phần tử nằm đúng 15 mức đối xứng, lưới 14 khoảng có MSE 6,4e−33, còn lưới 15 khoảng có MSE 1,41e−3. Khi dịch tâm mẫu tới nửa khoảng, MSE của lưới đối xứng tăng từ gần 0 lên 9,57e−3, còn Group128Asym nằm trong 1,41e−3–1,69e−3. Lợi ích của mã thêm phụ thuộc vị trí trọng số so với lưới. Trên khối thật không nhóm nào nằm đúng lưới đối xứng, nên Asym luôn thắng (§4.3). [Đối chiếu lưới](../results/a3/midpoint_shift.csv)

## 6. Bảng quyết định và thí nghiệm nghịch

### 6.1 Bảng quyết định

<!-- table:decision -->

Bảng được áp lên 21 khối thật bằng max/σ và pG ở ngưỡng 4σ đo trên chính khối. Ở 18/18 khối ≥ 8σ, bảng chọn đúng phương án có MSE thấp nhất. Ba v_proj (6,1–7,3σ, pG ≤ 0,06) rơi vào hàng "4σ, pG ≤ 0,5" nên bảng chọn Group128, nhưng Asym thắng cả ba. Hàng đó dựng trên Laplace tổng hợp quanh 0, còn nhóm thật luôn lệch tâm, nên hàng "nhóm lệch tâm" phải xét trước. Không khối thật nào có pG ≥ 1 (lớn nhất 0,77); hai hàng ACIQ chỉ có bằng chứng tổng hợp. Trên 196 tensor, max/σ trung vị 14,7 và 91% tensor ≥ 8σ. [Đặc tính](../results/a3/qwen_tensor_traits.csv)

<!-- table:block_decision -->

**Từ phát hiện đến quy tắc.** Chọn p cực tiểu k·MSE cắt + MSE tròn + MSE chéo trên từng khối, với k đo trên đúng lưới đó. Group128 INT4 (k = 5,1; siêu cộng tính chỉ +0,014): quy tắc dời trung vị p* từ P99,5 lên P99,9. Cả 21/21 khối nằm trong [P99,9; P99,99], và hai đầu CI của k cho cùng kết quả. Group128 INT8: k = 1,34 nên quy tắc trùng cực tiểu MSE, P99,999. Dữ liệu GPU sẵn có cùng chiều: P100 tốt hơn P99,75 ở INT4 (ΔNLL +0,077 [0,072; 0,082]) và INT8 (+0,026 [0,024; 0,028]). ACIQ INT4 bị loại vì phần siêu cộng tính +0,669 lớn hơn cả tác hại riêng của làm tròn.

**Kiểm trên mô hình: quy tắc sai.** Lượt GPU riêng (62 tài liệu, FP32, P100 và P99,9 trong cùng lượt; cấu hình `decompose_run` của [config.yaml](../config.yaml)) cho ΔNLL(P99,9 − P100) = +0,0554 [0,0506; 0,0599]. Ở P99,9, MSE trọng số thấp hơn P100, nhưng PPL lên 15,32 so với 14,50; KL tăng từ 0,287 lên 0,331, L2 tương đối từ 0,146 lên 0,154. Với k = 5,1, quy tắc dự báo P99,9 thắng 0,0064 nat/token. Muốn P99,9 thắng, k phải dưới 13,0. Giữ k_tròn của lượt E2, số đo ngầm định k_cắt/k_tròn ≈ 81 ở P99,9, gấp khoảng 16 lần giá trị đo tại P99,75. Tác hại trên mỗi đơn vị MSE cắt vì vậy không cố định: cắt chỉ vài trọng số lớn nhất đắt hơn nhiều so với cắt một dải đuôi rộng. Quy tắc k ngoại suy một độ dốc cục bộ nên hỏng; ở INT4, P100 vẫn là lựa chọn an toàn. [Lượt GPU](../data/saved_runs/decompose/krule-20261208/full/decompose.json) · [Tương phản](../results/a3/source_contrasts.csv)

<!-- table:k_rule -->

### 6.2 Thí nghiệm nghịch

<!-- table:density -->

1. Group128 thắng ở mọi mức ngoại lai 8σ nhưng thua ACIQ khi ngoại lai 4σ mà dày (pG ≥ 2; điểm đổi hạng giữa pG = 0,5 và 2, 30 seed ghép cặp). Khi gần như nhóm nào cũng có ngoại lai làm giãn bước, cắt ngoại lai nhỏ rẻ hơn giãn bước.
2. Group128Asym, phương án có PPL tốt nhất, thua lưới đối xứng khi nhóm nằm đúng lưới đối xứng (§5.2).
3. ACIQ INT8 có MSE nhỏ hơn MinMax nhưng PPL tệ hơn (§3.4).
4. Group128@P99,75 có MSE trọng số INT4 thấp hơn P100 7,2% nhưng PPL tệ hơn (15,66 so với 14,50): cực tiểu MSE không phải cực tiểu PPL.

[Từng seed](../results/a3/outlier_reversal_runs.csv) · [Hình](../results/a3/outlier_reversal.png)

## 7. Định lượng bất định

<!-- table:model_ci -->

Với mỗi tài liệu i, ΔLᵢ là tổng NLL của B trừ A và nᵢ là số token được chấm; thống kê là ΣΔLᵢ/Σnᵢ. Bootstrap percentile 95% lấy lại 62 ID theo cặp trong 2.000 lượt, giữ token trong tài liệu cùng nhau. Độ phủ của CI được kiểm bằng plasmode: lấy lại chính 62 cặp (ΔLᵢ, nᵢ) thật của Group128 INT4 so với FP32, nên hiệu ứng thật đã biết. Kịch bản cụm nhân bản mỗi tài liệu m lần, mô phỏng các bài liên quan nhau. [CI ghép cặp](../results/matrix/a3-final-20261206-232708/full/paired_ci.csv)

<!-- table:coverage -->

| Giả định | Kiểm tra | Khi nào hỏng |
| --- | --- | --- |
| Tài liệu độc lập | Plasmode độc lập, 62 tài liệu: 93,4% | Tài liệu theo cụm: 81,6% (m = 2), 63,4% (m = 4) |
| Đủ số tài liệu | Gauss: 86,4% ở 8 tài liệu, 95,2% ở 62 | Dưới 16 tài liệu, độ phủ < 92% |
| Lưới ngưỡng rời rạc | 16 ứng viên; CI ngưỡng per-tensor INT8 trên fixture [P99,975; P99,999], không chạm biên | p* nằm giữa hai ứng viên: sai tới một bước lưới |
| Dữ liệu tổng hợp Laplace | Bảng quyết định áp lên 21 khối: 18/21 khớp | Khối < 8σ: nhóm thật lệch tâm, bảng chọn sai 3/3 |
| k hằng theo ngưỡng | Lượt GPU P99,9 so với P100 | Hỏng: k ngầm định ≈ 81 ở P99,9, so với 5,1 ở P99,75 |
| Một checkpoint, một miền | k và PPL đo trên Qwen3-1.7B, WikiText-2 | Chưa kiểm; k có thể khác ở mô hình hoặc miền khác |

Mọi đại lượng chính có khoảng tin cậy: p* giữa tensor (bootstrap tensor, §3.1), độ dốc (bootstrap lần lặp, §4.1), k_cắt/k_tròn và ΔNLL (ghép cặp theo tài liệu), so sánh tổng hợp (30 seed ghép cặp). CI ngưỡng per-tensor INT4 trên fixture là [0,1104; 0,1240]. [Ngưỡng](../results/a3/threshold_uncertainty.csv) · [Theo seed](../results/a3/regime_runs.csv)

## 8. Hạn chế, dự đoán sai và điều sẽ làm khác

### 8.1 Đối chiếu với tệp dự đoán

| Dự đoán ([du_doan.md](du_doan.md)) | Kết quả | Nguyên nhân số học |
| --- | --- | --- |
| λ-1, λ-2: tăng λ không hạ ngưỡng; INT4 λ = 5 hy sinh MSE tổng để giảm cắt | Đúng | λ chỉ nhân hạng cắt; MSE tổng 5,06e−5 so với 3,83e−5. |
| λ-3: NLL/token của λ = 5 thấp hơn λ = 1 | Đúng | Δ = −1,158, CI [−1,191; −1,127]: bớt cắt có lợi dù MSE tăng. |
| TV1: Laplace sạch, Group128 giảm MSE ≥ 50% so với MinMax | Đúng (khoảng 65%) | Max toàn tensor làm bước lớn cho mọi nhóm. |
| TV2: 8σ, ACIQ thắng Group128 từ pG ≥ 1 | **Sai** | Δ Group − ACIQ = −0,101 ở pG = 1: lỗi cắt ngoại lai 8σ tăng nhanh hơn lợi ích giảm bước. |
| TV3: mọi độ dịch tâm dương ưu tiên Asym | Đúng | Lưới đối xứng tốn mã ở phía ít dữ liệu. |
| TV4: p = 1/32, 8σ, > 95% nhóm có ngoại lai, Group128 trong 5% của MinMax | Đúng (98,2% nhóm, cách 2,2%) | Khi hầu hết nhóm chứa ngoại lai, mọi scale nhóm bằng max. |

Chỉ λ-3 chắc chắn là dự đoán mù (lượt GPU tv3-20261206-160353); TV1–TV4 ghi sau khi đã xem fixture và ma trận cũ. Các lượt E1–E3 và lượt kiểm quy tắc k bác bỏ năm giả định:

| Giả định | Kết quả | Nguyên nhân số học |
| --- | --- | --- |
| Ở INT8, ngưỡng tối ưu là P100 | **Sai**: trung vị P99,999; chỉ 5–19% tensor ở P100 | Lưới cũ dừng ở P99,99; cắt khoảng 0,001% đuôi vẫn giảm bước đủ để bù. |
| p* Group128 INT4 gần như giống nhau giữa tensor | **Sai**: trải P99–P99,95 | max/σ của khối từ 6 đến 52. |
| Cực tiểu MSE (P99,75) tốt hơn hoặc ngang P100 về PPL | **Sai**: tệ hơn 8,0% (INT4), 2,7% (INT8) | k_cắt/k_tròn = 5,1: giảm MSE tròn không bù được MSE cắt. |
| Bảng quyết định tổng hợp áp đúng cho tensor thật | **Sai một phần**: 18/21 | Nhóm thật lệch tâm (§6.1). |
| Quy tắc k (k = 5,1): Group128 INT4@P99,9 tốt hơn P100 | **Sai**: ΔNLL +0,0554 [0,0506; 0,0599] | k không cố định theo ngưỡng: k ngầm định ≈ 81 ở P99,9 so với 5,1 ở P99,75. |

### 8.2 Hạn chế và điều sẽ làm khác

- **k chỉ đo ở một ngưỡng.** Quy tắc k hỏng vì k phụ thuộc ngưỡng; muốn dùng lại phải đo k tại nhiều ngưỡng (P99,9, P99,99) rồi chọn trên đường k(p). KL và L2 tương đối mới có cho Group128 INT4; ma trận định dạng cũ chỉ ghi 1 vị trí logit mỗi cửa sổ.
- **Khối hơi thiên về đuôi** vì giữ hàng chứa max; pG của 196 tensor đầy đủ chưa đo.
- **Tác hại không cộng tính qua nhiều lớp** (+0,669 ở ACIQ INT4 dù một lớp cho R ≈ 1), nên không cộng k·MSE để dự báo PPL khi cắt nhiều.
- **Benchmark trên máy bận** (1–1,5 GB RAM trống), mới có 2 lượt độc lập; sẽ chạy thêm trên máy rảnh.

**Ngân sách một phần mười** (156,7 giây GPU-function): giữ FP32 làm đối chứng và cùng tập con cho mọi phương án, giảm cửa sổ theo pilot. Với 8 tài liệu độ phủ chỉ 86,4%, nên CI phải được báo là kém tin cậy hơn. [Thời gian GPU](../results/gpu_runs.csv)
