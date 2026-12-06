# A3 · Cắt biên hay làm tròn?

## 1. Bài toán, dữ liệu và sự thật đối chứng

Giữ Qwen3-1.7B-Base và WikiText-2 cố định. Checkpoint, tập đánh giá và SHA-256 của mẫu CPU được ghi trong [nguồn dữ liệu](../data/SOURCE_AND_LICENSE.md). MSE trọng số được đối chiếu bằng phép đo trực tiếp trên từng ứng viên ngưỡng. Chất lượng mô hình và chuẩn chênh logits dùng forward FP32 làm chuẩn. Mẫu CPU là một tập con có thứ tự của k_proj lớp 0. Các kết quả cấp mô hình có run ID riêng.

## 2. Các phương án số học được so sánh

| Phương án | Cơ chế |
|---|---|
| TV1 · MinMax | Lấy cực đại trị tuyệt đối từng tensor làm ngưỡng. |
| TV2 · ACIQ-Laplace | Ước lượng scale Laplace từ trung bình trị tuyệt đối rồi giải u exp(u) = 12 qmax² bằng chia đôi. |
| TV3 · Histogram | Chấm các cạnh bin theo clipping xấp xỉ có trọng số cộng rounding xấp xỉ. Dùng tổng tích lũy của các bin đuôi. |
| TV4 · Group128 | Chia tensor đã flatten thành các nhóm liên tiếp rồi chọn một scale MinMax mỗi nhóm. Sai số dùng số phần tử thật. |

Các phép lượng tử nguyên đều đối xứng và zero point bằng 0. Bước lượng tử là c/qmax với qmax = 2^(b−1)−1. Với định dạng float, số bit mũ và định trị quy định dải động và độ phân giải. FP32 dùng 8 bit mũ và 23 bit phần trị lưu trữ. FP16 dùng 5 bit mũ và 10 bit phần trị. Epsilon gần 1 lần lượt là 2^−23 và 2^−10. Ma trận đánh giá đo FP16 lưu trữ và forward từ trọng số phục hồi về FP32. Phiên bản các thư viện CPU ghi trong [requirements.txt](../requirements.txt). Thư viện GPU ghi theo run.

## 3. Độ chính xác: sai số đo được và nguồn gốc

**Kết quả chính:** [Đường cong clipping, rounding, tổng MSE và cực tiểu](../results/a3/threshold_curves.png).

Clipping MSE đo sai khác từ trọng số gốc đến giá trị đã kẹp. Rounding MSE đo từ giá trị đã kẹp đến giá trị tái tạo. Tổng MSE đo trực tiếp từ trọng số gốc đến giá trị tái tạo. Mọi đại lượng đều chia số trọng số thật. Hạng chéo được ghi để kiểm tra phân rã.

[Đường quét](../results/a3/percentile_sweep.csv), [cực tiểu trên lưới](../results/a3/threshold_minima.csv) và [điểm bốn selector](../results/a3/method_comparison.csv) được sinh từ cùng fixture và bit-width. MinMax, ACIQ và histogram chia sẻ đường quét per-tensor. Với Group128, cùng một phân vị được áp dụng riêng trong từng nhóm. Cực tiểu chỉ xác định trong tập điểm đã đo. Trên mẫu gốc INT4, cực tiểu per-tensor nằm ở P99,25 với MSE 3,8322 × 10⁻⁵. Cực tiểu group-wise nằm ở P99,75 với MSE 2,8940 × 10⁻⁵. Rounding lớn hơn clipping tại cả hai điểm. P100 của Group128 có MSE 3,2710 × 10⁻⁵ trên cùng mẫu.



### Hệ quả trên toàn mô hình

Ma trận `a3-matrix-20261206-003232` dùng cùng 62 tài liệu và 298.876 token của WikiText-2 trên một A100 80GB PCIe. Logits L2 là chuẩn trên các vị trí được lấy mẫu giống nhau. Thời gian là trung vị của các lượt forward đo theo cùng quy trình. Byte là dung lượng các tệp trọng số đã lưu. [Bảng số gốc](../results/matrix/a3-matrix-20261206-003232/full/format_comparison.csv).

| Cấu hình | Perplexity | Logits L2 | Forward (s) | Trọng số (byte) |
|---|---:|---:|---:|---:|
| FP32 đối chứng | 11,58 | 0,00 | 0,51456 | 6.882.415.323 |
| FP16 lưu trữ | 11,58 | 0,24 | 0,51232 | 4.063.557.850 |
| INT4 MinMax | 16.250.839,00 | 218.556,95 | 0,51277 | 1.949.883.259 |
| INT4 ACIQ | 85,69 | 67.303,23 | 0,51687 | 1.949.885.411 |
| INT4 Histogram | 85,90 | 70.003,78 | 0,51410 | 1.949.885.291 |
| INT4 Group128 | 14,50 | 26.805,95 | 0,51515 | 1.993.944.835 |
| INT8 MinMax | 12,35 | 11.667,62 | 0,51701 | 2.654.527.267 |
| INT8 ACIQ | 12,64 | 23.131,85 | 0,51900 | 2.654.529.075 |
| INT8 Histogram | 12,11 | 17.617,95 | 0,51603 | 2.654.529.027 |
| INT8 Group128 | 11,63 | 2.341,81 | 0,51585 | 2.698.588.435 |

Ở INT4, Group128 đạt perplexity 14,50, thấp nhất trong bốn cấu hình INT4. So với Histogram INT4, tệp Group128 lớn hơn 44.059.544 byte, khoảng 2,26% dung lượng trọng số toàn mô hình. Ở INT8, MinMax có perplexity thấp hơn ACIQ dù MSE trọng số cao hơn. Đây là bằng chứng thêm rằng MSE trọng số và chất lượng dự đoán có thể xếp hạng khác nhau. [Phép đo cùng điều kiện](../results/matrix/a3-matrix-20261206-003232/full/format_comparison.csv).

## 4. Độ phức tạp và chi phí

Chọn MinMax bằng một phép giảm cực đại tốn tuyến tính theo số trọng số. ACIQ thêm số vòng chia đôi cố định sau phép thống kê. Histogram thêm bước tính điểm theo số bin. Nhánh NumPy dùng mảng cạnh bin nên cấu trúc nội bộ của NumPy cũng ảnh hưởng thời gian. Group128 đọc trọng số và tính cực đại theo nhóm, rồi dùng thêm mảng scale theo số nhóm. Quantize và phân rã sai số tạo các mảng tuyến tính theo số trọng số.

[Số đo từng lần](../results/tv3/complexity_loglog.csv) và [hồi quy theo pha và phương án](../results/tv3/complexity_slopes.csv) được đo trên CPU với tiến trình riêng mỗi cỡ. Thời gian dùng trung vị. Peak RSS gồm bộ nhớ nền, đầu vào và cấp phát tạm, nên độ dốc trong dải đo có thể thấp hơn bậc của phần tăng thêm. [Quét cỡ nhóm](../results/a3/group_size_sweep.csv) ghi số byte gói NPZ fixture gồm mã, scale FP32 và metadata. [Số byte toàn mô hình](../results/matrix/a3-matrix-20261206-003232/full/format_comparison.csv) đo từ các tệp được serializer ghi ra. SHA-256 kiểm tra toàn vẹn của snapshot kết quả. Các biến thể được phục hồi về FP32 trước forward, nên kết quả thời gian mô tả quy trình này. Mọi cấu hình full dùng cùng GPU trong run, còn pilot dùng bản SXM4.

## 5. Ưu điểm và nhược điểm

| Phương án | Bằng chứng cho lợi thế | Bằng chứng cho giới hạn |
|---|---|---|
| MinMax | Clipping bằng 0 trên mẫu gốc và mẫu outlier INT4. | MSE tăng từ 1,3652 × 10⁻⁴ lên 1,4178 × 10⁻³ sau khi tăng một outlier. [Số đo](../results/a3/method_comparison.csv) |
| ACIQ | MSE mẫu gốc INT4 là 4,1109 × 10⁻⁵, thấp hơn MinMax 69,9%. [Số đo](../results/a3/method_comparison.csv) | Với outlier INT8, clipping ước lượng là 8,6934 × 10⁻⁸, còn phép đo trực tiếp là 8,0201 × 10⁻⁴. [Số đo](../results/a3/aciq_proxy.csv) |
| Histogram | Với 128 bin, mẫu gốc INT4 và λ=5 chọn đúng cạnh tối ưu của mục tiêu có trọng số. | Với outlier và cùng thiết lập, mục tiêu có trọng số thực cao hơn 144,3% so với cạnh tối ưu. [Đối chiếu cạnh bin](../results/a3/histogram_objective_summary.csv) |
| Group128 | Trên mẫu gốc INT4, MSE Group128 là 3,2710 × 10⁻⁵, thấp hơn MinMax per-tensor. [Số đo](../results/a3/method_comparison.csv) | Gói NPZ fixture 5.618 byte tại G=128, so với 5.366 byte khi cả tensor là một nhóm. [Byte đo trên tệp](../results/a3/group_size_sweep.csv) |

## 6. Bảng quyết định và thí nghiệm nghịch

[Bảng quyết định](../results/a3/decision_table.csv) ghi tỷ lệ và độ lớn outlier, phương án đối chiếu và khoảng tin cậy ghép theo seed. Cột winner là kết luận chỉ khi khoảng chênh MSE nằm hẳn về một phía. Ví dụ ở INT4 với ACIQ trừ MinMax:

| Tỷ lệ outlier đặt trước | Biên độ theo độ lệch chuẩn mẫu gốc | Chênh MSE trung bình | Phương án thắng |
|---:|---:|---:|---|
| 0,1% | 16 | −0,29759 | ACIQ |
| 0,1% | 32 | +0,15750 | MinMax |
| 1% | 8 | +0,22013 | MinMax |

Với tỷ lệ đặt trước 0,1%, điểm đổi hạng quan sát được nằm giữa hai biên độ đã thử là 16 và 32. Các con số áp dụng cho dữ liệu tổng hợp có kiểm soát này.  [CSV từng seed](../results/a3/regime_runs.csv) cho phép kiểm tra lại.

[Thí nghiệm nghịch](../results/tv3/reversal.csv) dùng cùng mẫu INT4 và đặt một phiên bản của trọng số đúng lên lưới P100. Histogram thắng trên trọng số gốc. P100 thắng khi trọng số nằm đúng trên lưới vì sai số tái tạo bằng 0. Đây là phép thử cơ chế trên một họ tensor có kiểm soát.

## 7. Định lượng bất định

Cặp Modal đã có dùng bootstrap ghép cặp theo tài liệu. Mỗi lượt lấy lại cùng ID cho hai cấu hình rồi tính lại tổng chênh NLL chia tổng token. [Kết quả CI](../results/tv3/tv3-20261205-231213/full/uncertainty_ci.csv) và [các chỉ số từng cấu hình](../results/tv3/tv3-20261205-231213/full/paired_metrics.csv) được sinh từ snapshot đã kiểm checksum. [Mô phỏng độ bao phủ](../results/tv3/coverage.csv) cho biết độ bao phủ giảm khi ít tài liệu. Kết luận suy rộng cần tài liệu đủ độc lập và đại diện. Resample theo hàng nguồn cho phép đánh giá [độ nhạy của ngưỡng tốt nhất trên lưới cố định](../results/a3/threshold_uncertainty.csv).

## 8. Hạn chế, dự đoán sai và điều sẽ làm khác

Ba dự đoán TV3 đã ghi phù hợp với phép đo đã thực hiện. Trên fixture, tăng λ làm ngưỡng không giảm và clipping không tăng ở lưới đã thử. Ở INT4, λ=5 tăng MSE và giảm clipping so với λ=1, còn bước lượng tử tăng sau khi tăng outlier. Trên WikiText, λ=5 giảm NLL/token trong cặp mới. Đối chiếu từ [dự đoán](du_doan.md), [sweep fixture](../results/tv3/lambda_sweep.csv) và [CI Modal](../results/tv3/tv3-20261205-231213/full/uncertainty_ci.csv). Phép quét fixture chưa đại diện cho mọi lớp. Cực tiểu có thể dịch nếu đổi lưới. Snapshot kỹ thuật cũ và ma trận mới phải được đọc theo định nghĩa riêng của cột thời gian và dung lượng. Kết quả trong cùng ma trận dùng để so sánh thời gian forward. Để đánh giá tăng tốc suy luận INT4/INT8 cần đo với kernel thực thi trực tiếp ở định dạng tương ứng.
