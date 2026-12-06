# Chọn ngưỡng cắt bằng SSE đầu ra lớp

Run `output-clip-20261206-094555` dùng Qwen3-1.7B-Base, lượng tử INT4 đối xứng theo tensor và cùng 196 ma trận cho ba quy tắc. Hiệu chuẩn dùng WikiText-2 train, lấy 16 vị trí từ mỗi cửa sổ trong 8 cửa sổ. Test dùng WikiText-2 test gồm 62 tài liệu và 298.876 token. Pilot và full khóa cùng mã nguồn, cấu hình, cửa sổ hiệu chuẩn và ngưỡng cho từng ma trận. [Thông tin hiệu chuẩn](../results/output_clip/output-clip-20261206-094555/full/calibration.csv) · [Snapshot gốc](../data/saved_runs/output_clip/output-clip-20261206-094555/full/output_clip.json)

## Cách chọn ngưỡng

Thu đầu vào X của từng lớp tuyến tính từ mô hình FP32. Quét phân vị trị tuyệt đối của trọng số từ 90 đến 100 và đánh giá thêm cạnh Histogram λ=5 đã chọn. Với mỗi c, đo riêng SSE clipping và rounding của trọng số, cùng SSE đầu ra của lớp. Hai đối chứng chọn ngưỡng tối thiểu SSE trọng số và ngưỡng Histogram. Phương án mới chọn ngưỡng tối thiểu SSE đầu ra hiệu chuẩn. Cả ba dùng cùng lượng tử, codec và test. [Code](../src/output_clip.py) · [Ngưỡng theo ma trận](../results/output_clip/output-clip-20261206-094555/full/selected_thresholds.csv)

## Kết quả full

SSE trọng số cộng trên cùng 1.409.286.144 trọng số. SSE đầu ra hiệu chuẩn là tổng phép đo riêng từng lớp, với đầu vào FP32. PPL được đo sau khi lắp toàn bộ ma trận lượng tử hóa và giải lượng tử khi forward.

| Cấu hình | SSE clipping | SSE rounding | SSE tổng trọng số | SSE tổng đầu ra hiệu chuẩn | PPL test |
|---|---:|---:|---:|---:|---:|
| FP32 | – | – | – | – | 11,58 |
| Histogram λ=5 | 3.455,42 | 37.595,21 | 41.050,63 | 2.331.584.899,44 | 85,90 |
| Tối thiểu SSE trọng số | 9.979,05 | 23.509,47 | 33.488,52 | 2.530.636.513,77 | 248,75 |
| Tối thiểu SSE đầu ra | 7.630,44 | 53.452,19 | 61.082,63 | 612.673.867,65 | 201,95 |

Chọn theo SSE đầu ra giảm tổng SSE đầu ra hiệu chuẩn 73,72% so với Histogram. Rounding vẫn chiếm 87,51% tổng SSE trọng số của phương án này. Trên test, PPL của phương án mới thấp hơn cách chọn theo SSE trọng số và cao hơn Histogram. [Bảng đủ chữ số](../results/output_clip/output-clip-20261206-094555/full/comparison.csv)

## NLL và bất định

CI 95% dùng bootstrap ghép cặp 2.000 lượt theo tài liệu. Mỗi lượt tính tổng chênh NLL chia tổng token của các tài liệu được lấy mẫu lại.

| So sánh | Chênh NLL/token | CI 95% |
|---|---:|---|
| SSE đầu ra trừ Histogram | 0,8548 | 0,8076 đến 0,8987 |
| SSE đầu ra trừ SSE trọng số | -0,2084 | -0,2741 đến -0,1488 |

Kết quả này cho thấy cải thiện tái tạo lớp trên tập hiệu chuẩn có thể đi cùng PPL toàn mô hình cao hơn. Tiêu chí chọn chỉ đo từng lớp nhận activation FP32, trong khi test thay đồng thời nhiều ma trận. Số liệu hiện tại chưa tách được mức đóng góp của sai lệch phân phối hiệu chuẩn hay tích lũy sai số giữa các lớp. [CI ghép cặp](../results/output_clip/output-clip-20261206-094555/full/paired_ci.csv)

## Phân rã theo ngưỡng

Hình k_proj lớp 0 vẽ SSE clipping, rounding và tổng trên trọng số. Phần đầu ra lớp có thêm hạng tương tác, vì phép nhân với activation có thể làm hai phần lỗi triệt tiêu hoặc cộng dồn. [Hình đường cong](../results/output_clip/output-clip-20261206-094555/full/k_proj_threshold_curve.png) · [Số liệu từng ngưỡng](../results/output_clip/output-clip-20261206-094555/full/threshold_sweep.csv)
