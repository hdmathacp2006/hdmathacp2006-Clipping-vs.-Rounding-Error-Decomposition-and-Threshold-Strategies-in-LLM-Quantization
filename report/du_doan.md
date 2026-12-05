# Dự đoán TV3 cho thí nghiệm lambda

Đính chính mô hình trước lần quét 1.7B. Đã biết kết quả trên fixture cũ, giữ nguyên dự đoán và lưới tham số. Nhóm đã có kiểm thử trên mẫu Laplace và kết quả pipeline cũ. Đây là dự đoán bổ sung cho thí nghiệm mới.

Dùng 8192 trọng số lấy cách đều theo thứ tự flatten từ layer 0 k_proj của Qwen3-1.7B-Base. Trên mẫu gốc và bản sao nhân 10 trị tuyệt đối lớn nhất (giữ dấu, chỉ một phần tử), xét INT4 và INT8, 128 bin, lambda = 0.5, 1, 2, 5, 10. Quét phân vị 90, 95, 97, 99, 99.5, 99.9, 100. Đối chứng bổ sung duyệt toàn bộ cạnh bin trên mẫu gốc và mẫu biến đổi.

1. Trên từng mẫu, tăng lambda giữ nguyên hoặc tăng ngưỡng và giảm hoặc giữ nguyên clipping MSE thực. Rounding thực có thể dao động do lưới thay đổi.
2. Ở INT4, dự đoán lambda 5 hy sinh tổng MSE so với 1 để giảm clipping. Khi một outlier tăng 10 lần, dự đoán bước lượng tử ở lambda 5 tăng.
3. Giả thuyết cấp mô hình cho Qwen3-1.7B-Base INT4 trên WikiText cố định: NLL/token của lambda 5 thấp hơn lambda 1. Hiệu ứng là NLL5 - NLL1. Bootstrap ghép cặp theo tài liệu, 2000 lượt, seed 23, CI percentile 95%. Chỉ diễn giải sau khi có đủ hai cấu hình trên cùng tài liệu và cửa sổ.

# Dự đoán TV4 cho thí nghiệm nhóm G (ghi ngày 06/12/2026, trước khi chạy GPU)

Đã có số liệu Weight-MSE trên CPU (`results/tv4/`). Các dự đoán dưới đây chỉ nói về Perplexity INT4/INT8 của Qwen3-1.7B-Base trên WikiText-2, chưa đo.

1. Theo G (INT4): ΔPPL tăng đơn điệu theo G, tức G=32 < G=64 < G=128 < G=256. Khoảng tin cậy 95% của G=32 và G=256 không giao nhau. Phần tăng từ 64 lên 128 nhỏ hơn phần tăng từ 128 lên 256.
2. Cắt biên theo nhóm (`group128_clip`): ở INT4, ΔPPL thấp hơn `group128_quant`, nhưng mức giảm tương đối nhỏ hơn mức giảm Weight-MSE vì Weight-MSE không quyết định hết PPL. Ở INT8, hai biến thể trùng nhau trong khoảng tin cậy.
3. Scale FP16: phụ phí scale giảm từ 32/128 xuống 16/128 bit mỗi trọng số so với snapshot cũ lưu FP32, còn ΔPPL đổi ít hơn bề rộng khoảng tin cậy.

