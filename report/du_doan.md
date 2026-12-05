# Dự đoán TV3 cho thí nghiệm lambda

Đính chính mô hình trước lần quét 1.7B. Đã biết kết quả trên fixture cũ, giữ nguyên dự đoán và lưới tham số. Nhóm đã có kiểm thử trên mẫu Laplace và kết quả pipeline cũ. Đây là dự đoán bổ sung cho thí nghiệm mới.

Dùng 8192 trọng số lấy cách đều theo thứ tự flatten từ layer 0 k_proj của Qwen3-1.7B-Base. Trên mẫu gốc và bản sao nhân 10 trị tuyệt đối lớn nhất (giữ dấu, chỉ một phần tử), xét INT4 và INT8, 128 bin, lambda = 0.5, 1, 2, 5, 10. Quét phân vị 90, 95, 97, 99, 99.5, 99.9, 100. Đối chứng bổ sung duyệt toàn bộ cạnh bin trên mẫu gốc và mẫu biến đổi.

1. Trên từng mẫu, tăng lambda giữ nguyên hoặc tăng ngưỡng và giảm hoặc giữ nguyên clipping MSE thực. Rounding thực có thể dao động do lưới thay đổi.
2. Ở INT4, dự đoán lambda 5 hy sinh tổng MSE so với 1 để giảm clipping. Khi một outlier tăng 10 lần, dự đoán bước lượng tử ở lambda 5 tăng.
3. Giả thuyết cấp mô hình cho Qwen3-1.7B-Base INT4 trên WikiText cố định: NLL/token của lambda 5 thấp hơn lambda 1. Hiệu ứng là NLL5 - NLL1. Bootstrap ghép cặp theo tài liệu, 2000 lượt, seed 23, CI percentile 95%. Chỉ diễn giải sau khi có đủ hai cấu hình trên cùng tài liệu và cửa sổ.

