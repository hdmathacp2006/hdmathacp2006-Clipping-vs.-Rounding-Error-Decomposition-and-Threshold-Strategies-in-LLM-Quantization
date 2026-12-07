# Giao thức GPU bổ sung · A3 · 07/12/2026

Giao thức này ghi trước các lượt ablation và benchmark native. Ma trận Modal trước đó đã được xem. P99 cho Group128 đối xứng INT4 được chọn từ sáu lớp calibration của checkpoint. PPL WikiText-2 được đo sau khi chốt ngưỡng. Hai nhánh Group128 giữ cùng G=128, số bit, tensor và evaluator.

## Giả thuyết và cổng đo

1. Trên lưới ACIQ INT8, hiệu NLL/token trên mỗi đơn vị MSE của nhánh chỉ cắt dự kiến lớn hơn nhánh chỉ làm tròn. Báo hiệu có dấu, mẫu số MSE riêng, CI theo cặp tài liệu và hạng tương tác. Nhánh làm tròn không chặn mã ở ±Q là đối chứng toán học, không dùng để so byte lưu trữ.
2. Group128 INT4 tại phân vị đã chọn trên CPU dự kiến giảm MSE trọng số so với P100. Hiệu NLL/token sẽ được đo và báo kể cả khi hướng hiệu trái với MSE. Hai trường hợp có cùng cách nhóm, cách làm tròn và evaluator.
3. Benchmark native giữ đúng mã, scale và zero-point đến phép nhân. Trước khi ghi timing, phải đạt dung sai RMS tương đối với dense control cùng dtype activation. Ghi rõ packed INT4/INT8 được giải mã trong tile rồi nhân bằng FP16/BF16 với tích lũy FP32. Không giả định trước native nhanh hơn.

## Điều kiện chung

Dùng model/dataset ghim trong config.yaml, cùng GPU cho các nhánh trong mỗi lượt, cùng danh sách cửa sổ và bộ chấm. Ghi SHA giao thức, SHA mã, phiên bản gói, tham số và GPU. Pilot kiểm đủ nhánh, số token, khôi phục FP32 và sai số kernel. Lượt full lưu file độc lập với pilot. Giao thức này không chỉnh sửa tệp dự đoán đã nộp.
