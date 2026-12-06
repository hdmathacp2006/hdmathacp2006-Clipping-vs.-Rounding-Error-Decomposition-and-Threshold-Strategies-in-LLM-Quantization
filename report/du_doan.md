# Dự đoán TV3 cho thí nghiệm lambda

Đính chính mô hình trước lần quét 1.7B. Đã biết kết quả trên fixture cũ, giữ nguyên dự đoán và lưới tham số. Nhóm đã có kiểm thử trên mẫu Laplace và kết quả pipeline cũ. Đây là dự đoán bổ sung cho thí nghiệm mới.

Dùng 8192 trọng số lấy cách đều theo thứ tự flatten từ layer 0 k_proj của Qwen3-1.7B-Base. Trên mẫu gốc và bản sao nhân 10 trị tuyệt đối lớn nhất (giữ dấu, chỉ một phần tử), xét INT4 và INT8, 128 bin, lambda = 0.5, 1, 2, 5, 10. Quét phân vị 90, 95, 97, 99, 99.5, 99.9, 100. Đối chứng bổ sung duyệt toàn bộ cạnh bin trên mẫu gốc và mẫu biến đổi.

1. Trên từng mẫu, tăng lambda giữ nguyên hoặc tăng ngưỡng và giảm hoặc giữ nguyên clipping MSE thực. Rounding thực có thể dao động do lưới thay đổi.
2. Ở INT4, dự đoán lambda 5 hy sinh tổng MSE so với 1 để giảm clipping. Khi một outlier tăng 10 lần, dự đoán bước lượng tử ở lambda 5 tăng.
3. Giả thuyết cấp mô hình cho Qwen3-1.7B-Base INT4 trên WikiText cố định: NLL/token của lambda 5 thấp hơn lambda 1. Hiệu ứng là NLL5 - NLL1. Bootstrap ghép cặp theo tài liệu, 2000 lượt, seed 23, CI percentile 95%. Chỉ diễn giải sau khi có đủ hai cấu hình trên cùng tài liệu và cửa sổ.


## Giao thức bổ sung · 06/12/2026

Ghi trước khi chạy các phép đo mới, trên mã gốc d1b6926. Các giả thuyết dưới đây do người tích hợp đề xuất cho bốn phương án. Dữ liệu fixture và ma trận Modal cũ đã được xem trước khi thiết kế giao thức này.

| Phương án | Dự đoán có thể bác bỏ |
| --- | --- |
| TV1 MinMax | Với mẫu Laplace sạch, tại INT4, Group128 giảm MSE ít nhất 50% so với MinMax trên trung bình 30 seed. Giá trị cực đại toàn tensor làm bước lượng tử lớn hơn. |
| TV2 ACIQ | Với ngoại lai 8σ, tại G=128, ACIQ vượt Group128 ở điểm đầu tiên có pG ≥ 1. Bước của Group128 đã tăng trong nhiều nhóm. |
| TV3 Group128Asym | Trên lưới đối xứng INT4 dịch tâm từ 0 đến 1, mọi điểm có độ lệch tâm dương đều ưu tiên Asym. Việc dịch tâm làm lưới đối xứng tốn mã ở phía có ít dữ liệu. |
| TV4 Group128 | Khi p=1/32 và ngoại lai có cùng biên độ 8σ, trên 95% nhóm G=128 chứa ngoại lai và Group128 có MSE trong vòng 5% của MinMax. |

Dữ liệu mật độ gồm 8192 phần tử Laplace, đúng số phần tử ngoại lai theo p, vị trí từ hoán vị chung cho mọi phương án, dấu ngẫu nhiên, biên độ 4σ hoặc 8σ. Dùng seed 23 đến 52, p từ 0 đến 1/32 và G bằng 32, 64, 128. Với lưới dịch tâm, tạo 128 phần tử trên các mức k/7, k từ −7 đến 7, dịch từ 0 đến 1. Các cặp cùng seed được so bằng chênh MSE trung bình và bootstrap percentile ghép cặp, 2000 mẫu. Hai nguồn sai số được tính trực tiếp trên trọng số trước và sau khi cắt. Mức chuyển chỉ được phát biểu ở các điểm đã đo.
