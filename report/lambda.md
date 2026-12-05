# Thực nghiệm TV3

Từ thư mục gốc, cài numpy và chạy `python -m scripts.study_lambda`. Để vẽ lại hình, cài matplotlib rồi chạy `python -m scripts.plot_lambda`. Lưới tham số nằm ở data/tv3/design.json. Mỗi hàng trong results/tv3/lambda_sweep.csv là một lần đo trên trọng số gốc hoặc bản sao có một outlier nhân 10.

Trên mẫu gốc INT4, cực tiểu trong lưới phân vị ở P99 (c = 0.068359375); trong 128 cạnh bin ở c = 0.06679535. Selector lambda 1 chọn c = 0.06600952. Khi tăng lambda lên 5, clipping MSE giảm khoảng 82% nhưng tổng MSE tăng khoảng 20%. Trên mẫu outlier, lambda 5 chọn c = 0.26718 so với 0.07937 trên mẫu gốc: bước lượng tử lớn hơn 3.37 lần. Cả hai quan sát phù hợp dự đoán trên mẫu INT4 này.

Một mẫu lấy cách đều từ một layer chỉ kiểm tra cơ chế. NLL cấp mô hình cần hai lần đánh giá ghép cặp riêng trên WikiText. Snapshot cũ chỉ có một cấu hình clip_weighted_hist_int4.
