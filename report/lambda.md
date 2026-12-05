# Thực nghiệm TV3

Từ thư mục gốc, cài numpy và chạy `python -m scripts.study_lambda`. Để vẽ lại hình, cài matplotlib rồi chạy `python -m scripts.plot_lambda`. Lưới tham số nằm ở config.yaml (fixture_study). Mỗi hàng trong results/tv3/lambda_sweep.csv là một lần đo trên trọng số gốc hoặc bản sao có một outlier nhân 10.

Trên 8192 trọng số của Qwen3-1.7B-Base, lớp 0 k_proj, INT4 đạt MSE nhỏ nhất trên lưới phân vị tại P99.5 (c = 0.1240234375). Trong 128 cạnh bin, cạnh 53 (c = 0.11807251) có MSE thực thấp nhất và cũng là ngưỡng lambda 1 chọn. Tăng lambda từ 1 lên 5 nâng c lên 0.16485596, giảm clipping MSE 72.2% và tăng tổng MSE 32.1%. Trên mẫu outlier, lambda 5 chọn c = 0.75744629, khiến bước lượng tử tăng 4.59 lần so với mẫu gốc. Các quan sát này phù hợp với dự đoán INT4.

Một mẫu lấy cách đều từ một layer chỉ kiểm tra cơ chế. NLL cấp mô hình cần hai lần đánh giá ghép cặp riêng trên WikiText. Snapshot cũ chỉ có một cấu hình clip_weighted_hist_int4.
