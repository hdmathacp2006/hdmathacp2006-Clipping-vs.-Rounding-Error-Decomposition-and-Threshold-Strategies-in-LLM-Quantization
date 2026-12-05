# Thực nghiệm TV3

Từ thư mục gốc, cài numpy và chạy `python -m scripts.study_lambda`. Để vẽ lại hình, cài matplotlib rồi chạy `python -m scripts.plot_lambda`. Lưới tham số nằm ở config.yaml (fixture_study). Mỗi hàng trong results/tv3/lambda_sweep.csv là một lần đo trên trọng số gốc hoặc bản sao có một outlier nhân 10.

Trên 8192 trọng số của Qwen3-1.7B-Base, lớp 0 k_proj, INT4 đạt MSE nhỏ nhất trên lưới phân vị tại P99.5 (c = 0.1240234375). Trong 128 cạnh bin, cạnh 53 (c = 0.11807251) có MSE thực thấp nhất và cũng là ngưỡng lambda 1 chọn. Tăng lambda từ 1 lên 5 nâng c lên 0.16485596, giảm clipping MSE 72.2% và tăng tổng MSE 32.1%. Trên mẫu outlier, lambda 5 chọn c = 0.75744629, khiến bước lượng tử tăng 4.59 lần so với mẫu gốc. Các quan sát này phù hợp với dự đoán INT4.

Một mẫu lấy cách đều từ một layer chỉ kiểm tra cơ chế. Phép so sánh ghép cặp cấp mô hình dùng lượt Modal mới bên dưới.

## Kết quả Modal trên toàn tập WikiText-2

Run `tv3-20261205-231213` đánh giá Qwen3-1.7B-Base INT4 với 2.048 bin trên NVIDIA A100-SXM4-80GB. Hai lượt có cùng 62 tài liệu và 298.876 token được chấm. Snapshot vượt qua kiểm tra SHA-256, khóa tài liệu, cửa sổ và đối chứng FP32.

| Chỉ số | λ=1 | λ=5 |
|---|---:|---:|
| Perplexity | 273,38 | 85,90 |
| Logits L2 so với FP32 trên các vị trí được lấy mẫu | 79.359,41 | 70.003,78 |
| Clipping MSE | 7,304 × 10⁻⁶ | 2,452 × 10⁻⁶ |
| Rounding MSE | 1,642 × 10⁻⁵ | 2,668 × 10⁻⁵ |
| Tổng MSE trọng số | 2,372 × 10⁻⁵ | 2,913 × 10⁻⁵ |
| Thời gian forward trung vị theo nhóm cửa sổ đo (s) | 0,50478 | 0,50492 |
| Thời gian trong hàm GPU (s) | 258,52 | 250,99 |

Chênh lệch NLL/token (λ=5 trừ λ=1) là **−1,15767**, CI 95% bootstrap ghép cặp theo tài liệu **từ −1,19063 đến −1,12741**, từ 2.000 lượt lấy mẫu. So với λ=1, λ=5 giảm clipping và cải thiện perplexity trên tập này, đồng thời làm tổng MSE trọng số tăng khoảng 22,8%. Đối chứng FP32 có perplexity 11,58. Mức cải thiện perplexity không xác nhận riêng cơ chế bảo toàn trọng số quan trọng.

Cả cặp đầy đủ dùng 509,51 giây trong hàm GPU. Pilot của cùng run dùng 49,15 giây, khoảng 9,65% mức đầy đủ. Pilot vẫn quét mọi ma trận nhưng chỉ đánh giá vài cửa sổ, nên có thể dùng ở bước kiểm tra kỹ thuật khi ngân sách giảm. Cần số liệu toàn tập cho CI chính. Tỷ lệ trên tính theo thời gian trong hàm GPU, chưa tính thời gian cấp phát container hoặc chi phí hóa đơn.

Nguồn: [manifest và JSON gốc](../data/saved_runs/lambda_pair/tv3-20261205-231213/), [CI](../results/tv3/tv3-20261205-231213/full/uncertainty_ci.csv), [chi phí lượt đầy đủ](../results/tv3/tv3-20261205-231213/full/sensitivity_and_budget.csv) và [chi phí pilot](../results/tv3/tv3-20261205-231213/pilot/sensitivity_and_budget.csv).
