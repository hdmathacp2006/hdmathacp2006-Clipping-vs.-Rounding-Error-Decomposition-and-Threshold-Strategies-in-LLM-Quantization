# Phụ lục · Histogram có trọng số cắt (λ)

Phương án này là thử nghiệm trước khi TV3 chuyển sang Group128Asym; nó không thuộc bốn phương án được so sánh trong báo cáo. Selector cố định số bin, dùng moment tích lũy phần đuôi để xấp xỉ MSE cắt và bước lượng tử để xấp xỉ MSE tròn; trọng số λ thay đổi đánh đổi giữa hai nguồn. Mã được giữ trong [src/legacy/](../src/legacy/histogram.py) chỉ để phát lại snapshot đã lưu. Mọi kết quả nằm trong `results/legacy/`.

Snapshot cặp full chứa λ = 1 và λ = 5, cùng 62 tài liệu và 298.876 token. λ = 5 giảm NLL/token khoảng 1,1577, CI percentile ghép cặp 95% [−1,1906; −1,1274]. MSE trọng số tổng tăng vì cắt giảm và làm tròn tăng; đây là bằng chứng sớm rằng giảm MSE cắt có lợi cho mô hình hơn giảm MSE tổng. [Chỉ số từng cấu hình](../results/legacy/tv3-20261206-160353/full/paired_metrics.csv) · [CI](../results/legacy/tv3-20261206-160353/full/uncertainty_ci.csv) · [Thời gian GPU](../results/legacy/tv3-20261206-160353/full/sensitivity_and_budget.csv)

`python scripts/run_all.py --config config.yaml` tái tạo các bảng cặp λ từ snapshot đã kiểm checksum. [Quét λ trên fixture](../results/legacy/lambda_sweep.csv) · [Đường cong phụ](../results/legacy/threshold_curve.png) · [Thí nghiệm lưới chính xác](../results/legacy/reversal.csv)
