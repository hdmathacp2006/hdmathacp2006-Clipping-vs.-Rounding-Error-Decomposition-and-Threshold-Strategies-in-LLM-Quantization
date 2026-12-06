# Thí nghiệm phụ · Histogram có trọng số clipping

Histogram là phương án đã dùng trước khi TV3 chuyển sang Group128Asym. Selector cố định số bin, dùng moment tích lũy phần đuôi để xấp xỉ MSE clipping và dùng bước lượng tử để xấp xỉ MSE rounding. Trọng số λ thay đổi đánh đổi giữa hai nguồn. [Mã selector và thí nghiệm](../src/experiments.py)

Snapshot cặp full chứa λ=1 và 5, cùng 62 tài liệu và 298.876 token. λ=5 giảm NLL/token khoảng 1,1577, với CI percentile ghép cặp 95% [−1,1906; −1,1274]. MSE trọng số tổng tăng, vì clipping giảm và rounding tăng. [Chỉ số từng cấu hình](../results/tv3/tv3-20261206-160353/full/paired_metrics.csv) · [CI](../results/tv3/tv3-20261206-160353/full/uncertainty_ci.csv) · [Thời gian GPU đo được](../results/tv3/tv3-20261206-160353/full/sensitivity_and_budget.csv)

```powershell
& '.\.venv\Scripts\python.exe' scripts/run_all.py --config config.yaml
```

Lệnh này tái tạo các bảng cặp λ từ snapshot đã kiểm checksum. [Đường cong phụ](../results/tv3/threshold_curve.png) · [Thí nghiệm lưới chính xác](../results/tv3/reversal.csv)
