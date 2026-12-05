# Chạy thí nghiệm TV1 trên Windows

Chạy các lệnh ở thư mục gốc sau khi cài gói từ `requirements.txt`. Hai thí nghiệm
CPU dùng mẫu đã ghim của lớp đầu tiên `k_proj` từ Qwen3-1.7B-Base.
Repo lưu nguồn và checksum của mẫu trong [data/tv3](data/tv3/README.md).

## MinMax INT4 và INT8

```powershell
python scripts/run_all.py --config config.yaml --strategy minmax
```

Mở `results/experiments/minmax.csv` để đối chiếu ba phân phối tổng hợp và mẫu
Qwen3. MinMax đặt `c = max(abs(w))`, nên `mse_clip` bằng 0 và sai số đến từ làm tròn.

## Quét phân vị của mẫu Qwen3

```powershell
python scripts/run_all.py --config config.yaml --experiment percentile-sweep
Import-Csv results/experiments/percentile_sweep.csv |
    Where-Object { $_.is_minimum -eq 'true' } |
    Format-Table bits, percentile, threshold, mse_clip, mse_round, mse_total
```

Mỗi dòng được đánh dấu là cực tiểu ứng với giá trị MSE thấp nhất trong lưới phân
vị cấu hình cho số bit đó. Lệnh CPU mặc định cũng đưa các dòng MinMax vào
`results/ket_qua.csv` với `owner=ThanhVien1`.
