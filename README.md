# A3 · Cắt biên hay làm tròn?

Nhóm 01 đo sai số lượng tử hóa trọng số của [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1). Hình chính của thí nghiệm TV3 là [đường cong MSE theo ngưỡng INT4](results/tv3/threshold_curve.png). Cực tiểu trên lưới phân vị nằm tại P99,5 của 8.192 trọng số lấy từ lớp 0, k_proj.

## Chạy trên CPU

Chạy ở thư mục gốc bằng Python 3.12. Bước cài gói cần mạng hoặc cache. Sau đó pipeline dùng dữ liệu có sẵn.

```powershell
python -m pip install -r requirements.txt
python scripts/run_all.py --config config.yaml
python -m pytest -q
```

Pipeline sinh [bảng chính](results/ket_qua.csv) có các dòng MinMax của TV1 cùng kết quả TV3 và snapshot đã lưu. Đường cong MSE, thí nghiệm nghịch, chi phí và độ bao phủ của TV3 nằm trong [results/tv3](results/tv3). Thời gian tham khảo trên máy phát triển Windows khoảng 36 giây. NumPy, Matplotlib, PyYAML và pytest được ghim phiên bản trong [requirements.txt](requirements.txt). Cấu hình và seed ở [config.yaml](config.yaml). Xem [lệnh chạy riêng MinMax và quét phân vị](EXPERIMENTS.md).

## Chạy trên Modal

Dùng PowerShell tại thư mục gốc. Cài thêm Modal trên máy điều khiển, đăng nhập một lần nếu cần. Lệnh prepare tải trọng số và WikiText vào volume. Lệnh pilot dùng cả 196 ma trận nhưng giới hạn văn bản và cửa sổ đánh giá. Mỗi cặp tự chạy lần lượt λ=1 rồi λ=5 trên A100-80GB.

```powershell
python -m pip install modal==1.5.3
python -m modal setup
python -m modal run scripts/run_modal.py::main --run-id tv3-v1 --stage prepare
python -m modal run scripts/run_modal.py::lambda_pair --run-id tv3-v1 --stage pilot
python -m scripts.analyze_pair data/saved_runs/lambda_pair/tv3-v1 --stage pilot
```

Kiểm tra số tài liệu, số token và reference FP32 của pilot; sau khi pilot đạt, chạy cùng checkout và cấu hình:

```powershell
python -m modal run scripts/run_modal.py::lambda_pair --run-id tv3-v1 --stage full
python -m scripts.analyze_pair data/saved_runs/lambda_pair/tv3-v1 --stage full
python scripts/run_all.py --config config.yaml
```

Nếu λ=1 đã lưu thành công nhưng λ=5 gián đoạn, chạy lại cấu hình thiếu bằng `python -m modal run scripts/run_modal.py::lambda_pair --run-id tv3-v1 --stage full --weight 5`. Đổi run ID khi chạy một thí nghiệm mới. Kết quả từng lượt được tải về máy sau khi hàm GPU trả về. Mỗi snapshot ghi SHA-256, revision, số bin, package, loại GPU, CUDA, tổng NLL và số token từng tài liệu. GPU-function hours tính từ thời gian trong hàm GPU, số tiền trên hóa đơn cần lấy từ Modal. Thời gian forward đo riêng với warmup và đồng bộ GPU. Chi phí pilot cần đo trước khi ước lượng lượt đầy đủ.

## Đọc kết quả đúng phạm vi

* Dòng fixture của TV3 đo **MSE trên trọng số**. Dòng WikiText có chữ archived tổng hợp 11 cấu hình đã lưu và đã kiểm SHA-256. Với dữ liệu cũ, elapsed time gồm cả công việc của evaluator; variant_bytes chỉ phản ánh tệp biến thể đã ghi. Baseline FP32 thiếu số byte trong snapshot cũ. Các cột trống biểu thị chưa có phép đo tương ứng.
* Lượt Modal mới ghi thời gian forward riêng và dung lượng toàn bộ trọng số bằng byte của tệp thực. INT4 gồm tệp biến thể và phần trọng số chưa lượng tử hóa. Suy luận dùng trọng số đã giải lượng tử sang FP32. Các file trọng số tạm nằm trong worker; JSON chứa kích thước đã đo.
* [Phân công](report/phan_cong.md) ghi các phần đang chờ người phụ trách. CPU mặc định chạy MinMax, tái lập TV3 và đọc snapshot đã lưu. Việc chạy mới toàn bộ bốn chiến lược còn phụ thuộc phần triển khai ACIQ và Group128.
* [Chuẩn bị bảo vệ TV3](report/bao_ve_tv3.md) và [nguồn dữ liệu](data/SOURCE_AND_LICENSE.md).
