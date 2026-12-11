# A3 · Cắt biên hay làm tròn: nguồn sai số nào lớn hơn

**Mã đề tài:** A3 (⋆⋆⋆) · **Nhóm:** 01 · Phương pháp số cho Khoa học Dữ liệu

Đồ án tách sai số cắt biên và sai số làm tròn khi lượng tử trọng số Qwen3-1.7B-Base, quét ngưỡng cắt để tìm cực tiểu, rồi đo hậu quả trên perplexity WikiText-2. Mô hình và dữ liệu cố định; biến độc lập là lưới lượng tử và luật chọn ngưỡng.

## 1. Thành viên và phương án phụ trách

| Khóa trong `config.yaml` | Thành viên | Phương án | Mã |
| --- | --- | --- | --- |
| `ThanhVien1` | Phi Hùng | MinMax toàn tensor; lưu trữ FP16/BF16 | [src/tv1_minmax.py](src/tv1_minmax.py) |
| `ThanhVien2` | Quang Nhật | ACIQ-Laplace | [src/tv2_aciq.py](src/tv2_aciq.py) |
| `ThanhVien3` | Phước Hùng | Group128Asym (zero-point nguyên) | [src/tv3_group128_asym.py](src/tv3_group128_asym.py) |
| `ThanhVien4` | Phúc Tài | Group128 đối xứng; codec INT4/INT8 | [src/tv4_group128.py](src/tv4_group128.py) |

Chi tiết phân công và mục báo cáo: [report/phan_cong.md](report/phan_cong.md).

## 2. Cách cài

Chỉ cần Python 3.12 hoặc 3.13 và các gói trong `requirements.txt`. Từ thư mục gốc:

```
pip install -r requirements.txt
```

Trên Windows, nên dùng môi trường ảo:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 3. Cách chạy

```
python scripts/run_all.py --config config.yaml
pytest -q
```

Lệnh thứ nhất sinh lại toàn bộ `results/` từ đầu: quét ngưỡng trên fixture, thí nghiệm nghịch, benchmark độ phức tạp và giải lượng tử, phát lại các snapshot GPU đã kiểm SHA-256, [bảng bảy cột](results/ket_qua.csv) và [bảng số cho báo cáo](results/bang_bao_cao.md). Không truy cập mạng; mọi đường dẫn tính từ thư mục gốc. Mọi tham số và hạt giống nằm trong [config.yaml](config.yaml).

## 4. Thời gian chạy đã đo

| Lệnh | Thời gian | Máy |
| --- | --- | --- |
| `run_all.py` | khoảng 3 phút (182 s) | Windows 11, Intel Core Ultra 5 125H, 16 GB, còn ≥ 3 GB RAM trống, Python 3.12.10 |
| `run_all.py` | 491 s (khoảng 8 phút), benchmark độ phức tạp 367 s | cùng máy, còn 2,5 GB RAM trống |
| `run_all.py` | 1.284 s (khoảng 21 phút) | cùng máy khi chỉ còn khoảng 0,7 GB RAM trống (bị swap) |
| `run_all.py` | khoảng 70 s | Linux, Python 3.13, máy rảnh (lượt chấm thử trước khi sửa) |
| `pytest -q` | khoảng 1 phút | cùng máy |

`run_all.py` in thời gian tích lũy sau mỗi pha. Trần 15 phút chỉ giữ được khi máy còn RAM trống: đóng ứng dụng khác trước khi chạy. Benchmark chiếm phần lớn thời gian: mỗi cỡ chạy trong một tiến trình riêng, cỡ lớn nhất dùng khoảng 1 GiB RAM. Nếu cần rút ngắn, giảm `analysis.complexity_repeats` hoặc bỏ cỡ lớn trong `analysis.complexity_sizes`, và ghi lại thay đổi khi so sánh kết quả.

Khi so hai lần chạy, bỏ qua cột `thoi_gian_s` và `bo_nho_byte` của `ket_qua.csv`. Các tệp benchmark (`results/tv3/complexity_*.csv`, `dequant_*.csv`) và các hình vẽ từ chúng đo thời gian/bộ nhớ nên thay đổi giữa các lần chạy; mọi tệp còn lại là tất định.

## 5. Thư viện và phiên bản cho phần thuật toán

| Phần | Thư viện |
| --- | --- |
| Làm tròn half-even, cắt, phân vị, tổng float64 trên CPU | NumPy 2.5.4 (`rint`, `clip`, `quantile`) |
| Cùng các phép trên GPU | PyTorch 2.15.0 (`round`, `clamp`, `quantile`), CUDA 13.2 |
| Mô hình, tokenizer | transformers 4.57.6 |
| Đọc/ghi checkpoint lượng tử | safetensors 0.8.0 |
| Hình | matplotlib 3.9.2 |

Phiên bản GPU được ghi trong snapshot và ghim trong [requirements-gpu.txt](requirements-gpu.txt). Phần nhóm tự viết: phân rã sai số, chia đôi ACIQ, codec INT4, bootstrap ghép cặp, benchmark và hồi quy log–log.

## 6. Kết quả chính

[results/a3/blocks_threshold_curves.png](results/a3/blocks_threshold_curves.png): trung vị và dải P10–P90 của MSE cắt, MSE tròn và MSE tổng theo ngưỡng trên 21 khối liền kề lấy từ checkpoint, cho ba lưới ở INT4 và INT8.
- **Ngưỡng tối ưu:** trung vị INT4 là P99,25 (per-tensor) và P99,5 (theo nhóm); tại đó làm tròn chiếm 89% MSE theo nhóm. Ở INT8 trung vị là P99,999.
- **Cắt hại hơn làm tròn:** mỗi đơn vị MSE cắt làm tăng NLL/token gấp 5,1 lần (Group128 INT4) đến 16,9 lần (ACIQ INT4) một đơn vị MSE tròn. Cơ chế: sai số cắt tương quan +0,22 với đầu ra của lớp, sai số tròn ≈ 0.
- **Quy tắc k bị bác bỏ trên mô hình:** dùng k đo được để chọn ngưỡng thì Group128 INT4 dời từ P99,5 lên P99,9. Lượt GPU `krule-20261208` cho P99,9 tệ hơn P100: ΔNLL +0,0554 [0,0506; 0,0599], PPL 15,32 so với 14,50. k ngầm định ở P99,9 khoảng 81 so với 5,1 đo tại P99,75, tức tác hại mỗi đơn vị MSE cắt không cố định.
- **Bảng quyết định trên khối thật:** chọn đúng phương án có MSE thấp nhất ở 18/21 khối.
- **Cấp mô hình:** Group128Asym cho PPL thấp nhất (14,15 ở INT4, 11,59 ở INT8).

Chi tiết trong [báo cáo](report/bao_cao.md).

## 7. Hạn chế đã biết

- k_cắt/k_tròn mới đo ở một ngưỡng (P99,75); KL và L2 tương đối trên 8 vị trí logit mỗi cửa sổ mới có cho Group128 INT4.
- Mỗi khối giữ hàng chứa max của tensor nên hơi thiên về đuôi.
- Forward chạy FP32 sau khi khôi phục nên không đo tốc độ kernel INT4; chi phí suy luận theo định dạng đo bằng phép nhân ma trận trên CPU.
- Lượt λ cũ trên GPU (`scripts/run_modal.py::lambda_pair`) không còn chạy lại được vì selector λ không thuộc danh sách chiến lược; snapshot của nó vẫn được kiểm và phát lại.

## 8. Báo cáo, dữ liệu và nộp bài

- [Báo cáo PDF](report/bao_cao.pdf), [bản nguồn](report/bao_cao.md), [bản đã điền bảng](report/bao_cao_full.md), [dự đoán](report/du_doan.md), [phân công](report/phan_cong.md), [bàn giao kỹ thuật](PROJECT_HANDOFF.md).
- Tệp trong `data/saved_runs/` giữ nguyên byte để kiểm SHA-256 (`.gitattributes` tắt chuyển dòng). [Nguồn và giấy phép dữ liệu](data/SOURCE_AND_LICENSE.md).
- Đóng gói: `python scripts/package_submission.py` kiểm lại mọi manifest SHA-256, chạy `pytest -q`, rồi tạo `01_A3.zip` cạnh thư mục repo với gốc `doan-A3-01/`.
- Render lại báo cáo (tách khỏi phần tái lập CPU): `pip install Markdown`, rồi `python scripts/render_report.py` ghi `report/bao_cao_full.md`; thêm `--browser <đường dẫn Chrome>` để in PDF.

### Chạy lại ma trận GPU trên Modal

```powershell
.\.venv\Scripts\python.exe -m pip install modal
.\.venv\Scripts\python.exe -m modal setup
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::main' --run-id a3-assets --stage prepare
$RunId = 'a3-final-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::matrix' --run-id $RunId --stage pilot
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::matrix' --run-id $RunId --stage full
# Biến thể chỉ cắt / chỉ làm tròn (lượt E2 đã lưu dùng SPECS mặc định, tức khi bỏ mục decompose_run); thêm --fetch để chỉ tải lại lượt đã xong
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::decompose' --run-id e2-20261207 --stage full
# Lượt kiểm quy tắc k (mục decompose_run của config.yaml): Group128 INT4 tại P100 và P99,9, 8 vị trí logit mỗi cửa sổ; đã lưu: krule-20261208
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::decompose' --run-id krule-20261208 --stage full
.\.venv\Scripts\python.exe scripts/run_all.py --config config.yaml
```

Các khối liền kề trong `data/blocks/` được trích một lần từ checkpoint đã ghim ([nguồn và cách trích](data/blocks/README.md)). Tải và kiểm SHA-256 tài sản (khoảng 3,4 GB): `python scripts/download_assets.py`; chỉ kiểm tệp đã có: `python scripts/download_assets.py --verify-only`. Trích lại: `python scripts/extract_blocks.py --checkpoint data/assets/model/model.safetensors`.

Ma trận dùng cùng checkpoint, tài liệu và cửa sổ cho FP32, FP16, BF16 và bốn phương án ở INT4/INT8; mỗi lượt ghi GPU, phiên bản gói, kích thước tệp và thời gian khôi phục.
