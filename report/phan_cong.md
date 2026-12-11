# Phân công nhóm 01 · A3

| Khóa trong `config.yaml` / `ket_qua.csv` | Thành viên | Phương án số học, phần phụ trách | Mục báo cáo | Duyệt |
|---|---|---|---|---|
| `ThanhVien1` | Phi Hùng (TV1) | MinMax; lưu trữ FP16/BF16; đối chứng MSE và bảng chính; cận γ của phân rã và cận khôi phục FP32; hình chính 21 khối | §1, §2.1, §3.1–3.2 | TV3 |
| `ThanhVien2` | Quang Nhật (TV2) | ACIQ-Laplace; kiểm proxy; thí nghiệm theo ngoại lai; điều phối Modal; tương quan sai số với tín hiệu (siêu cộng tính) | §2.2, §3.3, §5.1–5.2 | TV4 |
| `ThanhVien3` | Phước Hùng (TV3) | Group128Asym; dịch tâm; CI cấp mô hình; evaluator (KL, L2 tương đối); benchmark, hằng số bộ nhớ, bộ đệm, nhân ma trận; độ phủ plasmode | §3.4, §4.1–4.2, §7 | TV1 |
| `ThanhVien4` | Phúc Tài (TV4) | Group128; thí nghiệm mật độ; codec INT4/INT8 và benchmark giải lượng tử; parity NumPy–PyTorch; quy tắc k và bảng quyết định trên khối thật; quét G trên khối; đóng gói | §4.3, §6.1–6.2, §8 | TV2 |

Mỗi chủ phương án chạy, đo và đối chiếu kết quả của mình; cột `ghi_chu` của [ket_qua.csv](../results/ket_qua.csv) ghi khóa người phụ trách cho từng dòng. TV1 tích hợp kết quả chung, TV2 biên dịch báo cáo, TV3 kiểm chạy sạch.

Mã từng phương án: [TV1](../src/tv1_minmax.py) · [TV2](../src/tv2_aciq.py) · [TV3](../src/tv3_group128_asym.py) · [TV4](../src/tv4_group128.py).

Selector histogram có trọng số λ là phương án thử ở phiên bản trước của TV3, không thuộc bốn phương án được so sánh. Mã nằm ở [src/legacy/](../src/legacy/histogram.py), kết quả ở `results/legacy/`, mô tả ở [phụ lục λ](lambda.md). Dự đoán bổ sung do người tích hợp đề xuất; mỗi thành viên duyệt kết luận cho phương án của mình.
