# Phân công nhóm 01

| Mã | Thành viên | Phương án và phần phụ trách | Báo cáo | Duyệt |
| --- | --- | --- | --- | --- |
| ThanhVien1 (TV1) | Phi Hùng | MinMax, FP32/FP16/BF16, kiểm chuẩn MSE và bảng chính | §1, §2, §3.2 | TV3 |
| ThanhVien2 (TV2) | Quang Nhật | ACIQ-Laplace, ablation clipping, điều phối Modal | §2, §3.3, §6 | TV4 |
| ThanhVien3 (TV3) | Phước Hùng | Group128Asym, CI, evaluator và đo chi phí | §2, §4, §7 | TV1 |
| ThanhVien4 (TV4) | Phúc Tài | Group128, fixture liền kề, codec, parity và ZIP | §2, §3.1, §6, §8 | TV2 |

[TV1](../src/tv1_minmax.py) · [TV2](../src/tv2_aciq.py) · [TV3](../src/tv3_group128_asym.py) · [TV4](../src/tv4_group128.py). TV1 tích hợp bảng, TV2 xuất PDF, TV3 kiểm chạy sạch, TV4 duyệt ZIP. Mỗi thành viên dùng số liệu của chính nhóm để trả lời bốn câu hỏi §6.8 của đề và chuẩn bị ít nhất một câu về phần của thành viên khác.
