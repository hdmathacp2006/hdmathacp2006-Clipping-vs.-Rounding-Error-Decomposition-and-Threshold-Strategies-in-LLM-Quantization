# Phân công nhóm 01

| Thành viên | Phương án, phần phụ trách | Báo cáo | Duyệt |
|---|---|---|---|
| Phi Hùng (TV1) | MinMax, FP16/BF16, đối chứng MSE và bảng chính | §1, §2.1, §3.1–3.2 | TV3 |
| Quang Nhật (TV2) | ACIQ-Laplace, kiểm proxy, thí nghiệm theo ngoại lai, điều phối Modal | §2.2, §3.3, §5.1, §5.2 độ bền | TV4 |
| Phước Hùng (TV3) | Group128Asym, dịch tâm, CI cấp mô hình, evaluator và benchmark | §4.1–4.2, §5.2 độ nhạy, §7 | TV1 |
| Phúc Tài (TV4) | Group128, thí nghiệm mật độ, codec INT4, parity NumPy–PyTorch và đóng gói | §4.3, §6.1–6.2, §8 | TV2 |

Mỗi chủ phương án thực hiện và đối chiếu kết quả của mình. TV1 tích hợp kết quả chung. TV2 biên dịch báo cáo, TV3 kiểm chạy sạch.

[TV1](../src/tv1_minmax.py) · [TV2](../src/tv2_aciq.py) · [TV3](../src/tv3_group128_asym.py) · [TV4](../src/tv4_group128.py). Histogram là phép đo phụ của TV3 ở phiên bản trước. Dự đoán bổ sung do người tích hợp đề xuất; mỗi thành viên duyệt kết luận cho phương án của mình.
