# Bảng số liệu dùng trong báo cáo

<!-- threshold -->
### Cực tiểu trên lưới phân vị

| Mẫu | Bit | Lưới | Phân vị | MSE cắt | MSE tròn | MSE tổng |
| --- | --- | --- | --- | --- | --- | --- |
| original | 4 | tensor | P99.25 | 1.53309413141e-05 | 2.29914840014e-05 | 3.83224253155e-05 |
| original | 4 | group | P99.75 | 1.61346091099e-06 | 2.73269944782e-05 | 2.89404553892e-05 |
| original | 4 | group_asym | P99.75 | 9.34073389445e-07 | 1.9097165734e-05 | 2.00312391235e-05 |
| original | 8 | tensor | P100 | 0 | 4.23349458317e-07 | 4.23349458317e-07 |
| original | 8 | group | P100 | 0 | 9.77698461617e-08 | 9.77698461617e-08 |
| original | 8 | group_asym | P100 | 5.68561958452e-10 | 7.12969662782e-08 | 7.18655282366e-08 |

[Nguồn · a3/threshold_minima.csv](../results/a3/threshold_minima.csv)

<!-- methods -->
### Bốn cấu hình INT4 trên fixture

| Phương án | Mẫu | MSE cắt | MSE tròn | MSE tổng |
| --- | --- | --- | --- | --- |
| minmax | original | 0 | 0.000136519274909 | 0.000136519274909 |
| aciq_laplace | original | 8.5716338567e-06 | 3.2537383707e-05 | 4.11090175637e-05 |
| group128_asym | original | 1.93840565367e-07 | 2.05673227736e-05 | 2.0761163339e-05 |
| group128_quant | original | 0 | 3.27102523728e-05 | 3.27102523728e-05 |
| minmax | outlier | 0 | 0.00141779289034 | 0.00141779289034 |
| aciq_laplace | outlier | 0.000903029155551 | 3.32119183004e-05 | 0.000936241073851 |
| group128_asym | outlier | 7.54297831418e-06 | 3.37397388402e-05 | 4.12827171543e-05 |
| group128_quant | outlier | 0 | 5.09355034045e-05 | 5.09355034045e-05 |

[Nguồn · a3/method_comparison.csv](../results/a3/method_comparison.csv)

<!-- density -->
### Đổi hạng tại G = 128, INT4

| Biên độ/σ | pG | Nhóm có ngoại lai | Δ MSE¹ | CI 95% | Ưu tiên |
| --- | --- | --- | --- | --- | --- |
| 4 | 0.5 | 39.01% | -0.0007178 | [-0.001108; -0.000308] | group128_quant |
| 4 | 1 | 63.23% | -0.0001391 | [-0.0004595; 0.0001863] | uncertain |
| 4 | 2 | 87.08% | 0.0006644 | [0.0003934; 0.0009474] | aciq_laplace |
| 4 | 4 | 98.23% | 0.001531 | [0.001305; 0.00175] | aciq_laplace |
| 8 | 0.5 | 39.01% | -0.05021 | [-0.05152; -0.04894] | group128_quant |
| 8 | 1 | 63.23% | -0.1008 | [-0.1023; -0.0992] | group128_quant |
| 8 | 2 | 87.08% | -0.1947 | [-0.197; -0.1925] | group128_quant |
| 8 | 4 | 98.23% | -0.3188 | [-0.3219; -0.3158] | group128_quant |

[Nguồn · a3/outlier_reversal_summary.csv](../results/a3/outlier_reversal_summary.csv)

<!-- float -->
### Kiểm sai số làm tròn của lưu trữ dấu phẩy động

| Mẫu | Định dạng | Unit roundoff | Số đổi | Tràn | Vi phạm cận |
| --- | --- | --- | --- | --- | --- |
| fixture | float16_storage | 0.00048828125 | 1 | 0 | 0 |
| fixture | bfloat16_storage | 0.00390625 | 0 | 0 | 0 |
| stress | float16_storage | 0.00048828125 | 3 | 1 | 0 |
| stress | bfloat16_storage | 0.00390625 | 3 | 0 | 0 |

[Nguồn · a3/float_storage.csv](../results/a3/float_storage.csv)

<!-- threshold_ci -->
### CI percentile cho vị trí ngưỡng đối xứng per-tensor

| Bit | Số hàng | Ngưỡng | CI 95% | Lượt |
| --- | --- | --- | --- | --- |
| 4 | 1024 | 0.11746 | [0.1104; 0.12402] | 2000 |
| 8 | 1024 | 0.28516 | [0.23335; 0.28516] | 2000 |

[Nguồn · a3/threshold_uncertainty.csv](../results/a3/threshold_uncertainty.csv)

<!-- complexity -->
### Hệ số góc log–log trên toàn dải / dải lớn

| Phương án | Pha | Thời gian lý thuyết | Thời gian | RSS | Cấp phát thêm |
| --- | --- | --- | --- | --- | --- |
| minmax | select | O(N) | 0.985 / 1.045 | 0.370 / 0.691 | 1.000 / 1.000 |
| minmax | quantize | O(N) | 1.152 / 1.067 | 0.396 / 0.723 | 0.999 / 1.000 |
| aciq_laplace | select | O(N + K) | 1.137 / 1.014 | 0.370 / 0.691 | 1.000 / 1.000 |
| aciq_laplace | quantize | O(N) | 1.105 / 1.029 | 0.396 / 0.722 | 0.999 / 1.000 |
| group128_asym | select | O(N) | 0.828 / 0.948 | 0.233 / 0.485 | 0.997 / 1.000 |
| group128_asym | quantize | O(N) | 1.044 / 1.030 | 0.412 / 0.741 | 0.999 / 1.000 |
| group128_quant | select | O(N) | 0.967 / 0.946 | 0.280 / 0.561 | 0.998 / 1.000 |
| group128_quant | quantize | O(N) | 0.985 / 1.036 | 0.393 / 0.719 | 0.999 / 1.000 |

[Nguồn · tv3/complexity_slopes.csv](../results/tv3/complexity_slopes.csv)

<!-- model -->
### Chất lượng và chi phí lưu trữ cấp mô hình

| Cấu hình | Run | Token | PPL | MSE trọng số | Byte trọng số | Forward (s) |
| --- | --- | --- | --- | --- | --- | --- |
| aciq_laplace_int4 | a3-final-20261206-232708 | 298876 | 85.68896 | 3.23058597285e-05 | 1949885435 | 0.52447 |
| aciq_laplace_int8 | a3-final-20261206-232708 | 298876 | 12.63929 | 5.95618561987e-07 | 2654529099 | 0.52456 |
| bfloat16_storage | a3-final-20261206-232708 | 298876 | 11.57942 | — | 4063581558 | 0.52067 |
| float16_storage | a3-final-20261206-232708 | 298876 | 11.57942 | — | 4063581241 | 0.52090 |
| fp32_reference | a3-final-20261206-232708 | 298876 | 11.57942 | — | 6882415323 | 0.52133 |
| group128_asym_int4 | a3-final-20261206-232708 | 298876 | 14.15118 | 1.36606153481e-05 | 2004977043 | 0.52400 |
| group128_asym_int8 | a3-final-20261206-232708 | 298876 | 11.58924 | 4.73069697054e-08 | 2709620803 | 0.52506 |
| group128_quant_int4 | a3-final-20261206-232708 | 298876 | 14.49724 | 1.9151959247e-05 | 1993944851 | 0.52361 |
| group128_quant_int8 | a3-final-20261206-232708 | 298876 | 11.62884 | 5.83275271586e-08 | 2698588459 | 0.52527 |
| minmax_int4 | a3-final-20261206-232708 | 298876 | 1.625084e+07 | 0.000604943999786 | 1949883283 | 0.52056 |
| minmax_int8 | a3-final-20261206-232708 | 298876 | 12.35162 | 2.35976578219e-06 | 2654527291 | 0.52372 |

[Nguồn · matrix/a3-final-20261206-232708/full/format_comparison.csv](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv)

<!-- model_ci -->
### CI ghép cặp theo tài liệu

| A | B | Số tài liệu | Δ NLL/token (B − A) | CI 95% |
| --- | --- | --- | --- | --- |
| fp32_reference | group128_asym_int4 | 62 | +0.20057 | [+0.19326; +0.20765] |
| fp32_reference | group128_quant_int4 | 62 | +0.22473 | [+0.21605; +0.23339] |
| fp32_reference | group128_quant_int8 | 62 | +0.00426 | [+0.00386; +0.00473] |
| aciq_laplace_int4 | group128_quant_int4 | 62 | -1.77677 | [-1.81276; -1.73947] |
| group128_asym_int4 | group128_quant_int4 | 62 | +0.02416 | [+0.01752; +0.03040] |
| aciq_laplace_int8 | minmax_int8 | 62 | -0.02302 | [-0.02789; -0.01822] |
| float16_storage | bfloat16_storage | 62 | -0.00000 | [-0.00000; +0.00000] |

[Nguồn · matrix/a3-final-20261206-232708/full/paired_ci.csv](../results/matrix/a3-final-20261206-232708/full/paired_ci.csv)
