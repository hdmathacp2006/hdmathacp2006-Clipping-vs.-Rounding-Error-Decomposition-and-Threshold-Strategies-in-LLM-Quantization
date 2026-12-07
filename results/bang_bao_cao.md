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

<!-- aligned -->
### Ngưỡng chọn trên sáu lớp, đánh giá trên 22 lớp

| Bit | Lưới | Phân vị chọn | MSE chuẩn hóa | Giảm so với P100 |
| --- | --- | --- | --- | --- |
| 4 | group | P99 | 0.014275 | 8.48% |
| 4 | group_asym | P99.5 | 0.010605 | 4.54% |
| 4 | tensor | P99 | 0.020193 | 65.62% |
| 8 | group | P100 | 4.7668e-05 | 0.00% |
| 8 | group_asym | P100 | 3.8635e-05 | 0.00% |
| 8 | tensor | P100 | 0.00018163 | 0.00% |

[Nguồn · a3/block_calibration.csv](../results/a3/block_calibration.csv)

<!-- aligned_ci -->
### Cực tiểu trên lớp giữ lại và CI theo cụm lớp

| Bit | Lưới | Cực tiểu | CI phân vị 95% | Chạm P100 |
| --- | --- | --- | --- | --- |
| 4 | group | P99.5 | [P99.5; P99.5] | 0% |
| 4 | group_asym | P99.5 | [P99.5; P99.5] | 0% |
| 4 | tensor | P99 | [P99; P99.25] | 0% |
| 8 | group | P100 | [P100; P100] | 100% |
| 8 | group_asym | P100 | [P100; P100] | 100% |
| 8 | tensor | P100 | [P100; P100] | 100% |

[Nguồn · a3/block_threshold_ci.csv](../results/a3/block_threshold_ci.csv)

<!-- restore_slopes -->
### Hồi quy log–log của khôi phục CPU

| Định dạng | Đại lượng | Lý thuyết | Độ dốc | R² |
| --- | --- | --- | --- | --- |
| BF16 | median_seconds | O(N) | 1.086 | 0.983 |
| BF16 | peak_traced_bytes | O(N) | 0.999 | 1.000 |
| FP16 | median_seconds | O(N) | 1.022 | 0.997 |
| FP16 | peak_traced_bytes | O(N) | 0.999 | 1.000 |
| INT4 | median_seconds | O(N) | 0.983 | 0.990 |
| INT4 | peak_traced_bytes | O(N) | 0.945 | 0.999 |
| INT8 | median_seconds | O(N) | 1.075 | 0.987 |
| INT8 | peak_traced_bytes | O(N) | 0.940 | 0.999 |

[Nguồn · a3/restore_slopes.csv](../results/a3/restore_slopes.csv)

<!-- complexity -->
### Hệ số góc log–log trên toàn dải / dải lớn

| Phương án | Pha | Thời gian lý thuyết | Thời gian | RSS | Cấp phát thêm |
| --- | --- | --- | --- | --- | --- |
| minmax | select | O(N) | 1.158 / 1.010 | 0.369 / 0.689 | 1.000 / 1.000 |
| minmax | quantize | O(N) | 1.133 / 1.097 | 0.395 / 0.721 | 1.000 / 1.000 |
| aciq_laplace | select | O(N + K) | 1.032 / 1.040 | 0.369 / 0.689 | 1.000 / 1.000 |
| aciq_laplace | quantize | O(N) | 1.124 / 1.107 | 0.395 / 0.721 | 1.000 / 1.000 |
| group128_asym | select | O(N) | 0.886 / 1.006 | 0.232 / 0.482 | 0.997 / 1.000 |
| group128_asym | quantize | O(N) | 0.983 / 1.096 | 0.411 / 0.740 | 0.999 / 1.000 |
| group128_quant | select | O(N) | 0.966 / 1.001 | 0.278 / 0.558 | 0.998 / 1.000 |
| group128_quant | quantize | O(N) | 1.086 / 1.084 | 0.392 / 0.717 | 0.999 / 1.000 |

[Nguồn · tv3/complexity_slopes.csv](../results/tv3/complexity_slopes.csv)

<!-- model -->
### Chất lượng và chi phí lưu trữ cấp mô hình

| Cấu hình | PPL | MSE cắt | MSE tròn | MSE tổng | Byte | Forward (s) |
| --- | --- | --- | --- | --- | --- | --- |
| aciq_laplace_int4 | 85.68896 | 2.905e-06 | 2.94e-05 | 3.231e-05 | 1949885435 | 0.52447 |
| aciq_laplace_int8 | 12.63929 | 2.185e-07 | 3.772e-07 | 5.956e-07 | 2654529099 | 0.52456 |
| bfloat16_storage | 11.57942 | — | — | — | 4063581558 | 0.52067 |
| float16_storage | 11.57942 | — | — | — | 4063581241 | 0.52090 |
| fp32_reference | 11.57942 | — | — | — | 6882415323 | 0.52133 |
| group128_asym_int4 | 14.15118 | 1.17e-07 | 1.354e-05 | 1.366e-05 | 2004977043 | 0.52400 |
| group128_asym_int8 | 11.58924 | 3.77e-10 | 4.693e-08 | 4.731e-08 | 2709620803 | 0.52506 |
| group128_quant_int4 | 14.49724 | 0 | 1.915e-05 | 1.915e-05 | 1993944851 | 0.52361 |
| group128_quant_int8 | 11.62884 | 0 | 5.833e-08 | 5.833e-08 | 2698588459 | 0.52527 |
| minmax_int4 | 1.625084e+07 | 0 | 0.0006049 | 0.0006049 | 1949883283 | 0.52056 |
| minmax_int8 | 12.35162 | 0 | 2.36e-06 | 2.36e-06 | 2654527291 | 0.52372 |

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

<!-- intervention -->
### Hiệu ứng ghép cặp của ablation

| Hiệu ứng | Δ NLL/token | CI 95% | Δ NLL/đơn vị MSE |
| --- | --- | --- | --- |
| aciq_clip_only - fp32_reference | +0.070268 | [+0.067133; +0.073415] | 3.2165e+05 |
| aciq_round_only - fp32_reference | +0.011005 | [+0.01017; +0.011911] | 29177 |
| aciq_clip_round - fp32_reference | +0.087581 | [+0.083854; +0.091369] | 1.4704e+05 |
| group128_p100 - fp32_reference | +0.22473 | [+0.21605; +0.23339] | 11734 |
| group128_calibrated - fp32_reference | +2.3365 | [+2.2375; +2.4389] | 1.3409e+05 |
| group128_calibrated - group128_p100 | +2.1118 | [+2.0179; +2.2093] | — |
| clipping_x_rounding | +0.0063081 | [+0.0052587; +0.0073609] | — |

[Nguồn · ablation/a3-ablation-20261207-233912/full/paired_ci.csv](../results/ablation/a3-ablation-20261207-233912/full/paired_ci.csv)

<!-- native -->
### Thời gian forward native

| Định dạng | Activation | Kiểm tra | Giây/cửa sổ | RMS logits |
| --- | --- | --- | --- | --- |
| fp32_reference | float32 | baseline | 0.063844 | — |
| float16_storage | float16 | baseline | 0.03766 | — |
| bfloat16_storage | bfloat16 | baseline | 0.037976 | — |
| minmax_int4 | bfloat16 | rejected_logits | — | 1.1094 |
| minmax_int8 | bfloat16 | passed | 0.044851 | 0.0070728 |
| aciq_laplace_int4 | bfloat16 | passed | 0.1881 | 0.015975 |
| aciq_laplace_int8 | bfloat16 | passed | 0.045043 | 0.0062914 |
| group128_asym_int4 | bfloat16 | passed | 0.51738 | 0.010604 |
| group128_asym_int8 | bfloat16 | passed | 0.44212 | 0.0066405 |
| group128_quant_int4 | bfloat16 | passed | 0.51728 | 0.0061261 |
| group128_quant_int8 | bfloat16 | passed | 0.44204 | 0.0055923 |

[Nguồn · native/a3-native-20261208-001437/full/inference.csv](../results/native/a3-native-20261208-001437/full/inference.csv)
