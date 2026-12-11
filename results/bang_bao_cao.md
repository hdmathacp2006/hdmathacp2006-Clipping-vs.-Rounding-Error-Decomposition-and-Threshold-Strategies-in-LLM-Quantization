# Bảng số liệu dùng trong báo cáo

<!-- threshold -->
### Cực tiểu trên lưới phân vị

| Mẫu | Bit | Lưới | Phân vị | MSE cắt | MSE tròn | MSE tổng |
| --- | --- | --- | --- | --- | --- | --- |
| original | 4 | tensor | P99.25 | 1.53309413141e-05 | 2.29914840014e-05 | 3.83224253155e-05 |
| original | 4 | group | P99.75 | 1.61346091099e-06 | 2.73269944782e-05 | 2.89404553892e-05 |
| original | 4 | group_asym | P99.75 | 9.34073389445e-07 | 1.9097165734e-05 | 2.00312391235e-05 |
| original | 8 | tensor | P99.995 | 2.67317537478e-08 | 3.75023799803e-07 | 4.01755553551e-07 |
| original | 8 | group | P99.999 | 2.58153745755e-11 | 9.76873111228e-08 | 9.77131264974e-08 |
| original | 8 | group_asym | P99.999 | 6.27380749279e-10 | 7.12275690536e-08 | 7.18549498029e-08 |

[Nguồn · a3/threshold_minima.csv](../results/a3/threshold_minima.csv)

<!-- methods -->
### Bốn cấu hình INT4 trên fixture

| Phương án | Mẫu | MSE cắt | MSE tròn | MSE tổng | Tỉ lệ về mã 0 |
| --- | --- | --- | --- | --- | --- |
| minmax | original | 0 | 0.000137 | 0.000137 | 45.6% |
| aciq_laplace | original | 8.57e-06 | 3.25e-05 | 4.11e-05 | 23.9% |
| group128_asym | original | 1.94e-07 | 2.06e-05 | 2.08e-05 | 18.2% |
| group128_quant | original | 0 | 3.27e-05 | 3.27e-05 | 22.2% |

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
| 8 | 1024 | 0.27036 | [0.23335; 0.2822] | 2000 |

[Nguồn · a3/threshold_uncertainty.csv](../results/a3/threshold_uncertainty.csv)

<!-- sources -->
### Tác hại đo trực tiếp: chỉ cắt và chỉ làm tròn (GPU, 62 tài liệu, CI 95% ghép cặp)

| Phương án | MSE chỉ cắt | ΔNLL/token chỉ cắt | MSE chỉ tròn | ΔNLL/token chỉ tròn | k_cắt / k_tròn |
| --- | --- | --- | --- | --- | --- |
| ACIQ INT4 | 2.9e-06 | +0.8328 [+0.8111; +0.8541] | 2.94e-05 | +0.4998 [+0.4807; +0.5186] | 16.9 [16.2; 17.6] |
| ACIQ INT8 | 2.18e-07 | +0.0703 [+0.0671; +0.0734] | 3.77e-07 | +0.0109 [+0.0101; +0.0118] | 11.1 [10.2; 12.1] |
| Group128@P99,75 INT4 | 3.39e-07 | +0.0261 [+0.0240; +0.0281] | 1.74e-05 | +0.2616 [+0.2535; +0.2700] | 5.12 [4.7; 5.55] |
| Group128@P99,75 INT8 | 3.39e-07 | +0.0261 [+0.0240; +0.0281] | 5.3e-08 | +0.0030 [+0.0026; +0.0035] | 1.34 [1.13; 1.6] |

[Nguồn · a3/source_harm.csv](../results/a3/source_harm.csv)

<!-- blocks -->
### Ngưỡng tối ưu p* trên 21 khối liền kề giữ đuôi (3 lớp × 7 phép chiếu)

| Lưới | Trung vị p* | CI 95% trung vị (bootstrap tensor) | Khoảng p* | Phần tròn tại p* | Tensor có p* = P100 |
| --- | --- | --- | --- | --- | --- |
| Group128 INT4 | P99,5 | [P99,5; P99,5] | P99 – P99,95 | 89% | 0% |
| Group128Asym INT4 | P99,5 | [P99,5; P99,75] | P99,5 – P99,95 | 94% | 0% |
| Per-tensor INT4 | P99,25 | [P99; P99,5] | P98,5 – P99,5 | 54% | 0% |
| Group128 INT8 | P99,999 | [P99,999; P99,999] | P99,995 – P100 | 100% | 19% |
| Group128Asym INT8 | P99,999 | [P99,999; P99,999] | P99,995 – P100 | 99% | 10% |
| Per-tensor INT8 | P99,999 | [P99,995; P99,999] | P99,995 – P100 | 83% | 5% |

[Nguồn · a3/blocks_summary.csv](../results/a3/blocks_summary.csv)

<!-- complexity -->
### Thời gian, bộ nhớ và bộ đệm theo N (độ dốc toàn dải / dải lớn, CI 95% bootstrap lần lặp)

| Phương án | Pha | Bậc thời gian | Độ dốc thời gian | Độ dốc cấp phát | c lý thuyết / đo (B/trọng số) | N vượt L3 | ns/trọng số trong L2 / ngoài L3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| minmax | select | O(N) | 1.18 / 0.97 [0.87; 1.05] | 1.000 | 8.00 / 8.00 | 1,179,648 | 6.55 / 12.7 |
| minmax | quantize | O(N) | 1.14 / 1.15 [1.04; 1.27] | 1.000 | 50.00 / 50.00 | 325,420 | 96.8 / 169 |
| aciq_laplace | select | O(N + K) | 1.10 / 1.09 [1.07; 1.14] | 1.000 | 8.00 / 8.00 | 1,179,648 | 11.5 / 13.8 |
| aciq_laplace | quantize | O(N) | 1.29 / 1.40 [1.33; 1.78] | 1.000 | 50.00 / 50.00 | 325,420 | 105 / 161 |
| group128_asym | select | O(N) | 0.90 / 0.87 [0.78; 1.03] | 1.000 | 8.31 / 8.31 | 1,157,049 | 16.6 / 10.9 |
| group128_asym | quantize | O(N) | 1.03 / 1.08 [0.94; 1.15] | 1.000 | 57.44 / 57.45 | 288,434 | 129 / 158 |
| group128_quant | select | O(N) | 0.80 / 0.90 [0.86; 0.99] | 1.000 | 16.06 / 16.06 | 784,389 | 27 / 15.3 |
| group128_quant | quantize | O(N) | 1.22 / 1.25 [1.16; 1.43] | 1.000 | 49.12 / 49.12 | 330,405 | 102 / 227 |

[Nguồn · tv3/complexity_slopes.csv](../results/tv3/complexity_slopes.csv) · [memory_constant.csv](../results/tv3/memory_constant.csv) · [cache_levels.csv](../results/tv3/cache_levels.csv) · [complexity_summary.csv](../results/tv3/complexity_summary.csv)

<!-- decision -->
### Bảng quyết định: đặc tính đo được → lựa chọn → bằng chứng

| Đặc tính X (đo được) | Chọn Y | Bằng chứng Z |
| --- | --- | --- |
| Bit = 8 (fixture, cả ba lưới) | Ngưỡng ≥ P99,995: gần như không cắt | Cực tiểu lưới: tensor P99.995, group P99.999, group_asym P99.999 |
| Ngoại lai 4σ, pG ≤ 0,5 (G = 128) | Group128 | Δ = -0.000718, CI [-0.0011; -0.00031] (Group − ACIQ, 30 seed) |
| Ngoại lai 4σ, pG = 1 | Chưa phân biệt; giữ cả hai | Δ = -0.000139, CI [-0.00046; 0.00019] |
| Ngoại lai 4σ, pG ≥ 2 | ACIQ | Δ = 0.000664, CI [0.00039; 0.00095] |
| Ngoại lai 8σ, mọi pG > 0 đã thử | Group128Asym, rồi Group128 | Δ Asym − ACIQ = -0.332 … -0.027; Δ Group − ACIQ = -0.319 … -0.0129 |
| Chỉ có scale theo tensor; ngoại lai mật độ 0.1%: ≥ 32σ; mật độ 1.0%: ≥ 8σ; mật độ 5.0%: ≥ 8σ | MinMax hơn ACIQ | Δ ACIQ − MinMax = 0.146 … 204, mọi CI > 0 |
| Chỉ có scale theo tensor; ngoại lai nhỏ hơn các ngưỡng trên | ACIQ hơn MinMax | Δ ACIQ − MinMax = -0.302 … -0.0795, mọi CI < 0 |
| Nhóm đã khớp lưới đối xứng (dịch tâm 0) | Group128 đối xứng | Δ Asym − Sym = 0.00169 |
| Nhóm lệch tâm (dịch > 0 đã thử) | Group128Asym | Δ Asym − Sym = -0.00816 … -0.000605 |

[Nguồn · a3/outlier_reversal_summary.csv](../results/a3/outlier_reversal_summary.csv) · [decision_table.csv](../results/a3/decision_table.csv) · [threshold_minima.csv](../results/a3/threshold_minima.csv) · [midpoint_shift.csv](../results/a3/midpoint_shift.csv)

<!-- traits -->
### Đặc tính đo được của tensor thật

| Tensor | max abs(w)/σ | Kurtosis | pG (abs(w) ≥ 4σ) | pG (abs(w) ≥ 8σ) |
| --- | --- | --- | --- | --- |
| fixture original | 7.52 (ước √2·β: 6.99) | 4.95 | 0.281 | 0 |
| fixture outlier | 57.9 (ước √2·β: 69.1) | 1.38e+03 | 0.0781 | 0.0156 |
| Qwen, 196/196 tensor (σ = √2·β ước từ ACIQ) | P10/P50/P90 = 8.33/14.7/21.7; ≥ 8σ: 91%; ≥ 32σ: 1% | — | — | — |

[Nguồn · a3/fixture_traits.csv](../results/a3/fixture_traits.csv) · [qwen_tensor_traits.csv](../results/a3/qwen_tensor_traits.csv)

<!-- dequant -->
### Giải lượng tử về FP32 (độ dốc toàn dải / dải lớn; N = 4,194,304)

| Định dạng | Độ dốc | ns/trọng số | GB/s |
| --- | --- | --- | --- |
| int4_group | 0.983 / 0.850 | 16.3 | 0.278 |
| int8_group | 1.105 / 0.835 | 10.2 | 0.495 |
| float16 | 1.107 / 0.995 | 15.1 | 0.398 |
| bfloat16 | 1.158 / 0.928 | 13.1 | 0.457 |

[Nguồn · tv3/dequant_cost.csv](../results/tv3/dequant_cost.csv) · [dequant_slopes.csv](../results/tv3/dequant_slopes.csv)

<!-- block_decision -->
### Bảng quyết định áp lên 21 khối thật (INT4, MSE tổng)

| Bảng chọn | Số khối | Khớp cực tiểu đo | Phương án thắng đo được |
| --- | --- | --- | --- |
| group128_asym | 18 | 18/18 | group128_asym ×18 |
| group128_quant | 3 | 0/3 | group128_asym ×3 |
| Tổng | 21 | 18/21 | — |

[Nguồn · a3/blocks_decision.csv](../results/a3/blocks_decision.csv)

<!-- k_rule -->
### Quy tắc k: cực tiểu k·MSE cắt + MSE tròn + MSE chéo trên 21 khối (hai đầu CI của k: xem CSV)

| Nguồn k | Lựa chọn | k | Trung vị p*_k | Khoảng | p*_k = P100 | ΔNLL siêu cộng tính |
| --- | --- | --- | --- | --- | --- | --- |
| group128_p9975 INT4 | k = 1 (cực tiểu MSE) | 1 | P99,5 | P99 – P99,95 | 0% | +0.014 |
| group128_p9975 INT4 | k điểm | 5.12 | P99,9 | P99,9 – P99,99 | 0% | +0.014 |
| group128_p9975 INT8 | k = 1 (cực tiểu MSE) | 1 | P99,999 | P99,995 – P100 | 19% | +0.001 |
| group128_p9975 INT8 | k điểm | 1.34 | P99,999 | P99,995 – P100 | 19% | +0.001 |
| aciq_laplace INT4 | k = 1 (cực tiểu MSE) | 1 | P99,25 | P98,5 – P99,5 | 0% | +0.669 |
| aciq_laplace INT4 | k điểm | 16.9 | P99,975 | P99,9 – P99,995 | 0% | +0.669 |

[Nguồn · a3/k_rule.csv](../results/a3/k_rule.csv)

<!-- signal -->
### Sai số đầu ra một lớp y = E·x so với tín hiệu W·x (21 khối, 64 đầu vào N(0, I))

| Phương án | Tỉ lệ bị cắt | corr(y_cắt, Wx) trung vị [min; max] | corr(y_tròn, Wx) trung vị [min; max] | R tương tác |
| --- | --- | --- | --- | --- |
| aciq_laplace INT4 | 0.23% | +0.229 [+0.08; +0.46] | +0.001 [-0.04; +0.05] | 0.9990 |
| aciq_laplace INT8 | 0.01% | +0.106 [+0.00; +0.29] | +0.012 [-0.15; +0.05] | 1.0000 |
| group128_p9975 INT4 | 0.77% | +0.219 [+0.15; +0.30] | -0.001 [-0.05; +0.09] | 1.0006 |
| group128_p9975 INT8 | 0.77% | +0.219 [+0.15; +0.30] | +0.008 [-0.05; +0.06] | 1.0012 |

[Nguồn · a3/signal_correlation_summary.csv](../results/a3/signal_correlation_summary.csv)

<!-- bounds -->
### Cận sai số làm tròn của chính phép đo

| Kiểm tra | Số hàng | Cận | max (sai lệch / cận) | Vi phạm |
| --- | --- | --- | --- | --- |
| Đồng nhất SSE, fixture | 192 | γ_(n+10)·(SSE + SSE_c + SSE_r + 2√(SSE_c·SSE_r)) | 0.00027 | 0 |
| Đồng nhất SSE, blocks | 2016 | γ_(n+10)·(SSE + SSE_c + SSE_r + 2√(SSE_c·SSE_r)) | 3.3e-05 | 0 |
| Khôi phục FP32 so với FP64, 21 khối | 126 | (2u₃₂ + u₃₂²)·abs(ŵ) | 0.93 | 0 (ΔMSE tương đối ≤ 2e-07) |

[Nguồn · a3/identity_bound.csv](../results/a3/identity_bound.csv) · [fp32_dequant_bound.csv](../results/a3/fp32_dequant_bound.csv)

<!-- memory -->
### Hằng số bộ nhớ c (byte/trọng số): lý thuyết và đo tracemalloc; mốc bộ đệm

| Phương án | Pha | c lý thuyết | c đo | Lệch | N vượt L2 / L3 | ns/trọng số trong L2 / ngoài L3 |
| --- | --- | --- | --- | --- | --- | --- |
| minmax | select | 8.00 | 8.00 | +0.0% | 917,504 / 1,179,648 | 6.55 / 12.7 |
| minmax | quantize | 50.00 | 50.00 | +0.0% | 253,105 / 325,420 | 96.8 / 169 |
| aciq_laplace | select | 8.00 | 8.00 | +0.0% | 917,504 / 1,179,648 | 11.5 / 13.8 |
| aciq_laplace | quantize | 50.00 | 50.00 | +0.0% | 253,105 / 325,420 | 105 / 161 |
| group128_asym | select | 8.31 | 8.31 | +0.0% | 899,927 / 1,157,049 | 16.6 / 10.9 |
| group128_asym | quantize | 57.44 | 57.45 | +0.0% | 224,337 / 288,434 | 129 / 158 |
| group128_quant | select | 16.06 | 16.06 | +0.0% | 610,081 / 784,389 | 27 / 15.3 |
| group128_quant | quantize | 49.12 | 49.12 | +0.0% | 256,981 / 330,405 | 102 / 227 |

[Nguồn · tv3/memory_constant.csv](../results/tv3/memory_constant.csv) · [cache_levels.csv](../results/tv3/cache_levels.csv)

<!-- matmul -->
### Nhân ma trận y = W·X, W 6144×2048, theo định dạng lưu (CPU, 16 token; shape nhỏ hơn: xem CSV)

| Định dạng | MiB lưu | ms | × FP32 | Sai số tương đối của y |
| --- | --- | --- | --- | --- |
| float32 | 48.0 | 22.6 | 1 | 0 |
| float16_native | 24.0 | 5.07e+03 | 224 | 0.00036 |
| float16 | 24.0 | 165 | 7.29 | 0.00021 |
| bfloat16 | 24.0 | 165 | 7.27 | 0.0033 |
| int8_group | 12.4 | 164 | 7.24 | 0.0065 |
| int4_group | 6.4 | 280 | 12.4 | 0.12 |
| int4_group_blockwise | 6.4 | 989 | 43.7 | 0.12 |

[Nguồn · tv3/matmul_cost.csv](../results/tv3/matmul_cost.csv)

<!-- coverage -->
### Độ phủ thực của CI 95% bootstrap tài liệu

| Kịch bản | Số tài liệu | Cỡ cụm m | Độ phủ | Wilson 95% |
| --- | --- | --- | --- | --- |
| Gauss tổng hợp | 8 | 1 | 86.4% | [84.1%; 88.4%] |
| Gauss tổng hợp | 62 | 1 | 95.2% | [93.7%; 96.4%] |
| Plasmode độc lập | 8 | 1 | 87.6% | [85.4%; 89.5%] |
| Plasmode độc lập | 16 | 1 | 88.5% | [86.4%; 90.3%] |
| Plasmode độc lập | 32 | 1 | 94.5% | [92.9%; 95.8%] |
| Plasmode độc lập | 62 | 1 | 93.4% | [91.7%; 94.8%] |
| Plasmode cụm | 62 | 2 | 81.6% | [79.1%; 83.9%] |
| Plasmode cụm | 62 | 4 | 63.4% | [60.4%; 66.3%] |

[Nguồn · tv3/coverage.csv](../results/tv3/coverage.csv)

<!-- group_grid -->
### Cỡ nhóm G trên khối liền kề, INT4: đối xứng và bất đối xứng (trung vị 21 khối; INT8: xem CSV)

| Bit | G | Bit/trọng số sym / asym | MSE/σ² sym | MSE/σ² asym | Asym/Sym | Khối Asym tốt hơn |
| --- | --- | --- | --- | --- | --- | --- |
| INT4 | 32 | 5 / 5.25 | 0.0102 | 0.00684 | 0.671 | 100% |
| INT4 | 64 | 4.5 / 4.62 | 0.0129 | 0.00889 | 0.689 | 100% |
| INT4 | 128 | 4.25 / 4.31 | 0.0161 | 0.0113 | 0.695 | 100% |
| INT4 | 256 | 4.12 / 4.16 | 0.0199 | 0.0141 | 0.705 | 100% |
| INT4 | 512 | 4.06 / 4.08 | 0.0258 | 0.0175 | 0.718 | 100% |

[Nguồn · a3/blocks_group_grid_summary.csv](../results/a3/blocks_group_grid_summary.csv)

<!-- model -->
### Chất lượng và chi phí lưu trữ cấp mô hình

| Cấu hình | PPL | MSE cắt | MSE tròn | Phần cắt / MSE | Trọng số bị cắt | Byte trọng số | Forward (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aciq_laplace_int4 | 85.689 | 2.9e-06 | 2.94e-05 | 9.0% | 0.1525% | 1949885435 | 0.5245 |
| aciq_laplace_int8 | 12.639 | 2.18e-07 | 3.77e-07 | 36.7% | 0.0028% | 2654529099 | 0.5246 |
| bfloat16_storage | 11.579 | — | — | — | — | 4063581558 | 0.5207 |
| float16_storage | 11.579 | — | — | — | — | 4063581241 | 0.5209 |
| fp32_reference | 11.579 | — | — | — | — | 6882415323 | 0.5213 |
| group128_asym_int4 | 14.151 | 1.17e-07 | 1.35e-05 | 0.9% | 0.9515% | 2004977043 | 0.5240 |
| group128_asym_int8 | 11.589 | 3.77e-10 | 4.69e-08 | 0.8% | 0.7849% | 2709620803 | 0.5251 |
| group128_quant_int4 | 14.497 | 0 | 1.92e-05 | 0.0% | 0.0000% | 1993944851 | 0.5236 |
| group128_quant_int8 | 11.629 | 0 | 5.83e-08 | 0.0% | 0.0000% | 2698588459 | 0.5253 |
| minmax_int4 | 1.6251e+07 | 0 | 0.000605 | 0.0% | 0.0000% | 1949883283 | 0.5206 |
| minmax_int8 | 12.352 | 0 | 2.36e-06 | 0.0% | 0.0000% | 2654527291 | 0.5237 |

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

<!-- harm -->
### Chặn dưới tác hại của MSE cắt so với MSE tròn (INT8, cùng 62 tài liệu)

| Đổi phương án | Δ MSE cắt | Δ MSE tròn | Δ NLL/token, CI 95% | k_cắt / k_tròn | k_cắt (nat/token trên 1 MSE) |
| --- | --- | --- | --- | --- | --- |
| MinMax INT8 → ACIQ INT8 | +2.18e-07 | -1.98e-06 | +0.0230 [+0.0182; +0.0279] | > 9.08 | > 8.34e+04 |

[Nguồn · matrix/a3-final-20261206-232708/full/paired_ci.csv](../results/matrix/a3-final-20261206-232708/full/paired_ci.csv)
