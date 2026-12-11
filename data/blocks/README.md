# Khối trọng số liền kề (data/blocks)

**Nguồn.** [Qwen3-1.7B-Base @ ea980cb](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1), tệp `model.safetensors`, giấy phép Apache-2.0 (bản sao ở [LICENSE](LICENSE)). SHA-256 của checkpoint: `6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841`.

**Nội dung.** 21 khối: lớp 0, 13, 27 × 7 phép chiếu (q, k, v, o, gate, up, down), tổng 1.769.472 trọng số.
- Mỗi khối gồm 32 hàng nguyên, liên tiếp, lấy quanh hàng chứa max abs(w) của tensor. Vì vậy khối giữ trọng số lớn nhất của tensor, và mọi nhóm 128 là 128 trọng số kề nhau thật.
- Lưu dạng bit BF16 gốc (uint16, thứ tự hàng), nối liền các khối, nên không mất mát.
- `parent.json` ghi cho từng khối: hàng đầu, kích thước, offset trong `blocks_bf16.npy`, σ, mean abs, max abs của **cả tensor**, và SHA-256 byte gốc của tensor.

**Cách trích lại.** Tải checkpoint bằng `python scripts/download_assets.py`, rồi chạy `python scripts/extract_blocks.py`. Mã đọc trực tiếp header safetensors, không cần PyTorch.

**Kiểm toàn vẹn.** `src/blocks.py` so SHA-256 của `blocks_bf16.npy` với `parent.json` và so revision với `config.yaml` mỗi lần đọc.

**Giới hạn.** Khối thiên về đuôi, vì luôn chứa hàng có max abs(w). Ngưỡng per-tensor trên khối được tính từ phân vị của chính khối, không phải của cả tensor.
