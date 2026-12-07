# Nguồn và giấy phép

* [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1), Apache-2.0. Cách lấy mẫu, checksum và giấy phép ở [tv3/](tv3/README.md).
* [WikiText-2 raw test](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3), bài viết từ Wikipedia theo CC BY-SA và GFDL. prepare_assets ghi SHA-256 của parquet đã tải.
* [Snapshot qwen1p7b-b2 và cấu hình tại thời điểm chạy](https://github.com/hdmathacp2006/Clipping-vs.-Rounding-Error-Decomposition-and-Threshold-Strategies-in-LLM-Quantization-/tree/0e26147119332096c6cfd36a3387116064ea96ce). CPU kiểm inventory trước khi dùng số liệu. Snapshot chỉ dùng làm số liệu lưu trữ và đối chiếu; cặp INT4 mới có run ID riêng.
* [Khối BF16 liền kề](blocks/README.md) ghi offset và digest; các bit lấy từ cùng model đã ghim, theo giấy phép Apache-2.0.
