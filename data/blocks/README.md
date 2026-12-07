# Aligned BF16 checkpoint sample

The fixture contains all seven linear projection types in each of the 28 layers of the pinned Qwen3-1.7B-Base checkpoint. Each tensor contributes 16 rows sampled in four strata and one contiguous block of 512 weights per row. The column offset is aligned to 512, so all group sizes in the A3 sweep preserve the original row and group boundaries.

`samples_bf16.npy` stores the original little-endian BF16 bit patterns in a uint16 array. `parent.json` records the revision, seed, source shape, row and column, byte offset, per-tensor digest, header digest, and array digest. `scripts/prepare_block_fixture.py` rebuilds the sample with HTTP range requests. The CPU replay reads the checked-in sample directly.

The checkpoint is distributed under [Apache 2.0](../tv3/LICENSE). [Pinned model](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1).
