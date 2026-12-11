"""One-time extraction of tail-preserving contiguous row blocks from the pinned Qwen checkpoint.

For each selected tensor, keep ``rows`` whole consecutive rows around the row holding max|w|,
so the block contains the tensor's largest weight and every group of 128 is 128 real
neighbouring weights. Blocks are stored as raw BF16 bits (uint16) to stay exact; whole-tensor
statistics are recorded so the report can compare block and tensor tails.

    python scripts/extract_blocks.py --checkpoint data/assets/model/model.safetensors
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402
from src.io import sha256_file, write_json  # noqa: E402


def bf16_to_float32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="data/assets/model/model.safetensors")
    args = parser.parse_args()
    config = Config.load(ROOT / "config.yaml")
    settings = config["blocks"]
    path = ROOT / args.checkpoint
    with path.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
    base = 8 + header_size
    data = np.memmap(path, dtype=np.uint8, mode="r")
    blocks, tensors = [], []
    for layer in settings["layers"]:
        for group, projections in config["model"]["projections"].items():
            for projection in projections:
                name = f"model.layers.{layer}.{group}.{projection}.weight"
                entry = header[name]
                if entry["dtype"] != "BF16":
                    raise ValueError(f"{name}: expected BF16, got {entry['dtype']}")
                start, end = entry["data_offsets"]
                raw = np.frombuffer(data[base + start: base + end], dtype="<u2").reshape(entry["shape"])
                values = bf16_to_float32(raw).astype(np.float64)
                peak_row = int(np.abs(values).max(axis=1).argmax())
                first = min(max(peak_row - settings["rows"] // 2, 0), raw.shape[0] - settings["rows"])
                block = raw[first: first + settings["rows"]]
                sigma = float(values.std())
                tensors.append(dict(
                    tensor=name, layer=layer, projection=projection, shape=entry["shape"],
                    first_row=first, rows=settings["rows"], offset=sum(b.size for b in blocks),
                    size=int(block.size), tensor_sigma=sigma,
                    tensor_mean_abs=float(np.abs(values).mean()),
                    tensor_max_abs=float(np.abs(values).max()),
                    tensor_max_abs_over_sigma=float(np.abs(values).max()) / sigma,
                    tensor_bytes_sha256=__import__("hashlib").sha256(raw.tobytes()).hexdigest(),
                ))
                blocks.append(block.ravel())
    folder = config.path("blocks")
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "blocks_bf16.npy", np.concatenate(blocks))
    write_json(folder / "parent.json", dict(
        model=config["model"]["repo"], revision=config["model"]["revision"], file=path.name,
        checkpoint_sha256=sha256_file(path), encoding="uint16 BF16 bits, row-major, blocks concatenated",
        blocks_npy_sha256=sha256_file(folder / "blocks_bf16.npy"), tensors=tensors,
    ))
    print(folder, len(tensors), sum(t["size"] for t in tensors))


if __name__ == "__main__":
    main()
