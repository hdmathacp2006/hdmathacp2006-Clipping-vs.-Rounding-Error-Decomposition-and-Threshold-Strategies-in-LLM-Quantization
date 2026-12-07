"""Sample bit-exact, aligned Qwen weight blocks from a pinned safetensors file."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config
from src.io import sha256_file, write_json


def read_range(url: str, start: int, size: int) -> bytes:
    end = start + size - 1
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    with urlopen(Request(f"{url}?a3_range={start}-{end}", headers=headers), timeout=75) as response:
        if response.status != 206 or not re.fullmatch(
            rf"bytes {start}-{end}/[0-9]+", response.headers.get("Content-Range", "")
        ):
            raise ValueError(f"Server did not return the requested byte range {start}-{end}")
        data = response.read(size + 1)
    if len(data) != size:
        raise ValueError(f"Incorrect byte length for range {start}-{end}")
    return data


def sample_tensor(task: tuple) -> tuple[dict, np.ndarray]:
    name, spec, url, header_end, design = task
    row_count, width = spec["shape"]
    block_width = design["width"]
    strata = design["row_strata"]
    rows_per_stratum = design["rows_per_stratum"]
    tensor_offset, tensor_end = spec["data_offsets"]
    if spec["dtype"] != "BF16" or width % block_width or tensor_end - tensor_offset != 2 * row_count * width:
        raise ValueError(f"Cannot sample aligned BF16 blocks from {name}")
    first = tensor_offset + header_end
    name_seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    rng = np.random.default_rng([design["seed"], name_seed])
    sampled, locations = [], []
    boundaries = np.linspace(0, row_count, strata + 1, dtype=int)
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        row = int(rng.integers(int(begin), int(end) - rows_per_stratum + 1))
        data = read_range(url, first + 2 * row * width, 2 * rows_per_stratum * width)
        slab = np.frombuffer(data, "<u2").reshape(rows_per_stratum, width)
        for offset, weights in enumerate(slab):
            column = int(rng.integers(width // block_width)) * block_width
            sampled.append(weights[column:column + block_width])
            locations.append({"row": row + offset, "column": column,
                              "start_byte": first + 2 * ((row + offset) * width + column)})
    sample = np.asarray(sampled, dtype="<u2")
    return {"tensor": name, "shape": spec["shape"], "tensor_first_byte": first,
            "locations": locations, "sample_sha256": hashlib.sha256(sample.tobytes()).hexdigest()}, sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = parser.parse_args()
    config = Config.load(args.config)
    design = config["block_study"]
    model = config["model"]
    filename = design["checkpoint_file"]
    url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{filename}"
    header_size = int.from_bytes(read_range(url, 0, 8), "little")
    if not 0 < header_size < 4_194_304:
        raise ValueError("Unexpected safetensors header length")
    header_end = 8 + header_size
    raw_header = read_range(url, 8, header_size)
    header = json.loads(raw_header)
    names = [name for name in config.target_tensor_names() if int(name.split(".")[2]) in design["layers"]]
    jobs = [(name, header[name], url, header_end, design) for name in names]
    with ThreadPoolExecutor(max_workers=design["download_workers"]) as pool:
        sampled = list(pool.map(sample_tensor, jobs))

    output = config.path("block_fixture")
    output.mkdir(parents=True, exist_ok=True)
    samples = output / "samples_bf16.npy"
    np.save(samples, np.stack([array for _, array in sampled]), allow_pickle=False)
    write_json(output / "parent.json", {
        "model": model["repo"], "revision": model["revision"], "file": filename,
        "dtype": "BF16", "layout": "tensor, sample row, aligned contiguous column",
        "seed": design["seed"], "width": design["width"],
        "header_sha256": hashlib.sha256(raw_header).hexdigest(),
        "samples_sha256": sha256_file(samples),
        "tensors": [record for record, _ in sampled],
    })
    print(f"Sampled {len(sampled)} tensors and wrote {samples}")


if __name__ == "__main__":
    main()
