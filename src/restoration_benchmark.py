"""CPU restoration timings with explicit packed input and FP32 output bytes."""

from __future__ import annotations

from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np

from src.experiments import log_log_slope
from src.io import save_table
from src.ops import NUMPY_OPS


def restoration_cases(size: int, group: int, seed: int):
    if size % group:
        raise ValueError("Benchmark size must be divisible by group size")
    rng = np.random.default_rng(seed)
    codes4 = rng.integers(-7, 8, size=size, dtype=np.int8)
    codes8 = rng.integers(-127, 128, size=size, dtype=np.int8)
    scales = rng.uniform(.0001, .02, size=size // group).astype(np.float32)
    packed = NUMPY_OPS.pack_int4(codes4)
    if not np.array_equal(NUMPY_OPS.unpack_int4(packed, (size,)), codes4):
        raise ValueError("INT4 benchmark failed the code round trip")
    dense = rng.normal(size=size).astype(np.float32)
    fp16 = dense.astype(np.float16)
    bf16 = (dense.view(np.uint32) >> 16).astype(np.uint16)

    def apply(values):
        return (values.astype(np.float32).reshape(-1, group) * scales[:, None]).reshape(-1)

    return {
        "int4": (packed.nbytes + scales.nbytes, lambda: apply(NUMPY_OPS.unpack_int4(packed, (size,)))),
        "int8": (codes8.nbytes + scales.nbytes, lambda: apply(codes8)),
        "fp16": (fp16.nbytes, lambda: fp16.astype(np.float32)),
        "bf16": (bf16.nbytes, lambda: (bf16.astype(np.uint32) << 16).view(np.float32)),
    }


def run_restoration_benchmark(config) -> list[dict]:
    settings = config["restore_benchmark"]
    rows, slopes = [], []
    for n in settings["sizes"]:
        for mode, (input_bytes, restore) in restoration_cases(n, settings["group_size"], config["seed"]).items():
            restore()
            timings = []
            for _ in range(settings["repeats"]):
                started = perf_counter()
                restored = restore()
                timings.append(perf_counter() - started)
                output_bytes = restored.nbytes
                del restored
            central = median(timings)
            tracemalloc.start()
            try:
                restore()
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            rows.append(dict(mode=mode, weights=n, repeats=len(timings), median_seconds=central,
                             mad_seconds=median([abs(t - central) for t in timings]),
                             input_bytes=input_bytes, output_bytes=output_bytes, peak_traced_bytes=peak,
                             effective_gb_per_second=(input_bytes + output_bytes) / central / 1e9))
    for mode in sorted({r["mode"] for r in rows}):
        series = [r for r in rows if r["mode"] == mode]
        for metric in ("median_seconds", "peak_traced_bytes"):
            slope, r2 = log_log_slope([r["weights"] for r in series], [r[metric] for r in series])
            slopes.append(dict(mode=mode, metric=metric, theory="O(N)", slope=slope, r_squared=r2))
    folder = config.path("results") / "a3"
    save_table(folder / "restore_benchmark.csv", rows)
    save_table(folder / "restore_slopes.csv", slopes)
    return rows
