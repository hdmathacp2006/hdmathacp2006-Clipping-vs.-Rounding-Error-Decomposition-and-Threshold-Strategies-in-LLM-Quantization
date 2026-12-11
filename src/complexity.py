"""Runtime and memory scaling benchmarks with log-log slope fits."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from src.config import Config
from src.io import host_peak_rss_bytes, save_table
from src.ops import NUMPY_OPS
from src.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.strategies import ThresholdRequest, build_all_strategies
from src.synthetic import SyntheticGenerator


def log_log_slope(sizes: Sequence[int], times_s: Sequence[float]) -> tuple[float, float]:
    """Estimate empirical complexity exponent via ordinary least squares on log-log scale."""
    lx = np.log(np.asarray(sizes, dtype=np.float64))
    ly = np.log(np.maximum(np.asarray(times_s, dtype=np.float64), 1e-12))
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return float(slope), float(r2)


def theoretical_bytes_per_weight(method: str, phase: str, group: int) -> float:
    """Peak bytes allocated per input weight, counted from the NumPy code before measuring.

    The float64 input already exists. Arrays alive at the peak (8 B per float64, 1 B per int8 code):
    - per-tensor ``select``: |x| (8). ``quantize`` (``quantize_tensor``): clipped 8, codes 1, restored 8,
      e_clip/e_round/e_total 24, one squared temporary 8, then |x| 8 + mask 1 for the clip count -> 50.
    - Group ``select``: padded copy 8 + |x| 8 (sym); padded copy 8 + per-group min/max work (asym).
    - Group ``quantize``: padded copy 8, codes 1, restored 8, three error arrays 24, squared temporary 8
      -> 49; asymmetric adds the clipped copy 8 -> 57. Per-group scale/threshold arrays add c/G.
    """
    per_group = {("minmax", "select"): (8, 0), ("aciq_laplace", "select"): (8, 0),
                 ("group128_quant", "select"): (16, 8), ("group128_asym", "select"): (8, 40),
                 ("minmax", "quantize"): (50, 0), ("aciq_laplace", "quantize"): (50, 0),
                 ("group128_quant", "quantize"): (49, 16), ("group128_asym", "quantize"): (57, 56)}
    base, extra = per_group[(method, phase)]
    return base + extra / group


def benchmark(job: tuple[str, str, int, dict[str, Any]]) -> list[dict[str, Any]]:
    """Measure runtime and peak RSS for one ``(method, phase, size)`` job; each method uses its own threshold."""
    method, phase, size, settings = job
    values = SyntheticGenerator.gaussian(settings["seed"], size)
    selector = build_all_strategies(settings["quantization"])[method]
    request = ThresholdRequest(values, settings["bits"], chunk_elements=settings["chunk"])
    # Per-tensor quantize is timed with the method's own threshold (MinMax: max|x|, ACIQ: Laplace solution).
    threshold = selector.select(request) if phase == "quantize" and selector.granularity == "per_tensor" else 0.0
    rows: list[dict[str, Any]] = []
    def operation() -> None:
        if phase == "select":
            selector.select(request)
        elif method == "group128_quant":
            quantize_groupwise_numpy(values, settings["bits"], selector.group_size)
        elif method == "group128_asym":
            quantize_groupwise_asym(values, settings["bits"], selector.group_size, ops=NUMPY_OPS)
        else:
            quantize_tensor(values, settings["bits"], threshold)
    for _ in range(settings.get("warmup", 0)):
        operation()
    baseline = host_peak_rss_bytes()
    for repeat in range(settings["repeats"]):
        start = perf_counter()
        operation()
        elapsed = perf_counter() - start
        rows.append(
            {
                "method": method,
                "phase": phase,
                "size": size,
                "repeat": repeat,
                "seconds": elapsed,
                "peak_rss_bytes": host_peak_rss_bytes(),
                "baseline_rss_bytes": baseline,
            }
        )
    if settings.get("trace_allocations"):
        import tracemalloc

        tracemalloc.start()
        try:
            operation()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        for row in rows:
            row["peak_traced_bytes"] = peak
    return rows


class ComplexityBenchmark:
    """Empirical runtime and memory scaling benchmark suite."""

    def __init__(self, config: Config) -> None:
        """Initialize benchmark parameters from ``config``."""
        self.config = config

    def run(self, sizes: Sequence[int] | None = None, folder=None) -> list[dict]:
        """Write scaling samples, medians and fitted slopes (default: ``analysis.complexity_sizes``)."""
        analysis = dict(self.config["analysis"])
        if sizes is not None:
            analysis["complexity_sizes"] = list(sizes)
        folder = folder or self.config.path("results") / "tv3"
        q = self.config["quantization"]
        settings = {
            "seed": self.config["seed"],
            "quantization": q,
            "bits": q["bits"][0],
            "chunk": q["chunk_elements"],
            "repeats": analysis["complexity_repeats"],
            "warmup": analysis["complexity_warmup"],
            "trace_allocations": True,
        }
        rng = np.random.default_rng(analysis["bootstrap_seed"])
        alpha = (1 - analysis["confidence"]) / 2
        summaries = []
        rows: list[dict[str, Any]] = []
        slopes: list[dict[str, Any]] = []
        for method in build_all_strategies(q):
            for phase in ("select", "quantize"):
                medians = []
                for size in analysis["complexity_sizes"]:
                    with ProcessPoolExecutor(max_workers=1) as pool:
                        samples = pool.submit(benchmark, (method, phase, size, settings)).result()
                    rows.extend(samples)
                    medians.append(
                        (
                            size,
                            float(np.median([r["seconds"] for r in samples])),
                            samples[-1]["peak_rss_bytes"],
                            samples[-1]["peak_traced_bytes"],
                        )
                    )
                    n, seconds, rss, traced = medians[-1]
                    summaries.append(dict(method=method, phase=phase, size=n,
                                          median_seconds=seconds, ns_per_element=1e9 * seconds / n,
                                          peak_rss_bytes=rss,
                                          baseline_rss_bytes=samples[-1]["baseline_rss_bytes"],
                                          peak_traced_bytes=traced,
                                          theory_bytes_per_weight=theoretical_bytes_per_weight(
                                              method, phase, q["group_size"])))
                times = {n: np.array([r["seconds"] for r in rows if (r["method"], r["phase"], r["size"]) == (method, phase, n)])
                         for n, *_ in medians}
                for minimum in (min(analysis["complexity_sizes"]), analysis["large_n_minimum"]):
                    subset = np.asarray([row for row in medians if row[0] >= minimum])
                    for index, metric in enumerate(("seconds", "peak_rss_bytes", "peak_traced_bytes"), start=1):
                        if np.any(subset[:, index] <= 0):
                            raise RuntimeError(f"Unavailable measurement: {metric}")
                        slope, r2 = log_log_slope(subset[:, 0], subset[:, index])
                        low = high = ""
                        if metric == "seconds":
                            # CI: resample the repeats of every size, refit on the bootstrap medians.
                            sizes = subset[:, 0].astype(int)
                            draws = [log_log_slope(sizes, [np.median(rng.choice(times[n], times[n].size)) for n in sizes])[0]
                                     for _ in range(analysis["slope_bootstrap_samples"])]
                            low, high = (float(v) for v in np.quantile(draws, [alpha, 1 - alpha]))
                        slopes.append(
                            {
                                "method": method,
                                "phase": phase,
                                "metric": metric,
                                "minimum": minimum,
                                "slope": slope,
                                "r2": r2,
                                "ci_low": low,
                                "ci_high": high,
                            }
                        )
        save_table(folder / "complexity_loglog.csv", rows)
        save_table(folder / "complexity_slopes.csv", slopes)
        save_table(folder / "complexity_summary.csv", summaries)
        save_table(folder / "memory_constant.csv", list(memory_constants(summaries)))
        save_table(folder / "cache_levels.csv", list(cache_crossings(cache_sizes(), summaries)))
        return summaries

    def __repr__(self) -> str:
        """Return a concise representation of the benchmark runner."""
        return f"ComplexityBenchmark(seed={self.config['seed']})"


def dequant_payloads(size: int, group_size: int, seed: int) -> dict[str, tuple]:
    """Stored payload and restore-to-FP32 operation for each storage format of ``size`` weights."""
    rng = np.random.default_rng(seed)
    scales = rng.uniform(0.01, 0.1, size // group_size).astype(np.float32)
    int4 = NUMPY_OPS.pack_int4(rng.integers(-7, 8, size, dtype=np.int8))
    int8 = rng.integers(-127, 128, size, dtype=np.int8)
    fp32 = rng.normal(size=size).astype(np.float32)
    fp16 = fp32.astype(np.float16)
    bf16 = (fp32.view(np.uint32) >> 16).astype(np.uint16)
    return {
        "int4_group": (int4.nbytes + scales.nbytes, lambda: (
            NUMPY_OPS.unpack_int4(int4, (size,)).reshape(-1, group_size).astype(np.float32) * scales[:, None])),
        "int8_group": (int8.nbytes + scales.nbytes, lambda: (
            int8.reshape(-1, group_size).astype(np.float32) * scales[:, None])),
        "float16": (fp16.nbytes, lambda: fp16.astype(np.float32)),
        "bfloat16": (bf16.nbytes, lambda: (bf16.astype(np.uint32) << 16).view(np.float32)),
    }


def dequant_benchmark(config: Config) -> tuple[list[dict], list[dict]]:
    """Time restoring each storage format to FP32 versus N, with throughput and log-log slopes."""
    analysis = config["analysis"]
    group_size = config["quantization"]["group_size"]
    rows: list[dict] = []
    for size in analysis["complexity_sizes"]:
        for name, (stored, operation) in dequant_payloads(size, group_size, config["seed"]).items():
            times = []
            for _ in range(analysis["complexity_repeats"]):
                start = perf_counter()
                operation()
                times.append(perf_counter() - start)
            seconds = float(np.median(times))
            rows.append(dict(format=name, size=size, stored_bytes=stored, median_seconds=seconds,
                             ns_per_element=1e9 * seconds / size,
                             bytes_per_second=(stored + 4 * size) / seconds))
    slopes = []
    for name in dict.fromkeys(row["format"] for row in rows):
        subset = [row for row in rows if row["format"] == name]
        for minimum in (min(analysis["complexity_sizes"]), analysis["large_n_minimum"]):
            chosen = [row for row in subset if row["size"] >= minimum]
            slope, r2 = log_log_slope([r["size"] for r in chosen], [r["median_seconds"] for r in chosen])
            slopes.append(dict(format=name, minimum=minimum, slope=slope, r2=r2))
    folder = config.path("results") / "tv3"
    save_table(folder / "dequant_cost.csv", rows)
    save_table(folder / "dequant_slopes.csv", slopes)
    return rows, slopes



def memory_constants(summaries: list[dict]):
    """Measured bytes per weight = slope of tracemalloc peak between the two largest N, next to theory."""
    for method, phase in dict.fromkeys((r["method"], r["phase"]) for r in summaries):
        rows = sorted((r for r in summaries if (r["method"], r["phase"]) == (method, phase)), key=lambda r: r["size"])
        (n1, b1), (n2, b2) = ((r["size"], r["peak_traced_bytes"]) for r in rows[-2:])
        measured = (b2 - b1) / (n2 - n1)
        theory = rows[-1]["theory_bytes_per_weight"]
        yield dict(method=method, phase=phase, theory_bytes_per_weight=theory, measured_bytes_per_weight=measured,
                   relative_gap=(measured - theory) / theory)


def cache_sizes() -> dict[str, int]:
    """L2/L3 cache bytes reported by the OS (Windows CIM or Linux sysfs); empty if unavailable."""
    import platform
    import subprocess
    from pathlib import Path

    sizes: dict[str, int] = {}
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor | Select-Object -First 1 | "
                                  "ForEach-Object { \"$($_.L2CacheSize) $($_.L3CacheSize)\" })"],
                                 capture_output=True, text=True, timeout=60).stdout.split()
            sizes = {"L2": int(out[0]) * 1024, "L3": int(out[1]) * 1024}
        else:
            for index in Path("/sys/devices/system/cpu/cpu0/cache").glob("index*"):
                level = (index / "level").read_text().strip()
                if level in ("2", "3"):
                    text = (index / "size").read_text().strip().upper()
                    sizes[f"L{level}"] = int(text.rstrip("K")) * 1024 if text.endswith("K") else int(text)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {}
    return sizes


def cache_crossings(sizes: dict[str, int], summaries: list[dict]):
    """N at which the working set (input 8 B + c bytes per weight) outgrows each cache level."""
    for method, phase in dict.fromkeys((r["method"], r["phase"]) for r in summaries):
        c = next(r["theory_bytes_per_weight"] for r in summaries if (r["method"], r["phase"]) == (method, phase))
        for level, size in sizes.items():
            yield dict(method=method, phase=phase, level=level, cache_bytes=size,
                       working_bytes_per_weight=8 + c, crossing_n=size / (8 + c))


def matmul_payloads(out_features: int, in_features: int, group_size: int, seed: int) -> dict[str, tuple]:
    """Stored weight of one projection per format and the operation turning it into ``W @ X``."""
    rng = np.random.default_rng(seed)
    size = out_features * in_features
    weight = (rng.standard_normal(size) * 0.02).astype(np.float32)
    scales = (np.abs(weight).reshape(-1, group_size).max(axis=1) / 7).astype(np.float32)
    int4 = NUMPY_OPS.pack_int4(np.clip(np.rint(weight.reshape(-1, group_size) / scales[:, None]), -7, 7).astype(np.int8))
    scales8 = (np.abs(weight).reshape(-1, group_size).max(axis=1) / 127).astype(np.float32)
    int8 = np.rint(weight.reshape(-1, group_size) / scales8[:, None]).astype(np.int8)
    fp16 = weight.astype(np.float16)
    bf16 = (weight.view(np.uint32) >> 16).astype(np.uint16)
    shape = (out_features, in_features)
    rows_per_block = max(1, 256 * 1024 // in_features)  # dequantize ~1 MiB of FP32 at a time

    def int4_blockwise(x: np.ndarray) -> np.ndarray:
        out = np.empty((out_features, x.shape[1]), dtype=np.float32)
        per_row = in_features // group_size
        for start in range(0, out_features, rows_per_block):
            stop = min(start + rows_per_block, out_features)
            codes = NUMPY_OPS.unpack_int4(int4[start * in_features // 2: stop * in_features // 2],
                                          ((stop - start) * in_features,))
            block = (codes.reshape(-1, group_size).astype(np.float32)
                     * scales[start * per_row: stop * per_row, None]).reshape(stop - start, in_features)
            out[start:stop] = block @ x
        return out

    return {
        "float32": (weight.nbytes, lambda x: weight.reshape(shape) @ x),
        "float16_native": (fp16.nbytes, lambda x: fp16.reshape(shape) @ x.astype(np.float16)),
        "float16": (fp16.nbytes, lambda x: fp16.astype(np.float32).reshape(shape) @ x),
        "bfloat16": (bf16.nbytes, lambda x: (bf16.astype(np.uint32) << 16).view(np.float32).reshape(shape) @ x),
        "int8_group": (int8.nbytes + scales8.nbytes,
                       lambda x: (int8.astype(np.float32) * scales8[:, None]).reshape(shape) @ x),
        "int4_group": (int4.nbytes + scales.nbytes, lambda x: (
            NUMPY_OPS.unpack_int4(int4, (size,)).reshape(-1, group_size).astype(np.float32) * scales[:, None]
        ).reshape(shape) @ x),
        "int4_group_blockwise": (int4.nbytes + scales.nbytes, int4_blockwise),
    }


def matmul_benchmark(config: Config) -> list[dict]:
    """CPU cost of one projection ``W @ X`` per storage format (decode inside the timed region)."""
    analysis = config["analysis"]
    group_size = config["quantization"]["group_size"]
    rows = []
    for out_features, in_features in analysis["matmul_shapes"]:
        x = np.random.default_rng(config["seed"]).standard_normal((in_features, analysis["matmul_tokens"])).astype(np.float32)
        payloads = matmul_payloads(out_features, in_features, group_size, config["seed"])
        reference = payloads["float32"][1](x)
        for name, (stored, operation) in payloads.items():
            operation(x)  # warmup
            times = []
            for _ in range(analysis["complexity_repeats"]):
                start = perf_counter()
                result = operation(x)
                times.append(perf_counter() - start)
            error = float(np.linalg.norm(result.astype(np.float64) - reference) / np.linalg.norm(reference))
            rows.append(dict(format=name, out_features=out_features, in_features=in_features,
                             tokens=analysis["matmul_tokens"], stored_bytes=stored,
                             median_seconds=float(np.median(times)), relative_output_error=error))
    for row in rows:
        base = next(r for r in rows if (r["format"], r["out_features"], r["in_features"]) ==
                    ("float32", row["out_features"], row["in_features"]))
        row["time_over_float32"] = row["median_seconds"] / base["median_seconds"]
    save_table(config.path("results") / "tv3" / "matmul_cost.csv", rows)
    return rows
