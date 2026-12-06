"""Array backend protocol and NumPy/PyTorch float64 implementations."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np


@dataclass(frozen=True, slots=True)
class TensorStats:
    """Summary statistics characterizing tensor scale and tail heaviness.

    Attributes:
        n: Total number of scalar elements.
        mean_abs: Mean absolute value ``E[|x|]`` (Laplace scale estimate ``b``).
        max_abs: Maximum absolute value ``max |x|``.
        std: Standard deviation ``sqrt(E[(x - mean)^2])``.
        kurtosis: Excess kurtosis ``E[((x - mean)/std)^4] - 3`` (0 for Gaussian).
        outlier_ratio: Ratio ``max_abs / std`` (0 when ``std == 0``).
    """

    n: int
    mean_abs: float
    max_abs: float
    std: float
    kurtosis: float
    outlier_ratio: float


@runtime_checkable
class ArrayOps(Protocol):
    """Backend-neutral protocol for float64 numerical quantization primitives."""

    name: str

    def stats(self, values: Any) -> TensorStats:
        """Compute float64 scale, standard deviation, and excess kurtosis."""
        ...

    def clip_round_int8(
        self,
        values_f64: Any,
        threshold: float,
        qmax: int,
        bias: float = 0.0,
    ) -> tuple[Any, Any, float]:
        """Clip to ``[-threshold, threshold]``, scale, and round to int8 codes."""
        ...

    def dequantize_codes(self, codes: Any, scale: float) -> Any:
        """Map integer codes back to float64 reconstructed values."""
        ...

    def abs_quantiles(self, values: Any, probs: Sequence[float]) -> tuple[float, ...]:
        """Compute quantiles of ``|values|`` at probabilities ``probs``."""
        ...

    def abs_histogram(
        self,
        values: Any,
        bins: int,
        chunk_elements: int = 1_048_576,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute histogram counts and bin edges of ``|values|`` on ``[0, max|x|]``."""
        ...

    def chunk_error_sums(
        self,
        original: Any,
        clipped: Any,
        restored: Any,
        threshold: float,
    ) -> tuple[int, float, float, float, float, int]:
        """Return ``(n, sum_clip, sum_round, sum_cross, sum_total, clipped_count)``."""
        ...

    def pack_int4(self, codes: Any) -> Any:
        """Pack signed INT4 codes in ``[-7, 7]`` into ``uint8`` bytes (2 per byte)."""
        ...

    def unpack_int4(self, packed: Any, shape: tuple[int, ...]) -> Any:
        """Unpack ``uint8`` packed INT4 bytes back to ``int8`` codes of ``shape``."""
        ...


class NumpyOps:
    """Pure NumPy float64 implementation of ``ArrayOps`` for CPU execution."""

    name: str = "numpy"

    def stats(self, values: Any) -> TensorStats:
        """Compute float64 summary statistics for a NumPy array.

        Args:
            values: Input array-like numeric data.

        Returns:
            ``TensorStats`` with float64 moments and outlier ratio.
        """
        arr = np.asarray(values, dtype=np.float64).ravel()
        n = int(arr.size)
        if n == 0:
            return TensorStats(0, 0.0, 0.0, 0.0, 0.0, 0.0)
        abs_arr = np.abs(arr)
        mean_abs = float(np.mean(abs_arr))
        max_abs = float(np.max(abs_arr))
        mean = float(np.mean(arr))
        centered = arr - mean
        var = float(np.mean(centered * centered))
        std = math.sqrt(var) if var > 0.0 else 0.0
        if std > 0.0:
            z = centered / std
            kurtosis = float(np.mean(z * z * z * z) - 3.0)
            outlier_ratio = max_abs / std
        else:
            kurtosis = 0.0
            outlier_ratio = 0.0
        return TensorStats(n, mean_abs, max_abs, std, kurtosis, outlier_ratio)

    def clip_round_int8(
        self,
        values_f64: Any,
        threshold: float,
        qmax: int,
        bias: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Clip values to ``[-threshold, threshold]`` and round-to-nearest-even.

        Args:
            values_f64: Float64 input array.
            threshold: Positive clipping threshold ``c``.
            qmax: Maximum integer code ``2^(b-1) - 1``.
            bias: Optional additive pre-rounding bias (0 for unbiased quantizer).

        Returns:
            Tuple ``(clipped_f64, codes_int8, scale)``.
        """
        arr = np.asarray(values_f64, dtype=np.float64)
        c = float(threshold)
        if c <= 0.0:
            zeros_f64 = np.zeros_like(arr, dtype=np.float64)
            zeros_i8 = np.zeros_like(arr, dtype=np.int8)
            return zeros_f64, zeros_i8, 1.0
        scale = c / float(qmax)
        clipped = np.clip(arr, -c, c)
        shifted = clipped + float(bias)
        codes = np.clip(np.rint(shifted / scale), -qmax, qmax).astype(np.int8)
        return clipped, codes, scale

    def dequantize_codes(self, codes: Any, scale: float) -> np.ndarray:
        """Reconstruct float64 values from symmetric integer codes.

        Args:
            codes: Signed integer codes.
            scale: Step size ``c / qmax``.

        Returns:
            Float64 reconstructed array.
        """
        return np.asarray(codes, dtype=np.float64) * float(scale)

    def abs_quantiles(self, values: Any, probs: Sequence[float]) -> tuple[float, ...]:
        """Compute linear-interpolated quantiles of ``|values|``.

        Args:
            values: Numeric array.
            probs: Sequence of probabilities in ``[0, 1]``.

        Returns:
            Tuple of float64 quantile thresholds.
        """
        abs_arr = np.abs(np.asarray(values, dtype=np.float64).ravel())
        if abs_arr.size == 0:
            return tuple(0.0 for _ in probs)
        qs = np.quantile(abs_arr, list(probs), method="linear")
        return tuple(float(v) for v in np.atleast_1d(qs))

    def abs_histogram(
        self,
        values: Any,
        bins: int,
        chunk_elements: int = 1_048_576,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Accumulate a float64 histogram of ``|values|`` over ``[0, max|x|]``.

        Args:
            values: Numeric array.
            bins: Number of uniform histogram bins.
            chunk_elements: Maximum elements processed per chunk.

        Returns:
            Tuple ``(counts_f64, bin_edges_f64)``.
        """
        arr = np.asarray(values, dtype=np.float64).ravel()
        if arr.size == 0:
            return np.zeros(bins, dtype=np.float64), np.linspace(0.0, 1.0, bins + 1)
        max_abs = float(np.max(np.abs(arr)))
        if max_abs <= 0.0:
            counts = np.zeros(bins, dtype=np.float64)
            counts[0] = float(arr.size)
            return counts, np.linspace(0.0, 1.0, bins + 1)
        edges = np.linspace(0.0, max_abs, bins + 1, dtype=np.float64)
        counts = np.zeros(bins, dtype=np.float64)
        for start in range(0, arr.size, chunk_elements):
            chunk = np.abs(arr[start : start + chunk_elements])
            h, _ = np.histogram(chunk, bins=edges)
            counts += h.astype(np.float64)
        return counts, edges

    def chunk_error_sums(
        self,
        original: Any,
        clipped: Any,
        restored: Any,
        threshold: float,
    ) -> tuple[int, float, float, float, float, int]:
        """Compute exact float64 squared-error sums for orthogonal decomposition.

        Invariant:
            ``sum_total == sum_clip + sum_round + sum_cross`` up to ``eps_mach``.

        Args:
            original: Original float64 tensor.
            clipped: Clipped float64 tensor ``clip(x, -c, c)``.
            restored: Reconstructed float64 tensor ``Q(x)``.
            threshold: Clipping threshold ``c``.

        Returns:
            Tuple ``(n, sum_clip, sum_round, sum_cross, sum_total, clipped_count)``.
        """
        orig = np.asarray(original, dtype=np.float64)
        clip = np.asarray(clipped, dtype=np.float64)
        rest = np.asarray(restored, dtype=np.float64)
        e_clip = orig - clip
        e_round = clip - rest
        e_total = orig - rest
        sum_clip = float(np.sum(e_clip * e_clip, dtype=np.float64))
        sum_round = float(np.sum(e_round * e_round, dtype=np.float64))
        sum_cross = float(2.0 * np.sum(e_clip * e_round, dtype=np.float64))
        sum_total = float(np.sum(e_total * e_total, dtype=np.float64))
        clipped_count = int(np.count_nonzero(np.abs(orig) > float(threshold)))
        return int(orig.size), sum_clip, sum_round, sum_cross, sum_total, clipped_count

    def pack_int4(self, codes: Any) -> np.ndarray:
        """Pack signed INT4 codes in ``[-7, 7]`` into ``uint8`` bytes (2 codes/byte).

        Args:
            codes: Integer array with values in ``[-7, 7]``.

        Returns:
            1D ``uint8`` array of length ``ceil(n / 2)``.
        """
        flat = np.asarray(codes, dtype=np.int8).ravel()
        if np.any((flat < -7) | (flat > 7)):
            raise ValueError("INT4 codes must lie in [-7, 7].")
        if flat.size % 2 == 1:
            flat = np.concatenate([flat, np.zeros(1, dtype=np.int8)])
        unsigned = (flat.astype(np.int16) + 8).astype(np.uint8)
        lo = unsigned[0::2] & np.uint8(0x0F)
        hi = (unsigned[1::2] & np.uint8(0x0F)) << np.uint8(4)
        return (lo | hi).astype(np.uint8)

    def unpack_int4(self, packed: Any, shape: tuple[int, ...]) -> np.ndarray:
        """Unpack ``uint8`` INT4 payload back to signed ``int8`` codes of ``shape``.

        Args:
            packed: 1D ``uint8`` array produced by ``pack_int4``.
            shape: Target tensor shape.

        Returns:
            Signed ``int8`` array of shape ``shape`` with values in ``[-7, 7]``.
        """
        raw = np.asarray(packed, dtype=np.uint8).ravel()
        n = int(math.prod(shape))
        out = np.empty(raw.size * 2, dtype=np.int8)
        out[0::2] = (raw & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
        out[1::2] = ((raw >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
        return out[:n].reshape(shape)


class TorchOps:
    """PyTorch float64 implementation of ``ArrayOps`` for GPU/A100 execution."""

    name: str = "torch"

    def stats(self, values: Any) -> TensorStats:
        """Compute float64 summary statistics for a PyTorch tensor.

        Args:
            values: Input ``torch.Tensor``.

        Returns:
            ``TensorStats`` with float64 moments and outlier ratio.
        """
        import torch

        t = values.detach().to(dtype=torch.float64).reshape(-1)
        n = int(t.numel())
        if n == 0:
            return TensorStats(0, 0.0, 0.0, 0.0, 0.0, 0.0)
        abs_t = torch.abs(t)
        mean_abs = float(abs_t.mean().item())
        max_abs = float(abs_t.max().item())
        centered = t - t.mean()
        var = float((centered * centered).mean().item())
        std = math.sqrt(var) if var > 0.0 else 0.0
        if std > 0.0:
            z = centered / std
            kurtosis = float((z * z * z * z).mean().item() - 3.0)
            outlier_ratio = max_abs / std
        else:
            kurtosis = 0.0
            outlier_ratio = 0.0
        return TensorStats(n, mean_abs, max_abs, std, kurtosis, outlier_ratio)

    def clip_round_int8(
        self,
        values_f64: Any,
        threshold: float,
        qmax: int,
        bias: float = 0.0,
    ) -> tuple[Any, Any, float]:
        """Clip a PyTorch tensor to ``[-threshold, threshold]`` and round-to-even.

        Args:
            values_f64: Float64 ``torch.Tensor``.
            threshold: Positive clipping threshold ``c``.
            qmax: Maximum integer code ``2^(b-1) - 1``.
            bias: Optional additive pre-rounding bias.

        Returns:
            Tuple ``(clipped_f64, codes_int8, scale)``.
        """
        import torch

        t = values_f64.to(dtype=torch.float64)
        c = float(threshold)
        if c <= 0.0:
            return torch.zeros_like(t), torch.zeros_like(t, dtype=torch.int8), 1.0
        scale = c / float(qmax)
        clipped = torch.clamp(t, -c, c)
        shifted = clipped + float(bias)
        codes = torch.clamp(torch.round(shifted / scale), -qmax, qmax).to(torch.int8)
        return clipped, codes, scale

    def dequantize_codes(self, codes: Any, scale: float) -> Any:
        """Reconstruct float64 PyTorch tensor from signed integer codes.

        Args:
            codes: Signed integer ``torch.Tensor``.
            scale: Step size ``c / qmax``.

        Returns:
            Float64 reconstructed ``torch.Tensor``.
        """
        import torch

        return codes.to(dtype=torch.float64) * float(scale)

    def abs_quantiles(self, values: Any, probs: Sequence[float]) -> tuple[float, ...]:
        """Compute exact linear-interpolated quantiles of ``|values|`` in PyTorch.

        Args:
            values: Input ``torch.Tensor``.
            probs: Sequence of probabilities in ``[0, 1]``.

        Returns:
            Tuple of float64 quantile thresholds.
        """
        import torch

        abs_t = torch.abs(values.detach().to(dtype=torch.float64).reshape(-1))
        n = int(abs_t.numel())
        if n == 0:
            return tuple(0.0 for _ in probs)
        sorted_t, _ = torch.sort(abs_t)
        results: list[float] = []
        for p in probs:
            pos = float(p) * (n - 1)
            lo = int(math.floor(pos))
            hi = int(math.ceil(pos))
            frac = pos - lo
            val = float(sorted_t[lo].item()) * (1.0 - frac) + float(sorted_t[hi].item()) * frac
            results.append(val)
        return tuple(results)

    def abs_histogram(
        self,
        values: Any,
        bins: int,
        chunk_elements: int = 1_048_576,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Accumulate a float64 histogram of ``|values|`` on CPU/GPU without OOM.

        Args:
            values: Input ``torch.Tensor``.
            bins: Number of uniform bins.
            chunk_elements: Chunk size for streaming accumulation.

        Returns:
            Tuple ``(counts_f64, bin_edges_f64)`` as NumPy float64 arrays.
        """
        import torch

        flat = values.detach().to(dtype=torch.float64).reshape(-1)
        n = int(flat.numel())
        if n == 0:
            return np.zeros(bins, dtype=np.float64), np.linspace(0.0, 1.0, bins + 1)
        max_abs = float(torch.abs(flat).max().item())
        if max_abs <= 0.0:
            counts = np.zeros(bins, dtype=np.float64)
            counts[0] = float(n)
            return counts, np.linspace(0.0, 1.0, bins + 1)
        edges = np.linspace(0.0, max_abs, bins + 1, dtype=np.float64)
        counts = np.zeros(bins, dtype=np.float64)
        scale = bins / max_abs
        for start in range(0, n, chunk_elements):
            chunk = torch.abs(flat[start : start + chunk_elements])
            idx = torch.clamp((chunk * scale).to(torch.int64), 0, bins - 1)
            bc = torch.bincount(idx, minlength=bins).cpu().numpy().astype(np.float64)
            counts += bc
        return counts, edges

    def chunk_error_sums(
        self,
        original: Any,
        clipped: Any,
        restored: Any,
        threshold: float,
    ) -> tuple[int, float, float, float, float, int]:
        """Compute exact float64 squared-error sums on a PyTorch tensor.

        Args:
            original: Original float64 ``torch.Tensor``.
            clipped: Clipped float64 ``torch.Tensor``.
            restored: Reconstructed float64 ``torch.Tensor``.
            threshold: Clipping threshold ``c``.

        Returns:
            Tuple ``(n, sum_clip, sum_round, sum_cross, sum_total, clipped_count)``.
        """
        import torch

        orig = original.to(dtype=torch.float64)
        clip = clipped.to(dtype=torch.float64)
        rest = restored.to(dtype=torch.float64)
        e_clip = orig - clip
        e_round = clip - rest
        e_total = orig - rest
        sum_clip = float((e_clip * e_clip).sum().item())
        sum_round = float((e_round * e_round).sum().item())
        sum_cross = float((2.0 * (e_clip * e_round).sum()).item())
        sum_total = float((e_total * e_total).sum().item())
        clipped_count = int((torch.abs(orig) > float(threshold)).sum().item())
        return int(orig.numel()), sum_clip, sum_round, sum_cross, sum_total, clipped_count

    def pack_int4(self, codes: Any) -> Any:
        """Pack signed INT4 PyTorch codes in ``[-7, 7]`` into ``uint8`` bytes on-device.

        Args:
            codes: Integer ``torch.Tensor`` with values in ``[-7, 7]``.

        Returns:
            1D ``torch.uint8`` tensor on the same device as ``codes``.
        """
        import torch

        flat = codes.detach().to(dtype=torch.int8).reshape(-1)
        if flat.numel() % 2 == 1:
            pad = torch.zeros(1, dtype=torch.int8, device=flat.device)
            flat = torch.cat([flat, pad], dim=0)
        unsigned = (flat.to(dtype=torch.int16) + 8).to(dtype=torch.uint8)
        lo = unsigned[0::2] & 0x0F
        hi = (unsigned[1::2] & 0x0F) << 4
        return (lo | hi).to(dtype=torch.uint8)

    def unpack_int4(self, packed: Any, shape: tuple[int, ...]) -> Any:
        """Unpack ``uint8`` INT4 PyTorch tensor back to ``int8`` codes on-device.

        Args:
            packed: 1D ``torch.uint8`` tensor.
            shape: Target tensor shape.

        Returns:
            Signed ``torch.int8`` tensor of shape ``shape``.
        """
        import torch

        raw = packed.detach().to(dtype=torch.uint8).reshape(-1)
        n = int(math.prod(shape))
        out = torch.empty(raw.numel() * 2, dtype=torch.int8, device=raw.device)
        out[0::2] = (raw & 0x0F).to(dtype=torch.int8) - 8
        out[1::2] = ((raw >> 4) & 0x0F).to(dtype=torch.int8) - 8
        return out[:n].reshape(shape)


NUMPY_OPS = NumpyOps()
TORCH_OPS = TorchOps()


def is_torch_tensor(value: Any) -> bool:
    """Return ``True`` if ``value`` is a PyTorch tensor without importing torch eagerly.

    Args:
        value: Arbitrary object to test.

    Returns:
        ``True`` if the object's module hierarchy originates from ``torch``.
    """
    return type(value).__module__.startswith("torch")


def ops_for(value: Any) -> ArrayOps:
    """Select the matching ``ArrayOps`` backend for an array or tensor.

    Args:
        value: NumPy array or PyTorch tensor.

    Returns:
        ``TORCH_OPS`` for PyTorch tensors, otherwise ``NUMPY_OPS``.
    """
    if is_torch_tensor(value):
        return TORCH_OPS
    return NUMPY_OPS
