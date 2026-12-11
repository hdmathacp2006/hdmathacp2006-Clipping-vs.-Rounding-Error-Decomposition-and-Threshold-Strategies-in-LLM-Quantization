"""Array backend protocol and NumPy/PyTorch float64 implementations."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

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

    def abs_moments(self, values: Any) -> tuple[float, float]:
        """Return ``(mean |x|, max |x|)`` in one pass over ``|x|``: all a per-tensor threshold needs."""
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

    def group_max_abs_mean(self, values: Any, group_size: int) -> float:
        """Return the mean group ``max |x_g|`` across blocks of ``group_size``."""
        ...

    def group_half_range_mean(self, values: Any, group_size: int) -> float:
        """Return the mean group half-range ``E_g[(max(0, max(x_g)) - min(0, min(x_g))) / 2]``."""
        ...

    def quantize_groupwise_sym(
        self,
        values: Any,
        bits: int,
        group_size: int,
        *,
        percentile: float = 1.0,
        thresholds: Any | None = None,
    ) -> tuple[Any, Any, Any, float, float, tuple[int, float, float, float, float, int]]:
        """Quantize contiguous groups symmetrically and return raw arrays + error sums."""
        ...

    def quantize_groupwise_asym(
        self,
        values: Any,
        bits: int,
        group_size: int,
        *,
        percentile: float = 1.0,
    ) -> tuple[Any, Any, Any, Any, float, float, tuple[int, float, float, float, float, int]]:
        """Quantize contiguous groups asymmetrically and return raw arrays + error sums."""
        ...


class NumpyOps:
    """Pure NumPy float64 implementation of ``ArrayOps`` for CPU execution."""

    name: str = "numpy"

    def abs_moments(self, values: Any) -> tuple[float, float]:
        """Return ``(mean |x|, max |x|)``; one float64 temporary of size N."""
        abs_arr = np.abs(np.asarray(values, dtype=np.float64))
        return (float(abs_arr.mean()), float(abs_arr.max())) if abs_arr.size else (0.0, 0.0)

    def stats(self, values: Any) -> TensorStats:
        """Compute float64 summary statistics for a NumPy array."""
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
        """Clip values to ``[-threshold, threshold]`` and round-to-nearest-even."""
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
        """Reconstruct float64 values from symmetric integer codes."""
        return np.asarray(codes, dtype=np.float64) * float(scale)

    def abs_histogram(
        self,
        values: Any,
        bins: int,
        chunk_elements: int = 1_048_576,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Accumulate a float64 histogram of ``|values|`` over ``[0, max|x|]``."""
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
        """Compute exact float64 squared-error sums for orthogonal decomposition."""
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

    def _group_error_sums(
        self, flat: np.ndarray, clipped_flat: np.ndarray, restored_flat: np.ndarray
    ) -> tuple[int, float, float, float, float, int]:
        clipping = flat - clipped_flat
        rounding = clipped_flat - restored_flat
        total = flat - restored_flat
        return (
            int(flat.size),
            float(np.sum(clipping**2)),
            float(np.sum(rounding**2)),
            float(2.0 * np.sum(clipping * rounding)),
            float(np.sum(total**2)),
            int(np.count_nonzero(flat != clipped_flat)),
        )

    def pack_int4(self, codes: Any) -> np.ndarray:
        """Pack signed INT4 codes in ``[-7, 7]`` into ``uint8`` bytes (2 codes/byte)."""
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
        """Unpack ``uint8`` INT4 payload back to signed ``int8`` codes of ``shape``."""
        raw = np.asarray(packed, dtype=np.uint8).ravel()
        n = int(math.prod(shape))
        out = np.empty(raw.size * 2, dtype=np.int8)
        out[0::2] = (raw & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
        out[1::2] = ((raw >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
        return out[:n].reshape(shape)

    def group_max_abs_mean(self, values: Any, group_size: int) -> float:
        """Return the mean group ``max |x_g|`` across blocks of ``group_size``."""
        flat = np.asarray(values, dtype=np.float64).ravel()
        if not flat.size:
            return 0.0
        groups = np.pad(flat, (0, -flat.size % group_size)).reshape(-1, group_size)
        return float(np.max(np.abs(groups), axis=1).mean())

    def group_half_range_mean(self, values: Any, group_size: int) -> float:
        """Return the mean group half-range ``E_g[(max(0, max(x_g)) - min(0, min(x_g))) / 2]``."""
        flat = np.asarray(values, dtype=np.float64).ravel()
        count = flat.size
        if not count:
            return 0.0
        groups = np.pad(flat, (0, -count % group_size)).reshape(-1, group_size)
        x_min = np.min(groups, axis=1)
        x_max = np.max(groups, axis=1)
        rem = count % group_size
        if rem:
            x_min[-1] = np.min(groups[-1, :rem])
            x_max[-1] = np.max(groups[-1, :rem])
        return float(np.mean(0.5 * (np.maximum(x_max, 0) - np.minimum(x_min, 0))))

    def quantize_groupwise_sym(
        self,
        values: Any,
        bits: int,
        group_size: int,
        *,
        percentile: float = 1.0,
        thresholds: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, tuple[int, float, float, float, float, int]]:
        """Quantize consecutive groups symmetrically; exclude final-group padding."""
        if not 0 < percentile <= 1:
            raise ValueError("Group percentile must be in (0, 1]")
        qmax = (1 << (bits - 1)) - 1
        original = np.asarray(values, dtype=np.float64)
        flat = original.ravel()
        count = flat.size
        if count == 0:
            codes = original.astype(np.int8)
            return codes, original, flat, 0.0, 1.0, (0, 0.0, 0.0, 0.0, 0.0, 0)

        groups = np.pad(flat, (0, -count % group_size)).reshape(-1, group_size)
        if thresholds is not None:
            thresh_arr = np.asarray(thresholds, dtype=np.float64).ravel()
            if thresh_arr.size != groups.shape[0]:
                raise ValueError(
                    f"Expected {groups.shape[0]} group thresholds, got {thresh_arr.size}."
                )
            clipped = np.clip(groups, -thresh_arr[:, None], thresh_arr[:, None])
        elif percentile == 1:
            thresh_arr = np.max(np.abs(groups), axis=1)
            clipped = groups
        else:
            thresh_arr = np.quantile(np.abs(groups), percentile, axis=1)
            remainder = count % group_size
            if remainder:
                thresh_arr[-1] = np.quantile(np.abs(groups[-1, :remainder]), percentile)
            clipped = np.clip(groups, -thresh_arr[:, None], thresh_arr[:, None])

        scales = np.where(thresh_arr > 0.0, thresh_arr / qmax, 1.0)
        group_codes = np.clip(np.rint(clipped / scales[:, None]), -qmax, qmax).astype(np.int8)
        codes = group_codes.ravel()[:count].reshape(original.shape)
        restored = (group_codes * scales[:, None]).ravel()[:count].reshape(original.shape)
        clipped_values = clipped.ravel()[:count]
        sums = self._group_error_sums(flat, clipped_values, restored.ravel())
        return codes, restored, scales, float(thresh_arr.mean()), float(scales.mean()), sums

    def quantize_groupwise_asym(
        self,
        values: Any,
        bits: int,
        group_size: int,
        *,
        percentile: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, tuple[int, float, float, float, float, int]]:
        """Quantize contiguous groups asymmetrically on ``[0, 2^b - 1]`` with integer zero-point."""
        if bits not in (4, 8):
            raise ValueError(f"Unsupported bit-width {bits}; expected 4 or 8.")
        if not 0.0 <= percentile <= 1.0:
            raise ValueError("Percentile must be in [0, 1]")
        u_max = float((1 << bits) - 1)
        original = np.asarray(values, dtype=np.float64)
        flat = original.ravel()
        count = flat.size
        if count == 0:
            codes = original.astype(np.uint8)
            return codes, original, flat, codes, 0.0, 1.0, (0, 0.0, 0.0, 0.0, 0.0, 0)

        groups = np.pad(flat, (0, -count % group_size)).reshape(-1, group_size)
        x_min, x_max = groups.min(axis=1), groups.max(axis=1)
        remainder = count % group_size
        if remainder:
            tail = groups[-1, :remainder]
            x_min[-1], x_max[-1] = tail.min(), tail.max()
        if percentile < 1.0:
            tail_mass = (1.0 - percentile) / 2.0
            probabilities = [tail_mass, 1.0 - tail_mass]
            x_min, x_max = np.quantile(groups, probabilities, axis=1)
            if remainder:
                x_min[-1], x_max[-1] = np.quantile(tail, probabilities)

        x_min = np.minimum(x_min, 0.0)
        x_max = np.maximum(x_max, 0.0)
        span = x_max - x_min
        scales = np.where(span > 0.0, span / u_max, 1.0)
        zero_points = np.clip(np.rint(-x_min / scales), 0.0, u_max)
        zp_u8 = zero_points.astype(np.uint8)

        q_low = -zero_points[:, None] * scales[:, None]
        q_high = (u_max - zero_points[:, None]) * scales[:, None]
        clipped_groups = np.clip(groups, q_low, q_high)
        group_codes = np.clip(
            np.rint(clipped_groups / scales[:, None] + zero_points[:, None]), 0.0, u_max
        ).astype(np.uint8)
        codes = group_codes.ravel()[:count].reshape(original.shape)
        restored_groups = (group_codes.astype(np.float64) - zero_points[:, None]) * scales[:, None]
        restored = restored_groups.ravel()[:count].reshape(original.shape)

        clipped_flat = clipped_groups.ravel()[:count]
        sums = self._group_error_sums(flat, clipped_flat, restored.ravel())
        return (
            codes,
            restored,
            scales,
            zp_u8,
            float(np.mean(0.5 * span)),
            float(np.mean(scales)),
            sums,
        )


class TorchOps:
    """PyTorch float64 implementation of ``ArrayOps`` for GPU/A100 execution."""

    name: str = "torch"

    def abs_moments(self, values: Any) -> tuple[float, float]:
        """Return ``(mean |x|, max |x|)`` in float64."""
        import torch

        abs_t = torch.abs(values.detach().to(dtype=torch.float64))
        return (float(abs_t.mean().item()), float(abs_t.max().item())) if abs_t.numel() else (0.0, 0.0)

    def stats(self, values: Any) -> TensorStats:
        """Compute float64 summary statistics for a PyTorch tensor."""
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
        """Clip a PyTorch tensor to ``[-threshold, threshold]`` and round-to-even."""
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
        """Reconstruct float64 PyTorch tensor from signed integer codes."""
        import torch

        return codes.to(dtype=torch.float64) * float(scale)

    def abs_histogram(
        self,
        values: Any,
        bins: int,
        chunk_elements: int = 1_048_576,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Accumulate a float64 histogram of ``|values|`` on CPU/GPU without OOM."""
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
        """Compute exact float64 squared-error sums on a PyTorch tensor."""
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

    def _group_error_sums(
        self, flat: Any, clipped_flat: Any, restored_flat: Any
    ) -> tuple[int, float, float, float, float, int]:
        clipping = flat - clipped_flat
        rounding = clipped_flat - restored_flat
        total = flat - restored_flat
        return (
            int(flat.numel()),
            float(clipping.square().sum().item()),
            float(rounding.square().sum().item()),
            float((2.0 * (clipping * rounding)).sum().item()),
            float(total.square().sum().item()),
            int((flat != clipped_flat).sum().item()),
        )

    def pack_int4(self, codes: Any) -> Any:
        """Pack signed INT4 PyTorch codes in ``[-7, 7]`` into ``uint8`` bytes on-device."""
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
        """Unpack ``uint8`` INT4 PyTorch tensor back to ``int8`` codes on-device."""
        import torch

        raw = packed.detach().to(dtype=torch.uint8).reshape(-1)
        n = int(math.prod(shape))
        out = torch.empty(raw.numel() * 2, dtype=torch.int8, device=raw.device)
        out[0::2] = (raw & 0x0F).to(dtype=torch.int8) - 8
        out[1::2] = ((raw >> 4) & 0x0F).to(dtype=torch.int8) - 8
        return out[:n].reshape(shape)

    def group_max_abs_mean(self, values: Any, group_size: int) -> float:
        """Return the mean group ``max |x_g|`` across blocks of ``group_size``."""
        import torch
        from torch.nn.functional import pad

        flat = values.detach().to(dtype=torch.float64).reshape(-1)
        if flat.numel() == 0:
            return 0.0
        groups = pad(flat, (0, -flat.numel() % group_size)).reshape(-1, group_size)
        return float(groups.abs().amax(dim=1).mean().item())

    def group_half_range_mean(self, values: Any, group_size: int) -> float:
        """Return the mean group half-range ``E_g[(max(0, max(x_g)) - min(0, min(x_g))) / 2]``."""
        import torch
        from torch.nn.functional import pad

        flat = values.detach().to(dtype=torch.float64).reshape(-1)
        count = flat.numel()
        if count == 0:
            return 0.0
        groups = pad(flat, (0, -count % group_size)).reshape(-1, group_size)
        x_min = groups.amin(dim=1)
        x_max = groups.amax(dim=1)
        rem = count % group_size
        if rem:
            x_min[-1] = groups[-1, :rem].amin()
            x_max[-1] = groups[-1, :rem].amax()
        return float((0.5 * (x_max.clamp_min(0) - x_min.clamp_max(0))).mean().item())

    def quantize_groupwise_sym(
        self,
        values: Any,
        bits: int,
        group_size: int,
        *,
        percentile: float = 1.0,
        thresholds: Any | None = None,
    ) -> tuple[Any, Any, Any, float, float, tuple[int, float, float, float, float, int]]:
        """Quantize contiguous groups in float64 on PyTorch, excluding final-group padding."""
        import torch
        from torch.nn.functional import pad

        if not 0 < percentile <= 1:
            raise ValueError("Group percentile must be in (0, 1]")
        qmax = (1 << (bits - 1)) - 1
        original = values.detach().to(dtype=torch.float64)
        flat = original.reshape(-1)
        count = flat.numel()
        if count == 0:
            codes = original.to(dtype=torch.int8)
            return codes, original, flat, 0.0, 1.0, (0, 0.0, 0.0, 0.0, 0.0, 0)

        groups = pad(flat, (0, -count % group_size)).reshape(-1, group_size)
        if thresholds is not None:
            thresh_tensor = torch.as_tensor(thresholds, dtype=torch.float64, device=flat.device).reshape(-1)
            if thresh_tensor.numel() != groups.shape[0]:
                raise ValueError(
                    f"Expected {groups.shape[0]} group thresholds, got {thresh_tensor.numel()}."
                )
            clipped_groups = torch.clamp(groups, -thresh_tensor[:, None], thresh_tensor[:, None])
        elif percentile == 1:
            thresh_tensor = groups.abs().amax(dim=1)
            clipped_groups = groups
        else:
            thresh_tensor = torch.quantile(groups.abs(), percentile, dim=1)
            remainder = count % group_size
            if remainder:
                thresh_tensor[-1] = torch.quantile(groups[-1, :remainder].abs(), percentile)
            clipped_groups = torch.clamp(groups, -thresh_tensor[:, None], thresh_tensor[:, None])

        scales = torch.where(thresh_tensor > 0.0, thresh_tensor / qmax, 1.0)
        group_codes = (clipped_groups / scales[:, None]).round().clamp(-qmax, qmax).to(torch.int8)
        codes = group_codes.reshape(-1)[:count].reshape(original.shape)
        restored = (group_codes * scales[:, None]).reshape(-1)[:count].reshape(original.shape)
        clipped_flat = clipped_groups.reshape(-1)[:count]
        sums = self._group_error_sums(flat, clipped_flat, restored.reshape(-1))
        return (
            codes,
            restored,
            scales,
            float(thresh_tensor.mean().item()),
            float(scales.mean().item()),
            sums,
        )

    def quantize_groupwise_asym(
        self,
        values: Any,
        bits: int,
        group_size: int,
        *,
        percentile: float = 1.0,
    ) -> tuple[Any, Any, Any, Any, float, float, tuple[int, float, float, float, float, int]]:
        """Quantize contiguous groups asymmetrically on ``[0, 2^b - 1]`` with integer zero-point."""
        import torch
        from torch.nn.functional import pad

        if bits not in (4, 8):
            raise ValueError(f"Unsupported bit-width {bits}; expected 4 or 8.")
        if not 0.0 <= percentile <= 1.0:
            raise ValueError("Percentile must be in [0, 1]")
        u_max = float((1 << bits) - 1)
        original = values.detach().to(dtype=torch.float64)
        flat = original.reshape(-1)
        count = flat.numel()
        if count == 0:
            codes = original.to(dtype=torch.uint8)
            return codes, original, flat, codes, 0.0, 1.0, (0, 0.0, 0.0, 0.0, 0.0, 0)

        groups = pad(flat, (0, -count % group_size)).reshape(-1, group_size)
        x_min, x_max = groups.amin(dim=1), groups.amax(dim=1)
        remainder = count % group_size
        if remainder:
            tail = groups[-1, :remainder]
            x_min[-1], x_max[-1] = tail.amin(), tail.amax()
        if percentile < 1.0:
            tail_mass = (1.0 - percentile) / 2.0
            probabilities = groups.new_tensor([tail_mass, 1.0 - tail_mass])
            x_min, x_max = torch.quantile(groups, probabilities, dim=1).unbind()
            if remainder:
                x_min[-1], x_max[-1] = torch.quantile(tail, probabilities).unbind()

        x_min = x_min.clamp_max(0.0)
        x_max = x_max.clamp_min(0.0)
        span = x_max - x_min
        scales = torch.where(span > 0.0, span / u_max, 1.0)
        zero_points = torch.clamp(torch.round(-x_min / scales), 0.0, u_max)
        zp_u8 = zero_points.to(dtype=torch.uint8)

        q_low = -zero_points[:, None] * scales[:, None]
        q_high = (u_max - zero_points[:, None]) * scales[:, None]
        clipped_groups = torch.clamp(groups, q_low, q_high)
        group_codes = torch.clamp(
            torch.round(clipped_groups / scales[:, None] + zero_points[:, None]), 0.0, u_max
        ).to(torch.uint8)
        codes = group_codes.reshape(-1)[:count].reshape(original.shape)
        restored_groups = (group_codes.to(dtype=torch.float64) - zero_points[:, None]) * scales[:, None]
        restored = restored_groups.reshape(-1)[:count].reshape(original.shape)

        clipped_flat = clipped_groups.reshape(-1)[:count]
        sums = self._group_error_sums(flat, clipped_flat, restored.reshape(-1))
        return (
            codes,
            restored,
            scales,
            zp_u8,
            float((0.5 * span).mean().item()),
            float(scales.mean().item()),
            sums,
        )


NUMPY_OPS = NumpyOps()
TORCH_OPS = TorchOps()


def is_torch_tensor(value: Any) -> bool:
    """Return ``True`` if ``value`` is a PyTorch tensor without importing torch eagerly."""
    return type(value).__module__.startswith("torch")


def ops_for(value: Any) -> ArrayOps:
    """Select the matching ``ArrayOps`` backend for an array or tensor."""
    if is_torch_tensor(value):
        return TORCH_OPS
    return NUMPY_OPS
