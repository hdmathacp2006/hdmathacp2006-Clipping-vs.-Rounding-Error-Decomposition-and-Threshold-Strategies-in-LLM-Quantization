"""Reversible code layout for fused low-bit weights and their dense control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.checkpoint import pack_uint4_torch, unpack_uint4_torch
from src.quantize import qmax_for_bits, quantize_groupwise, quantize_groupwise_asym
from src.strategy import ThresholdRequest


@dataclass(frozen=True)
class PackedWeights:
    codes: Any
    scales: Any
    zeros: Any
    shape: tuple[int, int]
    bits: int
    group: int

    def decode(self):
        import torch

        unsigned = unpack_uint4_torch(self.codes, self.shape) if self.bits == 4 else self.codes.reshape(self.shape)
        if self.group == 0:
            return (unsigned.to(torch.float32) - self.zeros[0]) * self.scales[0]
        groups = torch.arange(unsigned.numel(), device=unsigned.device) // self.group
        return ((unsigned.flatten().to(torch.float32) - self.zeros[groups]) * self.scales[groups]).reshape(self.shape)

    @property
    def byte_count(self):
        return sum(t.numel() * t.element_size() for t in (self.codes, self.scales, self.zeros))


def pack_weights(values, strategy, bits: int) -> PackedWeights:
    import torch

    group = getattr(strategy, "group_size", 0)
    if strategy.name == "group128_asym":
        result, scales, zeros = quantize_groupwise_asym(values, bits, group)
        codes = result.codes
    else:
        if group:
            result, scales = quantize_groupwise(values, bits, group)
        else:
            result = strategy.quantize(ThresholdRequest(values, bits))
            scales = values.new_tensor([result.scale], dtype=torch.float32)
        offset = qmax_for_bits(bits)
        codes = (result.codes.to(torch.int16) + offset).to(torch.uint8)
        zeros = torch.full_like(scales, offset, dtype=torch.uint8)
    packed = pack_uint4_torch(codes) if bits == 4 else codes.contiguous().flatten()
    roundtrip = unpack_uint4_torch(packed, values.shape) if bits == 4 else packed.reshape(values.shape)
    if not torch.equal(roundtrip, codes):
        raise ValueError("Native kernel repack changed integer codes")
    return PackedWeights(packed, scales.float().contiguous(), zeros.contiguous(), tuple(values.shape), bits, group)
