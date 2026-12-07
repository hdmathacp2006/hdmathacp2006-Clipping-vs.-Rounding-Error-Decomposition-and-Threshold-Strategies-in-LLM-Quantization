"""Triton weight-only linear operation. Decode tiles inside the matmul."""

import triton
import triton.language as tl


@triton.jit
def packed_linear_kernel(
    activation, packed, scale, zero, output, m: tl.constexpr, n: tl.constexpr,
    k: tl.constexpr, bits: tl.constexpr, group: tl.constexpr,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr,
):
    row = tl.program_id(0) * bm + tl.arange(0, bm)
    col = tl.program_id(1) * bn + tl.arange(0, bn)
    inner = tl.arange(0, bk)
    acc = tl.zeros((bm, bn), dtype=tl.float32)
    for first in range(tl.cdiv(k, bk)):
        idx = first * bk + inner
        a = tl.load(activation + row[:, None] * k + idx[None, :],
                    (row[:, None] < m) & (idx[None, :] < k), other=0)
        flat = idx[:, None] + col[None, :] * k
        valid = (idx[:, None] < k) & (col[None, :] < n)
        if bits == 4:
            byte = tl.load(packed + flat // 2, valid, other=0).to(tl.int32)
            q = (byte >> ((flat % 2) * 4)) & 15
        else:
            q = tl.load(packed + flat, valid, other=0).to(tl.int32)
        if group == 0:
            s = tl.load(scale)
            z = tl.load(zero).to(tl.int32)
        else:
            offset = flat // group
            s = tl.load(scale + offset, valid, other=0)
            z = tl.load(zero + offset, valid, other=0).to(tl.int32)
        b = tl.where(valid, (q - z).to(tl.float32) * s, 0).to(a.dtype)
        acc = tl.dot(a, b, acc)
    tl.store(output + row[:, None] * n + col[None, :], acc, (row[:, None] < m) & (col[None, :] < n))
