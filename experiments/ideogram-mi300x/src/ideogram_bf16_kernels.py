"""Experimental MI300X Ideogram 4.6 forward kernels, batch of one.

Validated shapes only. Original RoPE produces zero-padded contiguous queries.
Supply the true K/V length. Keep the ordinary batch-two and masked paths.
"""

import torch
import triton
import triton.language as tl


def _check(*xs):
    for x in xs:
        if not (
            x.is_cuda
            and x.is_contiguous()
            and x.device == xs[0].device
            and x.dtype == torch.bfloat16
            and x.data_ptr() % 16 == 0
        ):
            raise ValueError("Expected contiguous, aligned BF16 tensors on one GPU")
    if not torch.version.hip or not torch.cuda.get_device_properties(
        xs[0].device
    ).gcnArchName.startswith("gfx942"):
        raise ValueError("Only MI300X gfx942 is qualified")


@triton.jit
def _attention(Q, K, V, Y, L: tl.constexpr):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    row = tile * 128 + tl.arange(0, 128)
    col = tl.arange(0, 64)
    d = tl.arange(0, 256)
    io = (row[:, None] * 18 + head) * 256 + d[None, :]
    q = tl.load(Q + io)
    high = tl.full((128,), -3.40282e38, tl.float32)
    norm = tl.full((128,), 1.0, tl.float32)
    acc = tl.zeros((128, 256), tl.float32)
    for step in range(0, tl.cdiv(L, 64)):
        ix = step * 64 + col
        off = (ix[:, None] * 18 + head) * 256 + d[None, :]
        k = tl.load(K + off, mask=ix[:, None] < L, other=0.0)
        # Keep the multiply separate from subtraction. Scale is log2(e) / sqrt(256).
        score = tl.dot(q, tl.trans(k)) * 0.090168440055625
        score = tl.where(ix[None, :] < L, score, -float("inf"))
        top = tl.maximum(high, tl.max(score, axis=1))
        p = tl.exp2(score - top[:, None])
        factor = tl.exp2(high - top)
        # Masked tiles have a distinct FP32 summation order in the reference.
        # For a partial query tile this applies to every K tile, including full ones.
        whole = tl.sum(p, axis=1)
        halves = tl.sum(tl.reshape(p, (128, 2, 32)), axis=2)
        boundary = tl.sum(halves, axis=1)
        edge = ((tile + 1) * 128 > L) | ((step + 1) * 64 > L)
        norm = tl.fma(norm, factor, tl.where(edge, boundary, whole))
        v = tl.load(V + off, mask=ix[:, None] < L, other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * factor[:, None])
        high = top
    y = acc * (1.0 / norm[:, None])
    tl.store(Y + io, y.to(tl.bfloat16), mask=row[:, None] < L)
