"""Packed BF16 attention for 18 heads. 64 full K/V tiles and one partial tile."""

import triton
import triton.language as tl


@triton.jit
def _update(score, val, high, denom, num, edge, M: tl.constexpr):
    top = tl.maximum(high, tl.max(score, axis=1))
    p = tl.exp2(score - top[:, None])
    factor = tl.exp2(high - top)
    # A partial tile changes the original FP32 summation tree, even for
    # the full key tiles when the query tile itself is partial.
    if edge:
        halves = tl.sum(tl.reshape(p, (M, 2, 32)), axis=2)
        local = tl.sum(halves, axis=1)
    else:
        local = tl.sum(p, axis=1)
    denom = tl.fma(denom, factor, local)
    num = tl.dot(p.to(tl.bfloat16), val, num * factor[:, None])
    return top, denom, num


@triton.jit
def _pitch(
    Q,
    K,
    V,
    Y,
    N: tl.constexpr,
    M: tl.constexpr,
    EARLY: tl.constexpr,
    VP: tl.constexpr,
    ORDER: tl.constexpr,
    PITCH: tl.constexpr,
    UNROLL: tl.constexpr,
    GAP: tl.constexpr = 0,
):
    # Only scheduled for lengths 4136, 4137 and 4139.
    blocks: tl.constexpr = (N + M - 1) // M
    pid = tl.program_id(0)
    if ORDER == 1:
        head = pid % 18
        tile = pid // 18
    elif ORDER >= 2:
        width: tl.constexpr = ORDER
        chunk = pid // (width * blocks)
        start = chunk * width
        size = tl.minimum(18 - start, width)
        within = pid - start * blocks
        head = start + within % size
        tile = within // size
    else:
        head = pid // blocks
        tile = pid % blocks
    row = tile * M + tl.arange(0, M)
    d = tl.arange(0, 256)
    col = tl.arange(0, 64)
    if PITCH:
        off = (head * PITCH + col[:, None]) * 256 + d[None, :]
    else:
        off = (col[:, None] * 18 + head) * 256 + d[None, :]
    io = (row[:, None] * 18 + head) * 256 + d[None, :]
    q = tl.load(Q + io)
    high = tl.full((M,), -3.40282e38, tl.float32)
    denom = tl.full((M,), 1.0, tl.float32)
    num = tl.zeros((M, 256), tl.float32)
    edge = (tile + 1) * M > N
    stride: tl.constexpr = 64 * (1 if PITCH else 18) * 256
    key = tl.load(K + off)
    if EARLY:
        score = tl.dot(q, tl.trans(key)) * 0.090168440055625
    if VP:
        val = tl.load(V + off)
    # Peel the last full tile, so the loop has no predicates on global loads.
    # Keep both the online softmax and P @ V in ascending key order.
    for step in tl.range(0, 63, loop_unroll_factor=UNROLL):
        nxt = off + (step + 1) * stride
        later = tl.load(K + nxt)
        if VP:
            next_val = tl.load(V + nxt)
        else:
            val = tl.load(V + off + step * stride)
        if EARLY:
            future_score = tl.dot(q, tl.trans(later)) * 0.090168440055625
        else:
            score = tl.dot(q, tl.trans(key)) * 0.090168440055625
        high, denom, num = _update(score, val, high, denom, num, edge, M)
        if EARLY:
            score = future_score
        else:
            key = later
        if VP:
            val = next_val
    if not EARLY:
        score = tl.dot(q, tl.trans(key)) * 0.090168440055625
    if not VP:
        val = tl.load(V + off + 63 * stride)
    high, denom, num = _update(score, val, high, denom, num, edge, M)
    ok = col + 4096 < N
    tail_k = tl.load(K + off + 64 * stride, mask=ok[:, None], other=0.0)
    tail_v = tl.load(V + off + 64 * stride, mask=ok[:, None], other=0.0)
    tail = tl.dot(q, tl.trans(tail_k)) * 0.090168440055625
    tail = tl.where(ok[None, :], tail, -float("inf"))
    high, denom, num = _update(tail, tail_v, high, denom, num, True, M)
    result = num * (1.0 / denom[:, None])
    tl.store(Y + io + row[:, None] * GAP, result.to(tl.bfloat16), mask=row[:, None] < N)
