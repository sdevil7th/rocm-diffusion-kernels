"""Ideogram 4.6 inference kernels for ROCm. Call fuse_projections before install.

These kernels preserve the intermediate BF16 casts of the eager expressions.
The order of reductions and the approximation used by exp and rsqrt can differ.
Disable individual kernels with install keyword arguments to measure the change.
"""
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _bf(x):
        return x.to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _store_norm(Y, W, M, R, idx, col, base, x, inv, ADD: tl.constexpr):
        w = tl.load(W + col).to(tl.float32)
        m = tl.load(M + base + col).to(tl.float32)
        y = _bf(_bf(x * inv) * w) * m
        if ADD:
            y = tl.load(R + idx).to(tl.float32) + _bf(y)
        tl.store(Y + idx, y)

    @triton.jit
    def _mod(X, W, M, R, Y, eps, mstride, ADD: tl.constexpr):
        # Split 4608 into exact tiles to avoid masked reduction over 8192 lanes.
        row = tl.program_id(0)
        base = tl.program_id(1) * mstride
        ix = (tl.program_id(1) * tl.num_programs(0) + row) * 4608
        i = tl.arange(0, 4096)
        j = 4096 + tl.arange(0, 512)
        a = tl.load(X + ix + i).to(tl.float32)
        b = tl.load(X + ix + j).to(tl.float32)
        ss = tl.sum(a * a, 0) + tl.sum(b * b, 0)
        inv = tl.rsqrt(ss * (1.0 / 4608.0) + eps)
        _store_norm(Y, W, M, R, ix + i, i, base, a, inv, ADD)
        _store_norm(Y, W, M, R, ix + j, j, base, b, inv, ADD)

    @triton.jit
    def _rotate(X, W, O, pos, dst, i, c0, c1, s0, s1, eps, BF: tl.constexpr):
        a = tl.load(X + pos + i).to(tl.float32)
        b = tl.load(X + pos + i + 128).to(tl.float32)
        w0 = tl.load(W + i).to(tl.float32)
        w1 = tl.load(W + i + 128).to(tl.float32)
        inv = tl.rsqrt(tl.sum(a * a + b * b, 0) * (1.0 / 256.0) + eps)
        a = _bf(_bf(a * inv) * w0)
        b = _bf(_bf(b * inv) * w1)
        if BF:
            left = _bf(a * c0) - _bf(b * s0)
            right = _bf(b * c1) + _bf(a * s1)
        else:
            left = a * c0 - b * s0
            right = b * c1 + a * s1
        tl.store(O + dst + i, left)
        tl.store(O + dst + i + 128, right)

    @triton.jit
    def _qkv(X, QW, KW, C, S, Q, K, V, qe, ke, BF: tl.constexpr, PACK: tl.constexpr):
        # One RDNA wave handles one token of one head for both projections.
        n = tl.num_programs(0)
        t = tl.program_id(0)
        h = tl.program_id(1)
        b = tl.program_id(2)
        row = b * n + t
        pos = row * 13824 + h * 256
        dst = ((b * 18 + h) * n + t) * 256
        i = tl.arange(0, 128)
        r = row * 256 + i
        c0 = tl.load(C + r).to(tl.float32)
        c1 = tl.load(C + r + 128).to(tl.float32)
        s0 = tl.load(S + r).to(tl.float32)
        s1 = tl.load(S + r + 128).to(tl.float32)
        _rotate(X, QW, Q, pos, dst, i, c0, c1, s0, s1, qe, BF)
        _rotate(X, KW, K, pos + 4608, dst, i, c0, c1, s0, s1, ke, BF)
        if PACK:
            j = tl.arange(0, 256)
            tl.store(V + dst + j, tl.load(X + pos + 9216 + j))

    @triton.jit
    def _silu(X, Y, TILE: tl.constexpr):
        # 12288 is a multiple of TILE. Never cross a gate/up row boundary.
        tile = tl.program_id(0)
        j = tile * TILE + tl.arange(0, TILE)
        src = j + (tile // (12288 // TILE)) * 12288
        a = tl.load(X + src).to(tl.float32)
        b = tl.load(X + src + 12288).to(tl.float32)
        tl.store(Y + j, _bf(a / (1.0 + tl.exp(-a))) * b)


def _normalize(layer, x, m, r, fast):
    b, n, d = x.shape
    if (fast and d == 4608 and x.is_contiguous() and m.shape == (b, 1, d)
            and m.stride(-1) == 1 and m.dtype == torch.bfloat16
            and (r is None or (r.shape == x.shape and r.is_contiguous()))):
        y = torch.empty_like(x)
        _mod[(n, b)](x, layer.weight, m, x if r is None else r, y, layer.eps,
                     m.stride(0), r is not None, num_warps=8)
        return y
    y = layer(x) * m
    return y if r is None else r + y


def _heads(attn, x, rotary, fast, pack):
    b, n, _ = x.shape
    c, s = rotary
    if (fast and x.is_contiguous() and c.shape == s.shape == (b, n, 256)
            and c.dtype == s.dtype and c.dtype in (torch.bfloat16, torch.float32)):
        q = x.new_empty((b, 18, n, 256))
        k = torch.empty_like(q)
        v = torch.empty_like(q) if pack else x[..., 9216:].view(b, n, 18, 256).transpose(1, 2)
        _qkv[(n, 18, b)](x, attn.norm_q.weight, attn.norm_k.weight,
                          c.contiguous(), s.contiguous(), q, k, v,
                          attn.norm_q.eps, attn.norm_k.eps, c.dtype == torch.bfloat16,
                          pack, num_warps=1)
        return q, k, v

    def rotate(u):
        a, z = u.chunk(2, dim=-1)
        return (u * c.unsqueeze(2) + torch.cat((-z, a), -1) * s.unsqueeze(2)).to(x.dtype)

    q, k, v = [t.view(b, n, 18, 256) for t in x.chunk(3, dim=-1)]
    q = rotate(attn.norm_q(q)).transpose(1, 2).contiguous()
    k = rotate(attn.norm_k(k)).transpose(1, 2).contiguous()
    v = v.transpose(1, 2)
    return q, k, v.contiguous() if pack else v


def _activate(x, fast):
    if fast and x.is_contiguous() and x.shape[-1] == 24576:
        out = x.new_empty((*x.shape[:-1], 12288))
        _silu[(out.numel() // 1024,)](x, out, 1024, num_warps=4)
        return out
    a, b = x.chunk(2, dim=-1)
    return F.silu(a) * b


def install(block, sdpa, *, rms=True, rope=True, gate=True, pack_v=True):
    """Return an inference callable without mutating block. Pass unmasked BHND attention."""
    a, mlp = block.attention, block.feed_forward
    orig = block.forward
    if a.qkv_weight.shape != (13824, 4608) or mlp.gate_up_weight.shape != (24576, 4608):
        raise ValueError("Expected Ideogram 4.6 with fused BF16 projections")
    allow = triton is not None and bool(torch.version.hip)
    norms = (block.attention_norm1, block.attention_norm2, block.ffn_norm1,
             block.ffn_norm2, a.norm_q, a.norm_k)
    for layer, width in zip(norms, (4608, 4608, 4608, 4608, 256, 256)):
        allow = (allow and layer.weight.shape == (width,) and layer.weight.is_contiguous()
                 and layer.weight.dtype == torch.bfloat16 and getattr(layer, "bias", None) is None)
    use_rope = rope

    def forward(x, mask, rope, adaln):
        if mask is not None or x.dtype != torch.bfloat16:
            return orig(x, mask, rope, adaln)
        fast = allow and x.is_cuda and not torch.is_grad_enabled()
        u, g, d, h = block.adaln_modulation(adaln).chunk(4, -1)
        z = _normalize(block.attention_norm1, x, 1.0 + u, None, fast and rms)
        q, k, v = _heads(a, F.linear(z, a.qkv_weight), rope, fast and use_rope, pack_v)
        att = sdpa(q, k, v).transpose(1, 2).reshape(*x.shape)
        del q, k, v, z
        x = _normalize(block.attention_norm2, a.to_out[0](att), torch.tanh(g), x, fast and rms)
        z = _normalize(block.ffn_norm1, x, 1.0 + d, None, fast and rms)
        ff = _activate(F.linear(z, mlp.gate_up_weight), fast and gate)
        return _normalize(block.ffn_norm2, mlp.w2(ff), torch.tanh(h), x, fast and rms)

    return forward

