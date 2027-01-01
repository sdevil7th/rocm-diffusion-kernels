from common import *
from fast import library
from xchamp import norm, heads, gate, row_pad

qklib = library("q1")
pvlib = library("v0")


def mm(q, k, v):
    b, n, d = q.shape
    assert d == 256 and b in (18, 36) and n in (4136, 4137, 4139)
    assert all(
        t.size() == q.size() and t.is_contiguous() and t.dtype == torch.float32 for t in (q, k, v)
    )
    scores = q.new_empty((b, n, n))
    assert qklib.launch(35, b, n, *ptr(q, k, scores), st()) == 0
    probs = scores.softmax(-1)
    del scores
    out = torch.empty((b // 18, n, 4608), device=q.device, dtype=torch.bfloat16)
    assert pvlib.launch(4, b, n, *ptr(probs, v, out), st()) == 0
    return out


def build(b):
    a = b.attention
    f = b.feed_forward
    assert f.w2.bias is None and a.to_out[0].bias is None
    qwt, owt, uwt, dwt = [
        row_pad(w, n)
        for w, n in zip(
            [a.qkv_weight, a.to_out[0].weight, f.gate_up_weight, f.w2.weight], (384, 384, 384, 64)
        )
    ]

    def forward(x, mask, rope, adaln):
        assert mask is None and x.dtype == bf and x.is_cuda and not torch.is_grad_enabled()
        B, L, D = x.shape
        u, g, d, h = b.adaln_modulation(adaln).chunk(4, -1)
        z = norm(b.attention_norm1, x, 1 + u, pad=64)
        Q, K, V = heads(a, linear(z.view(-1, D), qwt, -1162084622).view(B, L, -1), rope)
        y = mm(Q, K, V)
        del Q, K, V, z
        x = norm(
            b.attention_norm2,
            linear(y.view(-1, D), owt, -1162084613).view(B, L, D),
            torch.tanh(g),
            x,
        )
        z = norm(b.ffn_norm1, x, 1 + d, pad=64)
        w = gate(linear(z.view(-1, D), uwt, -1162084623).view(B, L, -1))
        return norm(b.ffn_norm2, F.linear(w.view(-1, 12288), dwt).view(B, L, D), torch.tanh(h), x)

    return forward
