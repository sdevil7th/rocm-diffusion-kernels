from common import *
from types import SimpleNamespace

rot = c.CDLL(str(D / "wide.so"))
rot.rot.argtypes = [I] + [P] * 5 + [c.c_float] * 2 + [P] * 3 + [I, P]


def fusion(a, x, rope, algo):
    b, n, d = x.shape
    assert (
        b in (1, 2) and x.stride(1) == 14208 and x.stride(2) == 1 and d == 13824 and x.dtype == bf
    )
    dst = [torch.empty((b * 18, n, 256), device=x.device, dtype=torch.float32) for _ in range(3)]
    u, v = rope
    for i in range(b):
        assert (
            rot.rot(
                algo,
                *ptr(x[i], a.norm_q.weight, a.norm_k.weight, u[i].contiguous(), v[i].contiguous()),
                a.norm_q.eps,
                a.norm_k.eps,
                *ptr(*(t[18 * i] for t in dst)),
                n,
                st(),
            )
            == 0
        )
    return dst


from pitch import wide_linear
from pipeline50 import pipeline
import best, pipeline50

rot.gate.argtypes = xc.g.gate.argtypes


def gate(x):
    assert x.stride(1) == 24960 and x.stride(-1) == 1 and x.size(-1) == 24576
    if xc.lut is None:
        xc.lut = F.silu(torch.arange(65536, device=x.device).to(torch.int16).view(bf))
    y = x.new_empty((*x.shape[:-1], 12352))[..., :12288]
    assert rot.gate(*ptr(x, y, xc.lut), y.numel() // 12288, st()) == 0
    return y


def linear(x, w, i):
    if w.shape[0] in (13824, 24576):
        return wide_linear(x, w, i, 384)
    return xc_linear(x, w, i)


xc_linear = best.linear


def configure():
    sub = torch.cuda.Stream()
    best.linear = linear
    best.gate = gate
    best.heads = lambda a, x, rope: fusion(a, x, rope, 1)
    best.mm = lambda q, k, v: pipeline(q, k, v, 6, 3, False, sub)


@torch.inference_mode()
def check():
    torch.manual_seed(204)
    sub = torch.cuda.Stream()
    data = {}
    for b, n in [(1, 4137), (1, 4136), (1, 4139), (2, 4137)]:
        for j, N in enumerate((13824, 24576)):
            x = xc.row_pad(rand(b * n, 4608), 64)
            w = xc.row_pad(rand(N, 4608), 384)
            idx = [-1162084622, -1162084623][j]
            ref = F.linear(x, w).view(b, n, N)
            got = linear(x, w, idx).view(b, n, N)
            assert same(ref, got)
            if j == 1:
                assert same(gate(got), xc.gate(ref))
            else:

                def norm():
                    return SimpleNamespace(weight=rand(256), eps=1e-6)

                a = SimpleNamespace(norm_q=norm(), norm_k=norm())
                rope = (rand(b, n, 256), rand(b, n, 256))
                assert all(
                    same(r, t) for r, t in zip(fusion(a, got, rope, 1), xc.heads(a, ref, rope))
                )
        q, k, v = [rand(b * 18, n, 256).float() * 0.25 for _ in range(3)]
        fs = {"base": lambda: best.mm(q, k, v)}
        ref = fs["base"]()
        for mode in (2, 3):
            for alias in (False, True):
                f = lambda m=mode, a=alias: pipeline(q, k, v, 6, m, a, sub)
                assert same(f(), ref)
                fs[f"{mode}-{alias}"] = f
        t = timed(fs, 18 if b == 1 and n == 4137 else 4, 3)
        print("WIDE", b, n, rank(t))
        data[str((b, n))] = t
        save(data)


if __name__ == "__main__":
    check()
