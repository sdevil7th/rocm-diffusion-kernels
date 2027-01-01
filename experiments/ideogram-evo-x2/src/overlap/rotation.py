from common import *
from types import SimpleNamespace

rot = c.CDLL(str(D / "rotate.so"))
rot.rot.argtypes = [I] + [P] * 5 + [c.c_float] * 2 + [P] * 3 + [I, P]


def fusion(a, x, rope, algo):
    b, n, d = x.shape
    assert b in (1, 2) and x.is_contiguous() and d == 13824 and x.dtype == bf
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


@torch.inference_mode()
def test():
    data = {}
    torch.manual_seed(1024)
    for b, n in [(1, 4137), (2, 4137), (1, 4136), (1, 4139)]:

        def norm(e):
            return SimpleNamespace(weight=rand(256), eps=e)

        a = SimpleNamespace(norm_q=norm(1e-6), norm_k=norm(1e-5))
        x = rand(b, n, 13824)
        rope = (rand(b, n, 256), rand(b, n, 256))
        fs = {"base": lambda: xc.heads(a, x, rope)}
        ref = fs["base"]()
        for j in range(10):
            f = lambda j=j: fusion(a, x, rope, j)
            if all(same(r, t) for r, t in zip(f(), ref)):
                fs[str(j)] = f
            else:
                print("diff", j)
        t = timed(fs, 16, 4)
        data[str((b, n))] = t
        print("rot", b, n, rank(t))
        save(data)


if __name__ == "__main__":
    test()
