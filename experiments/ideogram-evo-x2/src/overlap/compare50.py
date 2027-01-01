from common import *
from fast import call, library
from layouts import dims

ql, ql0, vl, vl1 = map(library, ("q1", "q0", "v0", "v1"))


def tiles(x, w, stripe):
    out = x.new_empty((x.shape[0], w.shape[0]))
    for at in range(0, w.shape[0], stripe):
        torch.mm(x, w[at : at + stripe].t(), out=out[:, at : at + stripe])
    return out


def examine(fs, r):
    ref = fs["old"]().clone()
    assert torch.isfinite(ref).all()
    keep = {}
    for key, f in fs.items():
        if same(f(), ref):
            keep[key] = f
        else:
            print("DIFF", key)
    assert len(keep) > 1
    t = timed(keep, r, 2)
    print(rank(t))
    return t


@torch.inference_mode()
def check(b, n, r):
    torch.manual_seed(b * n)
    q, k, v = [rand(b, n, 256).float() * 0.25 for _ in range(3)]
    s = q.new_empty((b, n, n))
    y = torch.empty((b // 18, n, 4608), dtype=bf, device=q.device)
    results = {}
    for mode, x, w, out, variants in [
        ("q", q, k, s, {"old": (None, 0), "q1": (ql, 35), "q0": (ql0, 3)}),
        ("v", None, v, y, {"old": (None, 0), "v0": (vl, 4), "v1": (vl1, 6)}),
    ]:
        if x is None:
            x = s.softmax(-1)

        def fn(h, i):
            def f():
                assert call(mode, h, i, x, w, out) == 0
                return out

            return f

        print(b, n, mode, end=" ")
        results[mode] = examine({name: fn(*t) for name, t in variants.items()}, r)
    for j, (N, K, a, bb) in enumerate(dims):
        pad = xc.row_pad
        x, w = rand(n * b // 18, K), rand(N, K)
        x0, w0 = pad(x, a), pad(w, bb)
        xx = pad(x, 64 if j != 1 else 0)
        fs = {"old": lambda: F.linear(x0, w0)}
        ww = pad(w, 384)
        small = pad(w, 64)
        fs.update(
            {
                str(id): lambda id=id: linear(xx, ww, id)
                for id in [-1162084611, -1162084622, -1162084623, -1162084613]
            }
        )
        fs["auto"] = lambda: F.linear(xx, ww)
        if j == 2:
            wide = pad(w, 1600)
            fs["wide"] = lambda: tiles(xx, wide, 3072)
            fs["small"] = lambda: tiles(xx, small, 3072)
            fs["split"] = lambda: tiles(xx, ww, 3072)
        if j == 0:
            fs["split"] = lambda: tiles(xx, small, 2304)
        if j == 3:
            mid = pad(w, 192)
            fs["mid"] = lambda: F.linear(xx, mid)
        print(b, n, j, end=" ")
        results[j] = examine(fs, r)
    return results


if __name__ == "__main__":
    data = {}
    for b, n, r in [(18, 4137, 16), (18, 4136, 3), (18, 4139, 3), (36, 4137, 3)]:
        data[str((b, n))] = check(b, n, r)
        save(data)
