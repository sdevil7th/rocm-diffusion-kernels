from layouts import *

slab = c.CDLL(str(D / "slab.so"))
slab.slab.argtypes = lib.runroc.argtypes


def wide_linear(x, w, idx, gap):
    m, k = x.shape
    n = w.shape[0]
    y = x.new_empty((m, n + gap))[:, :n]
    a = args(x, w, y)
    assert slab.slab(0, n + gap, *a[2:], None, None, idx) == 0
    return y


@torch.inference_mode()
def test():
    torch.manual_seed(5010)
    dat = {}
    for j in [2, 0, 3, 1]:
        n, k, a, b = dims[j]
        x, w = rand(4137, k), rand(n, k)
        ref = F.linear(xc.row_pad(x, a), xc.row_pad(w, b))
        xx = xc.row_pad(x, 64 if j != 1 else 0)
        ww = xc.row_pad(w, 384 if j != 3 else 64)
        idx = (-1162084622, -1162084613, -1162084623, -1162084622)[j]
        fs = {"base": (lambda: linear(xx, ww, idx)) if j != 3 else lambda: F.linear(xx, ww)}
        assert same(fs["base"](), ref)
        for gap in [
            0,
            16,
            32,
            48,
            64,
            96,
            128,
            160,
            192,
            224,
            256,
            288,
            320,
            384,
            448,
            512,
            640,
            768,
            896,
            1024,
            1536,
            2048,
        ]:
            f = lambda gap=gap: wide_linear(xx, ww, idx, gap)
            if same(f(), ref):
                fs[str(gap)] = f
        t = timed(fs, 4, 1)
        subset = {k: fs[k] for _, k in rank(t)[:4]}
        subset["base"] = fs["base"]
        best = timed(subset, 10, 2)
        print("gap", j, rank(best))
        dat[j] = [t, best]
        save(dat)


if __name__ == "__main__":
    test()
