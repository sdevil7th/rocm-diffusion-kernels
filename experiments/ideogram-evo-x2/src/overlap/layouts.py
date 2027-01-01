from common import *

dims = [(13824, 4608, 32, 288), (4608, 4608, 0, 32), (24576, 4608, 0, 32), (4608, 12288, 64, 64)]


@torch.inference_mode()
def screen(j):
    n, k, a, b = dims[j]
    x, w = rand(4137, k), rand(n, k)
    pad = xc.row_pad
    x0, w0 = pad(x, a), pad(w, b)
    ref = F.linear(x0, w0)
    assert same(ref, F.linear(x, w))
    y = torch.empty_like(ref)
    ids = solutions(x0, w0, y)
    good = []
    for idx in ids:
        guard()
        if not lib.runroc(*args(x0, w0, y), None, None, idx) and same(y, ref):
            good.append(idx)
    print("exact", j, good)
    data = {}

    def test(px, pw, choices):
        xx, ww = pad(x, px), pad(w, pw)
        assert same(ref, F.linear(xx, ww))
        funcs = {"orig": lambda: F.linear(x0, w0), "auto": lambda: F.linear(xx, ww)}
        for idx in choices:
            if not lib.runroc(*args(xx, ww, y), None, None, idx) and same(y, ref):
                funcs[str(idx)] = lambda idx=idx: linear(xx, ww, idx)
        t = timed(funcs, 4, 1)
        print(j, px, pw, round(med(t["orig"]), 3), rank(t)[:3])
        data[f"{px}-{pw}"] = t
        return rank(t)

    layouts = [
        (a, b),
        (64, 64),
        (32, 32),
        (0, 32),
        (64, 384),
        (32, 224),
        (0, 288),
        (64, 192),
        (32, 64),
        (64, 96),
        (32, 160),
        (64, 32),
        (0, 64),
        (32, 288),
        (96, 96),
        (128, 192),
    ]
    if j == 3:
        layouts = [(64, b) for b in (64, 192, 320, 96, 224, 32, 288, 128, 256, 448)]
    if j == 1:
        layouts = [(0, b) for b in (32, 64, 96, 160, 224, 288, 384)]
    picks = set()
    for i, (px, pw) in enumerate(dict.fromkeys(layouts)):
        top = test(px, pw, good if i < 3 else sorted(picks))
        if i < 3:
            picks.update(int(idx) for t, idx in top[:5] if idx not in ("orig", "auto"))
    return data


if __name__ == "__main__":
    torch.manual_seed(50)
    results = {}
    for j in [2, 0, 3, 1]:
        results[j] = screen(j)
        save(results)
