from common import *
import re


def library(name):
    h = c.CDLL(str(D / (name + ".so")))
    h.launch.argtypes = [I] * 3 + [P] * 4
    return h


sel = c.CDLL(str(Z / "libselectq.so"))
sel.launch.argtypes = [I] * 4 + [P] * 4


def call(mode, hh, j, x, w, out):
    b, n = x.shape[:2]
    if hh is None:
        if mode == "q":
            return sel.launch(0, 10, b, n, *ptr(x, w, out), st())
        return xc.pvlib.launch(22, b, n, *ptr(x, w, out), st())
    return hh.launch(j, b, n, *ptr(x, w, out), st())


@torch.inference_mode()
def run(mode, n=4137, b=18):
    torch.manual_seed(n)
    q, k, v = [rand(b, n, 256).float() * 0.25 for _ in range(3)]
    if mode == "q":
        x, w, out = q, k, q.new_empty((b, n, n))
    else:
        s = q.new_empty((b, n, n))
        assert call("q", None, 0, q, k, s) == 0
        x, w, out = s.softmax(-1), v, torch.empty((b // 18, n, 4608), dtype=bf, device=q.device)
        del s

    def base():
        assert call(mode, None, 0, x, w, out) == 0
        return out

    ref = base().clone()
    assert torch.isfinite(ref).all()
    funcs = {"base": base}
    for libname in sys.argv[1:]:
        if libname[0] != mode:
            continue
        h = library(libname)
        ids = [int(t) for t in re.findall(" RUN[(]([0-9]+),", (D / (libname + ".hip")).read_text())]
        for idx in ids:

            def f(h=h, idx=idx):
                assert call(mode, h, idx, x, w, out) == 0
                return out

            guard()
            out.fill_(float("nan"))
            if same(f(), ref):
                funcs[f"{libname}-{idx}"] = f
            else:
                print("diff", libname, idx)
    print("tested", mode, len(funcs))
    t = timed(funcs, 4, 1)
    print("screen", mode, med(t["base"]), rank(t)[:6])
    top = {k: funcs[k] for _, k in rank(t)[:6]}
    top["base"] = base
    final = timed(top, 16, 2)
    print("confirm", mode, med(final["base"]), rank(final))
    return [t, final]


if __name__ == "__main__":
    r = {}
    for m in "qv":
        if any(x.startswith(m) for x in sys.argv[1:]):
            r[m] = run(m)
            save(r)
