if not __debug__:
    raise RuntimeError("The benchmark requires assertions. Run without -O.")
import os, sys, ctypes as c, random, statistics, json, time
from pathlib import Path
import torch
import torch.nn.functional as F
import xchamp as xc
from xchamp import ptr, st, I, P

D = Path(os.environ["X"])
Z = Path(os.environ["P"])
tag = os.environ["tag"]
med = statistics.median
bf = torch.bfloat16


def guard():
    assert not (D / ("interrupted-" + tag)).exists() and not Path("pause").exists()


def save(data):
    p = D / (tag + ".json")
    p.with_suffix(".part").write_text(json.dumps(data))
    p.with_suffix(".part").replace(p)


def rand(*shape):
    return torch.randn(shape, device="cuda", dtype=bf)


def timed(fns, reps=6, warm=2):
    times = {k: [] for k in fns}
    keys = list(fns)
    rng = random.Random(53)
    ev = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in keys
    ]
    for j in range(-warm, reps):
        guard()
        rng.shuffle(keys)
        for key, (a, b) in zip(keys, ev):
            a.record()
            fns[key]()
            b.record()
        torch.cuda.synchronize()
        if j >= 0:
            for key, (a, b) in zip(keys, ev):
                times[key].append(a.elapsed_time(b))
    return times


def rank(times):
    return sorted((round(med(t), 4), k) for k, t in times.items())


def same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    dt = torch.int16 if a.dtype == bf else torch.int32
    return torch.equal(a.view(dt), b.view(dt))


lib = c.CDLL("./xrow.so")
lib.runroc.argtypes = [I] * 7 + [P] * 6 + [I]


def args(x, w, y):
    return (0, 1, w.size(0), x.size(0), x.size(1), w.stride(0), x.stride(0), *ptr(w, x, y), st())


def solutions(x, w, y):
    a = args(x, w, y)
    n = I(0)
    assert lib.runroc(*a, None, c.byref(n), 0) == 0
    ids = (I * n.value)()
    assert lib.runroc(*a, ids, c.byref(n), 0) == 0
    return list(ids)


def linear(x, w, idx):
    y = x.new_empty((x.shape[0], w.shape[0]))
    assert lib.runroc(*args(x, w, y), None, None, idx) == 0
    return y
