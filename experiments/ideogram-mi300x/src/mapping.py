import ctypes as ct
from pathlib import Path

import catalog

P, I = ct.c_void_p, ct.c_int
mapped = ct.CDLL(str(Path("libmapping.so").resolve())).mapped
mapped.argtypes = [P, I, I] + [P] * 5


class Map:
    family = 1

    def __init__(self, c, mapping):
        assert c.family == 1
        self.cat, self.mapping = c, mapping

    def run(self, j, x, w):
        c = self.cat
        assert 0 <= j < c.count and catalog.valid(x) and catalog.valid(w)
        assert x.shape == (1, c.m, c.k) and w.shape == (c.n, c.k)
        y = x.new_empty((1, c.m, c.n))
        rc = mapped(
            c.h,
            j,
            self.mapping,
            w.data_ptr(),
            x.data_ptr(),
            y.data_ptr(),
            c.buf.data_ptr(),
            catalog.stream(),
        )
        if rc:
            raise RuntimeError(f"WGM status {rc}")
        return y


def lookup(cat):
    return {f"{cat.family}:{catalog.lib().algo_id(cat.h, i)}": i for i in range(cat.count)}
