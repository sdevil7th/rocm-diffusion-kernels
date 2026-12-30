import ctypes
from pathlib import Path

import torch

g = ctypes.CDLL(str(Path(__file__).with_name("libgemm.so")))
P, I = ctypes.c_void_p, ctypes.c_int
g.create_plan.argtypes = [I] * 5
g.create_plan.restype = P
g.variants.argtypes = [P]
g.execute.argtypes = [P, I] + [P] * 7
g.destroy.argtypes = [P]
scratch = torch.empty(64 * 1024 * 1024, device="cuda", dtype=torch.uint8)


def tile(w):
    n, k = w.shape
    return w.view(n // 16, 16, k // 32, 4, 8).permute(0, 2, 3, 1, 4).contiguous().view(n, k)


class Plan:
    def __init__(self, m, n, k, packed):
        self.m, self.n, self.k = m, n, k
        self.h = g.create_plan(m, n, k, packed, 0)
        self.count = g.variants(self.h) if self.h else 0

    def close(self):
        if self.h:
            g.destroy(self.h)
        self.h = None

    def run(self, x, w, idx):
        assert (
            0 <= idx < self.count
            and x.size(-1) == self.k
            and x.numel() == self.m * self.k
            and w.shape == (self.n, self.k)
        )
        assert all(
            t.is_cuda and t.get_device() == 0 and t.is_contiguous() and t.dtype == torch.bfloat16
            for t in (x, w)
        )
        y = x.new_empty((*x.shape[:-1], self.n))
        rc = g.execute(
            self.h,
            idx,
            w.data_ptr(),
            x.data_ptr(),
            y.data_ptr(),
            scratch.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
            None,
            None,
        )
        if rc:
            raise RuntimeError(rc)
        return y
