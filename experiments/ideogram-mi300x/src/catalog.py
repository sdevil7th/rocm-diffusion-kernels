"""Optional larger solver search. No algorithm IDs are reused across machines."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch

P, I = ct.c_void_p, ct.c_int


@lru_cache(None)
def lib():
    h = ct.CDLL(str(Path("liballgemm.so").resolve()))
    h.catalog.argtypes = [I] * 4 + [P] * 4 + [ct.POINTER(P)]
    h.algo_id.argtypes = [P, I]
    h.project.argtypes = [P, I] + [P] * 5
    h.close_catalog.argtypes = [P]
    h.close_catalog.restype = None
    return h


def stream():
    return torch.cuda.current_stream().cuda_stream


def valid(t):
    return (
        t.dtype == torch.bfloat16
        and t.is_contiguous()
        and t.is_cuda
        and t.get_device() == 0
        and t.data_ptr() % 16 == 0
    )


class Catalog:
    def __init__(self, x, w, family, buf):
        self.family = family
        self.m, self.n, self.k = x.size(1), w.size(0), w.size(1)
        self.buf = buf
        self.h = P()
        assert x.shape == (1, self.m, self.k) and valid(x) and valid(w) and w.ndim == 2
        assert (
            buf.dtype == torch.uint8
            and buf.numel() >= 64 * 1024**2
            and buf.device == x.device
            and buf.is_contiguous()
        )
        y = x.new_empty((1, self.m, self.n))
        self.count = lib().catalog(
            self.m,
            self.n,
            self.k,
            family,
            w.data_ptr(),
            x.data_ptr(),
            y.data_ptr(),
            stream(),
            ct.byref(self.h),
        )

    def run(self, index, x, w):
        if not (
            0 <= index < self.count
            and valid(w)
            and valid(x)
            and x.shape == (1, self.m, self.k)
            and w.shape == (self.n, self.k)
        ):
            raise ValueError("Invalid matrix arguments")
        y = x.new_empty((1, self.m, self.n))
        rc = lib().project(
            self.h, index, w.data_ptr(), x.data_ptr(), y.data_ptr(), self.buf.data_ptr(), stream()
        )
        if rc:
            raise RuntimeError(f"Solver rejected with status {rc}")
        return y

    def close(self):
        if self.h:
            lib().close_catalog(self.h)
            self.h = P()
