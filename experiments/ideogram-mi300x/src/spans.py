"""Padded strides without an extra copy on the timed path. Every projection receives exactly K values."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import catalog
import torch

P, I = ct.c_void_p, ct.c_int
GAPS = (8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)


@lru_cache(None)
def lib():
    l = ct.CDLL(str(Path("librows.so").resolve()))
    l.row_catalog.argtypes = [I] * 5 + [ct.POINTER(P)]
    l.prepare_scales.argtypes = [P, P, P, I, P]
    l.row_norm.argtypes = [P] * 4 + [ct.c_float, I, I, P]
    l.row_gate.argtypes = [P] * 3 + [I, I, P]
    l.mapped.argtypes = [P, I, I] + [P] * 5
    l.algo_id.argtypes = [P, I]
    l.close_catalog.argtypes = [P]
    l.close_catalog.restype = None
    return l


def tables():
    raw = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(torch.bfloat16)
    return torch.stack((1.0 + raw, torch.tanh(raw)))


def scales(raw, tbl):
    assert catalog.valid(raw) and catalog.valid(tbl) and raw.ndim == 3
    assert raw.shape[:2] == (1, 1) and raw.shape[-1] % 18432 == 0 and tbl.shape == (2, 65536)
    n = raw.shape[-1] // 18432
    y = torch.empty_like(raw)
    if lib().prepare_scales(raw.data_ptr(), y.data_ptr(), tbl.data_ptr(), n, catalog.stream()):
        raise RuntimeError("Scale and gate evaluation failed")
    return y
