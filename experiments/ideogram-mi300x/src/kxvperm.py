import ctypes
from pathlib import Path

import torch

P, I = ctypes.c_void_p, ctypes.c_int
roi = ctypes.CDLL(str(Path("libkxvperm.so").resolve()))
roi.rotate.argtypes = [P] * 8 + [ctypes.c_float, I, I, I, P]
BF = torch.bfloat16


def heads(x, wq, wk, c, s, eps):
    b, n, _ = x.shape
    p = (n + 127) // 128 * 128
    assert x.shape == (b, n, 13824) and b in (1, 2) and 4000 < n < 4500
    assert c.shape == s.shape == (b, n, 256) and wq.shape == wk.shape == (256,)
    c, s = c.contiguous(), s.contiguous()
    items = [x, wq, wk, c, s]
    assert all(
        t.is_contiguous() and t.is_cuda and t.dtype == BF and t.data_ptr() % 8 == 0 for t in items
    )
    q = x.new_empty((b, p, 18, 256))
    k = x.new_empty((b, n, 18, 256))
    v = torch.empty_like(k)
    rc = roi.rotate(
        *[t.data_ptr() for t in items],
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        eps,
        b,
        n,
        p,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError("HIP rotation failed")
    return q, k, v
