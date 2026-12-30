import ctypes as c
from pathlib import Path

import torch

P, I = c.c_void_p, c.c_int
lib = c.CDLL(str(Path("libactv.so").resolve()))
lib.apply.argtypes = [P, P, P, I, I, I, P]


def run(x, lut, mode, m=0):
    assert x.is_contiguous() and x.is_cuda and x.dtype == torch.bfloat16 and x.shape[-1] == 24576
    assert lut.dtype == x.dtype and lut.numel() == 65536 and lut.is_cuda and lut.is_contiguous()
    n = x.numel() // 24576
    assert x.ndim == 3 and x.size(0) == 1 and x.data_ptr() % 16 == 0
    m = m or n
    y = x.new_empty((1, m, 12288))
    status = lib.apply(
        x.data_ptr(), y.data_ptr(), lut.data_ptr(), n, m, mode, torch.cuda.current_stream().cuda_stream
    )
    if status:
        raise RuntimeError(status)
    return y[:, :n]
