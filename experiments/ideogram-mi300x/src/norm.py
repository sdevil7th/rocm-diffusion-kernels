import ctypes
from pathlib import Path

import torch

lib = ctypes.CDLL(str(Path(__file__).with_name("libnorm.so").resolve()))
p, i = ctypes.c_void_p, ctypes.c_int
lib.launch.argtypes = [p] * 5 + [ctypes.c_float, i, i, i, p]


def run(x, w, m, r, eps, threads):
    b, n, c = x.shape
    assert 0 < b <= 2 and 128 < n < 8192 and c == 4608 and threads in (64, 128, 256)
    m = m.contiguous()
    y = torch.empty_like(x)
    for t, shape in [(x, (b, n, c)), (w, (c,)), (m, (b, 1, c)), (r, (b, n, c))]:
        if t is not None and (
            tuple(t.shape) != shape
            or not t.is_contiguous()
            or t.dtype != torch.bfloat16
            or not t.is_cuda
            or t.get_device() != 0
            or t.data_ptr() % 8
        ):
            raise ValueError("Invalid HIP tensor")
    rc = lib.launch(
        x.data_ptr(),
        w.data_ptr(),
        m.data_ptr(),
        None if r is None else r.data_ptr(),
        y.data_ptr(),
        eps,
        b,
        n,
        threads,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"HIP RMS failed {rc}")
    return y
