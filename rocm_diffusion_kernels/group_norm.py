"""An explicit, per-device HIP build with eager PyTorch fallback."""

import ctypes as ct
from dataclasses import dataclass
import math
import os
from pathlib import Path
import subprocess
import tempfile

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class LaunchConfig:
    """Memory scheduling only. Zero selects the target's default fetch width."""

    fetch: int = 0
    vector: int = 8
    threads: int = 256
    inline_stats: bool = False

    def __post_init__(self):
        for value, options in (
            (self.fetch, (0, 4, 8, 16, 32)),
            (self.vector, (2, 4, 8)),
            (self.threads, (64, 128, 256, 512)),
        ):
            if type(value) is not int or value not in options:
                raise ValueError(f"Invalid launch setting {value!r}")
        if type(self.inline_stats) is not bool:
            raise ValueError("inline_stats must be boolean")

    def flags(self):
        return [
            f"-DGN_FETCH={self.fetch}",
            f"-DGN_VEC={self.vector}",
            f"-DGN_THREADS={self.threads}",
            f"-DGN_INLINE={int(self.inline_stats)}",
        ]


def _compile(arch, config):
    # Compile only the architecture selected by PyTorch. Never import a
    # pre-existing binary from the working directory or a shared cache.
    with tempfile.TemporaryDirectory(prefix="gn-silu-") as tmp:
        binary = Path(tmp) / "group_norm.so"
        include = os.environ.get("HIP_HEADERS")
        cmd = [
            "hipcc",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            "-ffp-contract=off",
            f"--offload-arch={arch}",
            *config.flags(),
        ]
        if include:
            cmd += ["-I", include]
        subprocess.run([*cmd, Path(__file__).with_suffix(".hip"), "-o", binary], check=True)
        return ct.CDLL(str(binary))


def _shape_ok(shape, groups):
    if len(shape) != 4 or groups <= 0 or min(shape) <= 0:
        return False
    n, c, height, width = shape
    spatial = height * width
    return (
        c % groups == 0
        and spatial % 8 == 0
        and (c // groups * spatial) % 512 == 0
        and n * c <= 65535
        and n * c * spatial <= 2**31 - 1
    )


class GroupNormSiLU:
    """One device's compiled operation. Construct outside the timed region.

    Use with torch.inference_mode(). Set verify=True to check every eligible
    call against the unfused reference. This intentionally synchronizes.
    """

    def __init__(self, device=None, *, verify=False, config=LaunchConfig()):
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("Building the kernel requires ROCm PyTorch and an AMD GPU")
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        if self.device.type != "cuda":
            raise ValueError("Expected a ROCm device (cuda in PyTorch)")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(self.device)
        self.arch = props.gcnArchName.split(":")[0]
        self.wave = props.warp_size
        if (self.arch, self.wave) not in {("gfx1151", 32), ("gfx942", 64)}:
            raise RuntimeError(f"Untested target {self.arch}, wave size {self.wave}")
        if type(config) is not LaunchConfig:
            raise TypeError("Expected a LaunchConfig")
        self.config = config
        self._lib = _compile(self.arch, config)
        self._run = self._lib.group_norm_silu_v1
        self._run.argtypes = (
            [ct.c_void_p] * 7 + [ct.c_int] * 4 + [ct.c_float, ct.c_int, ct.c_void_p]
        )
        self._run.restype = ct.c_int
        self.verify = verify
        self.calls = self.fallbacks = 0
        with (
            torch.cuda.device(self.device),
            torch.inference_mode(),
            torch.autocast("cuda", enabled=False),
        ):
            bits = torch.arange(65536, dtype=torch.int32, device=self.device).short()
            self._silu = F.silu(bits.view(torch.bfloat16))
            torch.cuda.current_stream().synchronize()

    def supports(self, x, norm):
        if (
            torch.is_grad_enabled()
            or torch.is_autocast_enabled("cuda")
            or type(norm) is not torch.nn.GroupNorm
            or not norm.affine
            or norm.training
            or not math.isfinite(norm.eps)
            or not 1e-38 <= norm.eps < 1e38
            or not _shape_ok(x.shape, norm.num_groups)
        ):
            return False
        c = x.shape[1]
        if norm.num_channels != c or norm.weight.shape != (c,) or norm.bias.shape != (c,):
            return False
        for t in (x, norm.weight, norm.bias):
            if (
                t.device != self.device
                or t.dtype != torch.bfloat16
                or t.layout != torch.strided
                or not t.is_contiguous()
                or t.is_neg()
            ):
                return False
        return x.data_ptr() % 16 == 0

    def __call__(self, x, norm, *, strict=False):
        if not self.supports(x, norm):
            if strict:
                raise ValueError("Unsupported inputs or execution mode for the HIP path")
            self.fallbacks += 1
            return F.silu(norm(x))
        n, c, h, w = x.shape
        g = norm.num_groups
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream()
            scratch = torch.empty(
                (n * g, 512 // self.wave, 2), device=x.device, dtype=torch.float32
            )
            stats = x.new_empty((2, n, g))
            out = torch.empty_like(x, memory_format=torch.contiguous_format)
            # Keep foreign-stream allocations alive across the asynchronous launches.
            for t in (x, norm.weight, norm.bias, self._silu):
                t.record_stream(stream)
            rc = self._run(
                x.data_ptr(),
                norm.weight.data_ptr(),
                norm.bias.data_ptr(),
                self._silu.data_ptr(),
                scratch.data_ptr(),
                stats.data_ptr(),
                out.data_ptr(),
                n,
                c,
                h * w,
                g,
                norm.eps,
                self.wave,
                stream.cuda_stream,
            )
            if rc:
                raise RuntimeError(f"HIP GroupNorm + SiLU launch failed ({rc})")
            self.calls += 1
            if self.verify:
                expected = F.silu(norm(x))
                changed = (out.view(torch.int16) != expected.view(torch.int16)).sum().item()
                if changed:
                    raise ArithmeticError(f"{changed} BF16 mismatches for {tuple(x.shape)}")
            return out
