"""Standalone layer latency including PyTorch dispatch, allocations and HIP launches."""

from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from rocm_diffusion_kernels import GroupNormSiLU


@torch.inference_mode()
def main():
    op = GroupNormSiLU()
    torch.manual_seed(162)
    print(f"{op.arch} | torch {torch.__version__}")
    print("channels size torch_ms hip_ms speedup")
    for channels, size in [(512, 64), (512, 128), (256, 256), (128, 512), (128, 1024)]:
        x = torch.randn((1, channels, size, size), dtype=torch.bfloat16, device="cuda")
        norm = torch.nn.GroupNorm(32, channels, eps=1e-6, device="cuda", dtype=x.dtype).eval()
        norm.weight.normal_()
        norm.bias.normal_()
        ref = F.silu(norm(x))
        calls = {"torch": lambda: F.silu(norm(x)), "hip": lambda: op(x, norm, strict=True)}
        times = {key: [] for key in calls}
        for order in (calls, reversed(calls)):
            for key in order:
                for i in range(15):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    output = calls[key]()
                    torch.cuda.synchronize()
                    if i >= 5:
                        times[key].append((perf_counter() - start) * 1000)
                    if not torch.equal(output.view(torch.int16), ref.view(torch.int16)):
                        raise ArithmeticError(f"{key} mismatch at {tuple(x.shape)}")
        stock, hip = median(times["torch"]), median(times["hip"])
        print(channels, size, f"{stock:.5f} {hip:.5f} {stock / hip:.3f}", flush=True)


if __name__ == "__main__":
    main()
