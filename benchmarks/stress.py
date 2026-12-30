"""Check BF16 bit patterns for scales that can hide rounding errors."""

import argparse

import torch

from rocm_diffusion_kernels import GroupNormSiLU


@torch.inference_mode()
def stress(op, trials):
    shapes = [
        (32, 16, 32),
        (128, 64, 64),
        (128, 80, 96),
        (32, 64, 64),
        (256, 128, 128),
        (512, 128, 128),
    ]
    torch.manual_seed(20261230)
    for c, h, w in shapes:
        for i in range(trials):
            norm = torch.nn.GroupNorm(
                32, c, eps=1e-5 if i % 2 else 1e-6, device="cuda", dtype=torch.bfloat16
            ).eval()
            norm.weight.normal_()
            norm.bias.normal_()
            x = torch.randn((1, c, h, w), device="cuda", dtype=torch.bfloat16)
            case = (i // 2) % 4
            if case == 1:
                x = x * 0.001 + 0.5
            elif case == 2:
                x = x * 10 + 30
            elif case == 3:
                x = x * 0.0001
            op(x, norm, strict=True)
        print(f"{trials} exact comparisons at C={c}, H={h}, W={w}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=128)
    args = parser.parse_args()
    if args.trials <= 0:
        parser.error("trials must be positive")
    stress(GroupNormSiLU(verify=True), args.trials)
