"""Screen launch settings without changing the GroupNorm reduction order."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from rocm_diffusion_kernels import GroupNormSiLU, LaunchConfig

# Keep the first entry as the control. No shape ever borrows a timing from a different shape.
OPTIONS = [LaunchConfig()] + [
    LaunchConfig(*args)
    for args in (
        (4, 8, 256),
        (8, 8, 256),
        (16, 8, 256),
        (32, 8, 256),
        (8, 4, 128),
        (8, 4, 256),
        (16, 4, 256),
        (16, 8, 128),
        (16, 8, 512),
        (8, 2, 256),
        (8, 8, 64, True),
        (16, 8, 128, True),
        (16, 4, 256, True),
    )
]


def distinct(options, wave):
    """Skip explicit fetch settings that duplicate the device default."""
    seen = set()
    for index, cfg in enumerate(options):
        resolved = (
            cfg.fetch or (8 if wave == 32 else 16),
            cfg.vector,
            cfg.threads,
            cfg.inline_stats,
        )
        if resolved not in seen:
            seen.add(resolved)
            yield index, cfg


def pick(times):
    """Require a win over the control in both orders at this exact shape."""
    if len(times) != 2 or any("0" not in t for t in times):
        raise ValueError("missing control")
    common = set(times[0]).intersection(times[1])
    passing = []
    for key in common - {"0"}:
        ratios = [median(t[key]) / median(t["0"]) for t in times]
        if max(ratios) < 0.99:
            passing.append((sum(ratios), key))
    return min(passing)[1] if passing else "0"


@torch.inference_mode()
def screen(shapes, output, options=OPTIONS):
    torch.manual_seed(321)
    ops = {}
    report = dict(configs={}, shapes={}, rejected={})
    wave = torch.cuda.get_device_properties(torch.cuda.current_device()).warp_size
    for i, cfg in distinct(options, wave):
        key = str(i)
        op = GroupNormSiLU(config=cfg, verify=True)
        for num in (1e-6, 1e-5):
            m = torch.nn.GroupNorm(32, 64, eps=num, device="cuda", dtype=torch.bfloat16).eval()
            m.weight.normal_()
            m.bias.normal_()
            probe = torch.randn(2, 64, 48, 48, device="cuda", dtype=torch.bfloat16)
            try:
                for x in (probe, probe * 0.001 + 0.5):
                    op(x, m, strict=True)
            except ArithmeticError as exc:
                if i == 0:
                    raise
                report["rejected"][key] = str(exc)
                break
        else:
            op.verify = False
            ops[key] = op
            report["configs"][key] = asdict(cfg)
    report["arch"] = ops["0"].arch
    report["torch"] = torch.__version__
    for c, size in shapes:
        x = torch.randn(1, c, size, size, device="cuda", dtype=torch.bfloat16)
        m = torch.nn.GroupNorm(32, c, eps=1e-6, device=x.device, dtype=x.dtype).eval()
        m.weight.normal_()
        m.bias.normal_()
        ref = F.silu(m(x))
        times = []
        for order in (list(ops), list(reversed(ops))):
            samples = {}
            for key in order:
                data = []
                for i in range(15):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    got = ops[key](x, m, strict=True)
                    torch.cuda.synchronize()
                    if i >= 5:
                        data.append((perf_counter() - start) * 1000)
                    if not torch.equal(got.view(torch.int16), ref.view(torch.int16)):
                        if key == "0":
                            raise ArithmeticError("Default configuration changed output")
                        report["rejected"][key] = f"mismatch at {c} x {size}"
                        break
                else:
                    samples[key] = data
            times.append(samples)
        label = f"{c}x{size}"
        report["shapes"][label] = {"ms": times}
    # A mismatch anywhere disqualifies a config everywhere.
    for name, row in report["shapes"].items():
        clean = [{k: v for k, v in run.items() if k not in report["rejected"]} for run in row["ms"]]
        row["winner"] = pick(clean)
        print(name, row["winner"], flush=True)
    with output.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    screen(
        [
            (512, 64),
            (512, 128),
            (512, 256),
            (256, 256),
            (256, 512),
            (128, 512),
            (128, 1024),
            (256, 1024),
        ],
        args.output,
    )
