"""Compare real, local Diffusers VAE checkpoints. No network access needed."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import diffusers
import torch

from rocm_diffusion_kernels import GroupNormSiLU
from rocm_diffusion_kernels.decoder import fused_decoder


def load_vae(path):
    config = json.loads((path / "config.json").read_text())
    cls = {
        "AutoencoderKL": diffusers.AutoencoderKL,
        "AutoencoderKLFlux2": diffusers.AutoencoderKLFlux2,
    }[config["_class_name"]]
    weights = path / "diffusion_pytorch_model.safetensors"
    variant = None
    if not weights.exists():
        variant = "fp16"
        weights = path / "diffusion_pytorch_model.fp16.safetensors"
    digest = sha256()
    with weights.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    vae = cls.from_pretrained(
        str(path),
        torch_dtype=torch.bfloat16,
        variant=variant,
        local_files_only=True,
        use_safetensors=True,
    )
    return vae.eval().to("cuda"), digest.hexdigest()


def rgb(x):
    return (x.float() / 2 + 0.5).clamp(0, 1).mul(255).round().byte()


def check(got, ref):
    if got.shape != ref.shape or got.dtype != torch.bfloat16 or ref.dtype != got.dtype:
        raise AssertionError("Unexpected decoder output shape or dtype")
    if not torch.isfinite(ref).all():
        raise ArithmeticError("Nonfinite baseline")
    raw = (got.view(torch.int16) != ref.view(torch.int16)).sum().item()
    pixels = (rgb(got) != rgb(ref)).any(dim=1).sum().item()
    if raw or pixels:
        raise ArithmeticError(f"{raw} changed BF16 elements, {pixels} changed RGB pixels")


def latents(vae, size, image, seed):
    if image:
        from PIL import Image
        import numpy as np

        with Image.open(image) as img:
            pixels = np.array(img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS))
        x = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()[None].float() / 127.5 - 1
    else:
        # An input with edges, gradients and fine structure. No private assets.
        v = torch.linspace(-1, 1, size)
        y, u = torch.meshgrid(v, v, indexing="ij")
        x = torch.stack((u, torch.sin(31 * y), torch.sign(u * y)))[None]
    z = vae.encode(x.to("cuda", torch.bfloat16)).latent_dist.mode().contiguous()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    return [z, torch.randn(z.shape, generator=rng).to(z)]


def run_case(vae, op, size, args):
    zs = latents(vae, size, args.image, args.seed)

    def decode(z):
        return vae.decode(z, return_dict=False)[0]

    refs = [decode(z) for z in zs]
    op.verify = True
    op.calls = op.fallbacks = 0
    with fused_decoder(vae, op):
        for z, ref in zip(zs, refs):
            check(decode(z), ref)
    if not op.calls:
        raise AssertionError("No HIP launches, refusing to record a speedup")
    report = dict(
        size=size,
        latents=len(zs),
        audited_pairs=op.calls,
        fallbacks=op.fallbacks,
        changed_raw=0,
        changed_pixels=0,
        timings_ms=[],
    )
    op.verify = False
    if args.check_only:
        # Verify the no-audit fast path as well as the restored model.
        with fused_decoder(vae, op):
            for z, ref in zip(zs, refs):
                check(decode(z), ref)
        check(decode(zs[0]), refs[0])
        return report
    for order in (("torch", "hip"), ("hip", "torch")):
        record = {}
        for name in order:
            ctx = fused_decoder(vae, op) if name == "hip" else nullcontext()
            times = []
            with ctx:
                for i in range(args.warmups + args.runs):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    out = decode(zs[0])
                    torch.cuda.synchronize()
                    elapsed = 1000 * (perf_counter() - start)
                    if i >= args.warmups:
                        times.append(elapsed)
                    check(out, refs[0])
            record[name] = times
        report["timings_ms"].append(record)
    for name in ("torch", "hip"):
        values = [ms for run in report["timings_ms"] for ms in run[name]]
        report[name + "_ms"] = median(values)
    report["speedup"] = report["torch_ms"] / report["hip_ms"]
    return report


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "vae", type=Path, nargs="+", help="Local VAE directories with config.json and safetensors"
    )
    p.add_argument("--size", type=int, nargs="+", default=[512, 1024])
    p.add_argument("--image", type=Path)
    p.add_argument("--check-only", action="store_true", help="Verify both latents without timing")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.size) <= 0 or any(s % 8 for s in args.size) or args.runs < 1 or args.warmups < 0:
        p.error("Use positive sizes divisible by 8, positive runs and nonnegative warmups")
    op = GroupNormSiLU()
    data = dict(
        check_only=args.check_only,
        arch=op.arch,
        wave=op.wave,
        torch=torch.__version__,
        hip=torch.version.hip,
        diffusers=diffusers.__version__,
        warmups=args.warmups,
        runs=args.runs,
        seed=args.seed,
        image_sha256=sha256(args.image.read_bytes()).hexdigest() if args.image else None,
        models=[],
    )
    with args.output.open("x") as f:
        for path in args.vae:
            vae, digest = load_vae(path)
            model = dict(weights=digest, architecture=type(vae).__name__, results=[])
            data["models"].append(model)
            for size in args.size:
                row = run_case(vae, op, size, args)
                model["results"].append(row)
                print(
                    digest[:12],
                    size,
                    {k: v for k, v in row.items() if k != "timings_ms"},
                    flush=True,
                )
                f.seek(0)
                json.dump(data, f, indent=2)
                f.truncate()
                f.flush()
            del vae


if __name__ == "__main__":
    main()
