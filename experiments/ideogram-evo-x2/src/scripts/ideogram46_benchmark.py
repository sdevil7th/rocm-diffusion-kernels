"""Offline single-GPU Ideogram 4.6 BF16 benchmark. Run each configuration in a new process."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import time

from PIL import Image

MODEL = "ideogram-ai/Ideogram-4.6-dev"
REVISION = "3293483fef40536b15b2edbb9696ecb870432493"
# Input of the published 1024² reference, https://github.com/sayakpaul/ideogram46-b200
POSTER = ('A vintage travel poster of a red sailboat under the stars, bold cream lettering reads "NORTH SEA", '
          'navy blue and amber screen print on textured paper.')
SCENE = "A lighthouse in a snowstorm."
EDIT = "Make the sails green"
CASES = {
    "small": (512, 512), "small-four": (512, 512), "poster": (1024, 1024),
    "pair": (1024, 1024), "mixed": (1024, 1024), "wide": (1536, 1024),
    "large": (2048, 2048), "guided": (768, 512), "edit": (1024, 1024), "edit-new": (768, 768),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def workload(case, reference):
    width, height = CASES[case]
    prompts = [POSTER]
    references = None
    if case in ("edit", "edit-new"):
        if reference is None:
            raise ValueError("Editing needs --reference pointing to the same source PNG for all runs.")
        with Image.open(reference, formats=["PNG"]) as source:
            references = [[source.convert("RGB")]]
        prompts = [EDIT]
        if case == "edit-new":
            references.append([])
            prompts.append(SCENE)
    elif reference is not None:
        raise ValueError("Only edit and edit-new take --reference.")
    elif case == "mixed":
        prompts.append(SCENE)
    return dict(width=width, height=height, prompt=prompts, reference_images=references,
                num_images_per_prompt={"pair": 2, "small-four": 4}.get(case, 1), num_inference_steps=12,
                guidance_scale=1.5 if case == "guided" else 1.0, negative_prompt="")


def measure(pipe, kwargs, generator, gpu, warmups, runs):
    """Time complete, synchronized calls. Construct the fresh generator before the clock."""
    samples, hashes = [], []
    first = None
    batch = len(kwargs["prompt"]) * kwargs["num_images_per_prompt"]
    for index in range(warmups + runs):
        rng = generator()
        gpu.synchronize()
        if index == warmups:
            gpu.reset_peak_memory_stats()
        start = time.perf_counter()
        images = pipe(**kwargs, generator=rng).images
        gpu.synchronize()
        elapsed = time.perf_counter() - start
        if len(images) != batch or any(im.size != (kwargs["width"], kwargs["height"]) for im in images):
            raise RuntimeError("Unexpected output count or size.")
        if index == 0:
            first = elapsed
            print(f"First call {first:.4f} s", flush=True)
        if index >= warmups:
            samples.append(elapsed)
            hashes.append([digest(im.tobytes()) for im in images])
    return images, dict(first_s=first, warmups=warmups, measured_hashes=hashes, samples_s=samples, median_s=statistics.median(samples),
                        stdev_s=statistics.stdev(samples) if runs > 1 else None,
                        peak_allocated_bytes=gpu.max_memory_allocated(), peak_reserved_bytes=gpu.max_memory_reserved())


def compare_run(directory, baseline, images):
    from scripts.ideogram46_compare import compare

    differences = []
    for index, image in enumerate(images):
        with Image.open(directory / f"{index}.png", formats=["PNG"]) as ref:
            if digest(ref.tobytes()) != baseline["rgb_sha256"][index]:
                raise ValueError("Baseline PNG differs from its recorded RGB hash.")
            differences.append(compare(ref, image))
    return differences


def check_baseline(baseline, inputs, versions, props, hip):
    if (baseline["inputs"] != inputs or baseline["mode"] != "eager" or baseline["attention"] != "sdpa"
            or baseline["versions"] != versions or baseline["gpu"] != props.name
            or baseline["arch"] != props.gcnArchName or baseline["hip"] != hip):
        raise ValueError("Baseline inputs, runtime or accelerator differ.")


def all_exact(result, reference):
    expected = reference["rgb_sha256"]
    for report in (result, reference):
        rows = report["timing"]["measured_hashes"]
        if not rows or len(rows) != len(report["timing"]["samples_s"]) or any(row != expected for row in rows):
            return False
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="poster")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--mode", choices=["eager", "compiled", "native-rms", "decoder"], default="eager")
    parser.add_argument("--attention", choices=["sdpa", "aiter", "fused"], default="sdpa")
    parser.add_argument("--static", action="store_true", help="Specialize compilation to fixed shapes.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True, help="Must be a new directory.")
    parser.add_argument("--baseline", type=Path, help="An earlier eager SDPA result directory.")
    parser.add_argument("--require-exact", action="store_true", help="Fail if any measured RGB output differs.")
    args = parser.parse_args(argv)
    if args.require_exact and not args.baseline:
        parser.error("--require-exact needs --baseline.")
    if args.warmups < 1 or args.runs < 1 or (args.static and args.mode == "eager"):
        parser.error("Use positive warmups and runs. --static requires compilation.")
    if args.output.exists():
        parser.error("Refusing to overwrite results.")
    kwargs = workload(args.case, args.reference)

    import torch
    from diffusers import Ideogram46Pipeline, Ideogram46Transformer2DModel
    from inspect import getfile
    from scripts.ideogram46_optimize import optimize

    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose exactly one ROCm accelerator.")
    args.output.mkdir(mode=0o700, parents=True)
    props = torch.cuda.get_device_properties(0)
    versions = {name: version(name) for name in ("torch", "torchvision", "transformers", "diffusers", "accelerate")}
    for cls in (Ideogram46Pipeline, Ideogram46Transformer2DModel):
        versions[cls.__name__ + "_sha256"] = digest(Path(getfile(cls)).read_bytes())
    print(f"{props.name} {versions}", flush=True)
    start = time.perf_counter()
    pipe = Ideogram46Pipeline.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
                                              use_safetensors=True, dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    torch.cuda.synchronize()
    load = time.perf_counter() - start

    def generator():
        return torch.Generator(device="cuda").manual_seed(args.seed)

    # Reproduce prepare_latents with a separate RNG outside timing. Keep the
    # pipeline's own noise generation inside every measured call.
    stride = pipe.vae_scale_factor * pipe.patch_size
    noise = pipe.prepare_latents(
        len(kwargs["prompt"]) * kwargs["num_images_per_prompt"],
        (kwargs["width"] // stride) * (kwargs["height"] // stride),
        pipe.transformer.config.in_channels, torch.float32, torch.device("cuda"), generator(),
    )
    inputs = dict(model=MODEL, revision=REVISION, dtype="bfloat16", seed=args.seed,
                  noise_sha256=digest(noise.cpu().numpy().tobytes()),
                  reference_sha256=digest(args.reference.read_bytes()) if args.reference else None,
                  **{k: v for k, v in kwargs.items() if k != "reference_images"})
    del noise
    if args.baseline:
        baseline = json.loads((args.baseline / "result.json").read_text())
        check_baseline(baseline, inputs, versions, props, torch.version.hip)
    torch.compiler.reset()
    with (torch.inference_mode(), torch._inductor.utils.fresh_inductor_cache(),
          torch._dynamo.config.patch(error_on_recompile=True),
          torch.fx.experimental._config.patch(use_duck_shape=False)):
        optimize(pipe, mode=args.mode, attention=args.attention, dynamic=not args.static)
        images, timing = measure(pipe, kwargs, generator, torch.cuda, args.warmups, args.runs)
    result = dict(case=args.case, mode=args.mode, attention=args.attention, static=args.static, inputs=inputs,
                  gpu=props.name, arch=props.gcnArchName, hip=torch.version.hip, versions=versions, load_s=load,
                  timing=timing, rgb_sha256=[digest(im.tobytes()) for im in images])
    for i, image in enumerate(images):
        image.save(args.output / f"{i}.png")
    if args.baseline:
        result["vs_eager"] = compare_run(args.baseline, baseline, images)
        result["all_measured_pixels_exact"] = all_exact(result, baseline)
        if (baseline["timing"]["warmups"] == args.warmups
                and len(baseline["timing"]["samples_s"]) == args.runs):
            result["median_speedup"] = baseline["timing"]["median_s"] / timing["median_s"]
    report = json.dumps(result, indent=2, allow_nan=False)
    (args.output / "result.json").write_text(report + "\n")
    print(report)
    if args.require_exact and not result["all_measured_pixels_exact"]:
        raise SystemExit("Measured RGB pixels differ. Images and metrics retained.")


if __name__ == "__main__":
    main()
