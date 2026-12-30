import hashlib
import statistics
import time

from PIL import Image

MODEL = "ideogram-ai/Ideogram-4.6-dev"
REVISION = "3293483fef40536b15b2edbb9696ecb870432493"
# Input of the published 1024² reference, https://github.com/sayakpaul/ideogram46-b200
POSTER = (
    'A vintage travel poster of a red sailboat under the stars, bold cream lettering reads "NORTH SEA", '
    "navy blue and amber screen print on textured paper."
)
SCENE = "A lighthouse in a snowstorm."
EDIT = "Make the sails green"
CASES = {
    "small": (512, 512),
    "small-four": (512, 512),
    "poster": (1024, 1024),
    "pair": (1024, 1024),
    "mixed": (1024, 1024),
    "wide": (1536, 1024),
    "large": (2048, 2048),
    "guided": (768, 512),
    "edit": (1024, 1024),
    "edit-new": (768, 768),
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
    return dict(
        width=width,
        height=height,
        prompt=prompts,
        reference_images=references,
        num_images_per_prompt={"pair": 2, "small-four": 4}.get(case, 1),
        num_inference_steps=12,
        guidance_scale=1.5 if case == "guided" else 1.0,
        negative_prompt="",
    )


def measure(pipe, kwargs, generator, gpu, warmups, runs):
    """Time complete, synchronized calls. Construct the fresh generator before the clock."""
    samples, hashes, warm_hashes = [], [], []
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
        if index < warmups:
            warm_hashes.append([digest(im.tobytes()) for im in images])
        if index >= warmups:
            samples.append(elapsed)
            hashes.append([digest(im.tobytes()) for im in images])
    return images, dict(
        first_s=first,
        warmups=warmups,
        warmup_hashes=warm_hashes,
        measured_hashes=hashes,
        samples_s=samples,
        median_s=statistics.median(samples),
        stdev_s=statistics.stdev(samples) if runs > 1 else None,
        peak_allocated_bytes=gpu.max_memory_allocated(),
        peak_reserved_bytes=gpu.max_memory_reserved(),
    )
