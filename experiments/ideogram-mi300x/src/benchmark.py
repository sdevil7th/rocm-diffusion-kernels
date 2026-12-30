"""Run one independent, offline Ideogram benchmark process."""

import hashlib
import json
import sys
from pathlib import Path

import inputs as run
import numpy as np
import step_proof
import torch
from PIL import Image
from profile_stages import measure_stages

ROOT = Path("results")


def read(p):
    return json.loads(Path(p).read_text())


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


class Mismatch(ValueError):
    pass


def stamp(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def stock_hooks(pipe, steps):
    def begin(module, inputs):
        steps.append(0)

    def hook(i):
        def record(module, inputs):
            if not steps or steps[-1] != i:
                raise RuntimeError("Stock layer sequence changed")
            steps[-1] += 1

        return record

    return [pipe.transformer.register_forward_pre_hook(begin)] + [
        b.register_forward_pre_hook(hook(i)) for i, b in enumerate(pipe.transformer.layers)
    ]


def validate_output(ims):
    if any(im.mode != "RGB" or im.size != (1024, 1024) for im in ims):
        raise RuntimeError("Unexpected image format")
    return [hashlib.sha256(im.tobytes()).hexdigest() for im in ims]


def differences(im, path, expected):
    # Always outside the timed region. The archived files are read only as checks.
    with Image.open(path) as ref:
        if validate_output([ref]) != [expected]:
            raise ValueError("Corrupt reference image")
        delta = np.abs(np.asarray(im, dtype=np.int16) - np.asarray(ref, dtype=np.int16))
    return dict(pixels=int((delta != 0).any(axis=-1).sum()), max_channel=int(delta.max()))


def panel(pipe, engine, root, tag, stock=None):
    dest = root / tag
    dest.mkdir()
    steps = []
    hooks = stock_hooks(pipe, steps) if engine is None else []
    rows = {}
    try:
        for k in ["main", "pair"] + [t for t in run.M["cases"] if t not in ("main", "pair")]:
            warm, count = (5, 10) if k == "main" else (0, 1)
            steps.clear()
            if engine:
                engine.reset()
            kw, g = run.kwargs(k)
            ims, t = run.bench.measure(pipe, kw, g, torch.cuda, warm, count)
            if engine:
                engine.validate(12 * (warm + count))
            actual = list(engine.steps if engine else steps)
            assert actual == [34] * (12 * (warm + count))
            rgb = validate_output(ims)
            assert t["measured_hashes"] == [rgb] * count and t["warmup_hashes"] == [rgb] * warm
            rows[k] = dict(rgb=rgb, steps=actual, timing=t, pixel_comparison=[])
            for i, im in enumerate(ims):
                name = f"{k}{i}.png"
                im.save(dest / name)
                checks = {"matches_archive": rgb[i] == run.M["cases"][k]["original"][i]}
                if stock is not None:
                    checks["stock"] = differences(im, root / "stock" / name, stock[k]["rgb"][i])
                rows[k]["pixel_comparison"].append(checks)
            dump(dest / "results.json", rows)
            print(tag, k, t["median_s"], "frozen", rgb == run.M["cases"][k]["original"], flush=True)
            if stock is not None and rgb != stock[k]["rgb"]:
                raise Mismatch(f"Current stock RGB mismatch for {tag}/{k}")
    finally:
        for hook in hooks:
            hook.remove()
    return rows


def raw_panel(pipe, e, tag, reference):
    records = {}
    raw = []
    old = pipe.vae.decode

    def capture(z, *a, **kw):
        value = old(z, *a, **kw)
        result = value.sample if hasattr(value, "sample") else value[0]
        if not torch.isfinite(result).all() or not torch.isfinite(z).all():
            raise ArithmeticError("nonfinite data")
        assert result.dtype == z.dtype == torch.bfloat16
        raw.append((stamp(z), stamp(result)))
        return value

    pipe.vae.decode = capture
    steps = []
    predictions = []
    hooks = [] if e else stock_hooks(pipe, steps)
    hooks.append(pipe.transformer.register_forward_hook(step_proof.capture(predictions)))
    try:
        for key in ["main", "pair"] + [t for t in run.M["cases"] if t not in ("main", "pair")]:
            raw.clear()
            predictions.clear()
            steps.clear()
            if e:
                e.reset()
            args, rng = run.kwargs(key)
            images = pipe(**args, generator=rng()).images
            if e:
                e.validate(12)
            visits = list(e.steps if e else steps)
            assert visits == [34] * 12 and len(predictions) == 12
            ((inp, dec),) = raw
            r = records[key] = dict(
                predictions=list(predictions),
                input=inp,
                decoded=dec,
                rgb=validate_output(images),
                steps=visits,
            )
            if r["rgb"] != reference[key]["rgb"]:
                raise ValueError(f"{key} RGB changed")
            if tag != "stock" and r != read(ROOT / "stock-raw.json")[key]:
                raise ValueError(f"{key} step output, VAE input or VAE output changed")
            dump(ROOT / (tag + "-raw.json"), records)
    finally:
        pipe.vae.decode = old
        for h in hooks:
            h.remove()


@torch.inference_mode()
def main(tag):
    if not __debug__ or tag not in ("stock", "stock-repeat", "final1", "repeat"):
        raise ValueError("Use run.sh with Python assertions enabled")
    pipe = run.load()
    if tag == "stock":
        data = panel(pipe, None, ROOT, tag)
        raw_panel(pipe, None, tag, data)
        return
    stock = read(ROOT / "stock/results.json")
    if tag == "stock-repeat":
        panel(pipe, None, ROOT, tag, stock)
        raw_panel(pipe, None, tag, stock)
        return
    import text_only
    from adapters import Policy
    from winner import Winner

    from rocm_diffusion_kernels.decoder import fused_decoder

    e = Winner(pipe)
    text_only.install(pipe)
    text_only.rgb_fast(pipe)
    op = Policy("decoder-settings.json", True)
    with fused_decoder(pipe.vae, op):
        e.reset()
        kw, rng = run.kwargs("main")
        images = pipe(**kw, generator=rng()).images
        e.validate(12)
        if (
            e.checks != read("final1-kernels.json")
            or e.mod_bank
            or validate_output(images) != stock["main"]["rgb"]
        ):
            raise Mismatch("Poster audit failed")
        dump(ROOT / (tag + "-kernels.json"), e.checks)
        e.audit = False
        e.graph(e.layers)
        raw_panel(pipe, e, tag, stock)
        if not op.calls:
            raise Mismatch("No decoder kernels ran")
        dump(ROOT / (tag + "-pairs.json"), dict(checked=op.calls, fallback=op.fallbacks))
        op.verify = False
        panel(pipe, e, ROOT, tag, stock)
        dump(
            ROOT / (tag + "-profile.json"),
            measure_stages(pipe, e, kw, rng, stock["main"]["rgb"], validate_output),
        )


if __name__ == "__main__":
    main(sys.argv[1])
