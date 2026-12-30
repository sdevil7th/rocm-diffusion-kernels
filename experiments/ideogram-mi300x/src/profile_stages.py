"""One untimed, independent full request to locate the remaining time."""

import time

import torch


def measure_stages(pipe, engine, kw, generator, expected_rgb, hashes):
    events = {}
    hooks = []
    for name, module in [
        ("encode", pipe.text_encoder),
        ("denoise", pipe.transformer),
        ("decode", pipe.vae.decoder),
    ]:
        pairs = events[name] = []

        def before(m, items, pairs=pairs):
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            pairs.append((a, b))
            a.record()

        def after(m, items, out, pairs=pairs):
            pairs[-1][1].record()

        hooks.append(module.register_forward_pre_hook(before))
        hooks.append(module.register_forward_hook(after))
    try:
        engine.reset()
        rng = generator()
        torch.cuda.synchronize()
        start = time.monotonic()
        outputs = pipe(**kw, generator=rng).images
        torch.cuda.synchronize()
        wall = time.monotonic() - start
        engine.validate(12)
        if hashes(outputs) != expected_rgb or len(events["denoise"]) != 12:
            raise RuntimeError("Profile replay changed the poster or step count")
        return dict(
            wall_s=wall,
            device_ms={key: [a.elapsed_time(b) for a, b in pairs] for key, pairs in events.items()},
            steps=engine.steps,
        )
    finally:
        for h in hooks:
            h.remove()
