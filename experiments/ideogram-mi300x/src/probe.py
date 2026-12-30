"""New synthetic probe for the original SDPA variants, with per-call event timings."""

import json
from statistics import median

import torch
from attn_extra import compare, probe_variants


def fixture(device, seed):
    rng = torch.Generator(device=device).manual_seed(seed)

    def draw(n, step):
        x = torch.empty_strided(
            (1, n, 18, 256), (n * step, step, 256, 1), dtype=torch.bfloat16, device=device
        )
        return x.normal_(generator=rng)

    q, k, v = draw(4224, 4608), draw(4137, 4608), draw(4137, 13824)
    q[:, 4137:].zero_()
    return q, k, v


@torch.inference_mode()
def main():
    if (
        not __debug__
        or not torch.version.hip
        or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942")
    ):
        raise RuntimeError("Expected gfx942 ROCm and assertions enabled")
    names = ["full", "split", "padded"]
    print(json.dumps(dict(torch=torch.__version__, hip=torch.version.hip, synthetic=True)))
    for seed in range(13, 17):
        inputs = fixture("cuda:0", seed)
        variants = probe_variants(*inputs)
        ref = variants["full"]()
        checks = {name: compare(variants[name](), ref, 4096) for name in names}
        for _ in range(3):
            for name in names:
                variants[name]()
        pairs = {
            name: [
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for _ in range(13)
            ]
            for name in names
        }
        for events in pairs.values():
            for start, end in events:
                start.record()
                end.record()
        torch.cuda.synchronize()
        for i in range(13):
            j = i % 3
            order = names[j:] + names[:j]
            for name in reversed(order) if i % 2 else order:
                start, end = pairs[name][i]
                start.record()
                variants[name]()
                end.record()
        torch.cuda.synchronize()
        for name in names:
            samples = [a.elapsed_time(b) for a, b in pairs[name]]
            print(
                json.dumps(
                    dict(
                        name=name,
                        seed=seed,
                        samples_ms=samples,
                        median_ms=median(samples),
                        **checks[name],
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
