"""MI300X experiments for 4,137 rows of unmasked self-attention.

Run: python -Bu attn_extra.py heads.pt
Use an actual (q,k,v) tuple in [batch,tokens,heads,width] order. The caller
has already rounded q's allocation up to 128 rows. Only k.size(1) query rows
are real. No candidate truncates k/v or shares activations between calls.
The timed portion includes packing, slicing and combining output rows.
"""
import argparse
import json
import statistics

import torch
import torch.nn.functional as F


def _sdpa(q, k, v, bias=None):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=bias, dropout_p=0.0, is_causal=False,
    ).transpose(1, 2)


def probe_variants(q, k, v):
    """Return named fresh-forward callables. Static lengths are prepared once."""
    n = k.size(1)
    pad = q.size(1)
    pivot = n // 128 * 128
    tail = n - pivot
    assert q.ndim == 4 and q.size(0) == 1 and 0 < tail < 128 and pad == pivot + 128
    assert k.shape == v.shape == q[:, :n].shape
    assert all(t.dtype == torch.bfloat16 and t.device == q.device for t in (q, k, v))

    def partial(extra):
        a = _sdpa(q[:, :pivot], k, v)
        b = _sdpa(q[:, pivot:pivot + extra], k, v)
        return torch.cat((a, b[:, :tail]), dim=1).contiguous()

    def repair(full):
        # Write the strict suffix into a fresh SDPA output buffer. This avoids
        # reading and rewriting 4096 rows during the join. Never modify inputs.
        z = _sdpa(q, k, v)[:, :n].contiguous()
        b = _sdpa(q[:, pivot:n], k, v)
        z[:, pivot:].copy_(b)
        return z

    tests = {
        "full": lambda: _sdpa(q[:, :n], k, v).contiguous(),
        "split": lambda: partial(tail),
        "padded": lambda: _sdpa(q, k, v)[:, :n].contiguous(),
        "padded_patch": lambda: repair(True),
    }
    for extent in (64, 96, 127, 128):
        if extent > tail:
            tests["split_tail_" + str(extent)] = lambda size=extent: partial(size)

    # On some launch configurations all compute units are already occupied
    # when the partial tile starts. Try changing which workgroups finish last
    # by splitting the 18 heads rather than changing their attention windows.
    def divide_heads(h, suffix_first):
        def run(a, b):
            return _sdpa(q[:, :n, a:b], k[:, :, a:b], v[:, :, a:b])
        if suffix_first:
            r = run(h, None)
            l = run(0, h)
        else:
            l = run(0, h)
            r = run(h, None)
        return torch.cat((l, r), 2).contiguous()

    for h in (2, 4, 8, 9, 16):
        tests["head_groups_" + str(h)] = lambda h=h: divide_heads(h, False)

    # A zero additive bias is independent of the input. It can select a
    # different fused backend. Never allocate a dense Q x K mask here.
    neutral = q.new_zeros(1, 1, 1, n)
    tests["padded_bias"] = lambda: _sdpa(q, k, v, neutral)[:, :n].contiguous()
    tests["split_tail_bias"] = lambda: torch.cat((
        _sdpa(q[:, :pivot], k, v), _sdpa(q[:, pivot:n], k, v, neutral)
    ), dim=1).contiguous()

    if q.is_cuda and hasattr(torch.ops.aten, "_flash_attention_forward"):
        # cu_seqlens always record *actual* lengths. Rounded maximums are
        # dispatch hints. This tests a full tile launch with a real ragged tail.
        cu_n = torch.tensor([0, n], device=q.device, dtype=torch.int32)
        cu_tail = torch.tensor([0, tail], device=q.device, dtype=torch.int32)

        def ragged(start, maxq, maxk, pack_v=False):
            y = torch.ops.aten._flash_attention_forward.default(
                q[0, start:n], k[0], v[0].contiguous() if pack_v else v[0],
                cu_tail if start else cu_n, cu_n, maxq, maxk, 0.0, False, False
            )[0].unsqueeze(0)
            if start:
                return torch.cat((_sdpa(q[:, :start], k, v), y), 1).contiguous()
            return y.contiguous()

        tests.update({
            "ragged": lambda: ragged(0, n, n),
            "ragged_q": lambda: ragged(0, pad, n),
            "ragged_qk": lambda: ragged(0, pad, pad),
            "ragged_qk_densev": lambda: ragged(0, pad, pad, True),
            "ragged_tail": lambda: ragged(pivot, tail, n),
            "ragged_tail128": lambda: ragged(pivot, 128, n),
        })

    return tests


def compare(y, ref, pivot):
    assert y.shape == ref.shape and y.dtype == ref.dtype and y.is_contiguous()
    assert torch.isfinite(y).all()
    diff = y.view(torch.int16) != ref.view(torch.int16)
    count, prefix = diff.sum().item(), diff[:, :pivot].sum().item()
    return dict(changed=count, prefix=prefix, tail=count-prefix,
                max_abs=float((y.float() - ref.float()).abs().max()) if count else 0.0)


@torch.inference_mode()
def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("heads", nargs="?", default="heads.pt")
    arg.add_argument("--rounds", type=int, default=13)
    arg.add_argument("--seeds", type=int, default=4)
    opt = arg.parse_args()
    assert opt.rounds >= 3 and opt.seeds >= 0
    q, k, v = torch.load(opt.heads, weights_only=True, map_location="cuda:0")
    assert q.shape == (1, 4224, 18, 256) and k.shape == (1, 4137, 18, 256)
    pivot = k.size(1) // 128 * 128
    print(json.dumps({"torch": str(torch.__version__), "hip": torch.version.hip,
                      "gpu": torch.cuda.get_device_name(),
                      "strides": [list(x.stride()) for x in (q,k,v)]}), flush=True)
    variants = probe_variants(q, k, v)
    ref = variants["full"]()
    assert torch.isfinite(ref).all()
    rows = {}
    for name, fn in variants.items():
        try:
            result = fn()
        except (RuntimeError, NotImplementedError, TypeError) as exc:
            if not name.startswith("ragged"):
                raise
            print(json.dumps(dict(name=name, skipped=str(exc)[:180])), flush=True)
            continue
        rows[name] = compare(result, ref, pivot)
        for _ in range(3):
            fn()
    torch.cuda.synchronize()

    names = list(rows)
    # Round-robin with direction changes. Pre-initialize events before timing.
    events = {name: [(torch.cuda.Event(enable_timing=True),
                      torch.cuda.Event(enable_timing=True)) for _ in range(opt.rounds)]
              for name in names}
    for pairs in events.values():
        for a,b in pairs:
            a.record()
            b.record()
    torch.cuda.synchronize()
    for i in range(opt.rounds):
        j = (i*5) % len(names)
        order = names[j:] + names[:j]
        for name in reversed(order) if i%2 else order:
            a,b = events[name][i]
            a.record()
            result = variants[name]()
            b.record()
    torch.cuda.synchronize()
    for name,row in rows.items():
        samples = [a.elapsed_time(b) for a,b in events[name]]
        row.update(ms=round(statistics.median(samples), 5), seeds_exact=0,
                   seeded_changes=0)

    # Tiny tail differences need more than one test. Generate independent
    # BF16 fixtures with identical strides, including interleaved V storage.
    for seed in range(opt.seeds):
        rng = torch.Generator(device=q.device).manual_seed(13+seed)
        def sample(x):
            out = torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device)
            return out.normal_(generator=rng)
        q2, k2, v2 = map(sample, (q,k,v))
        q2[:, k.size(1):].zero_()
        other = probe_variants(q2, k2, v2)
        baseline = other["full"]()
        for name,row in rows.items():
            bad = compare(other[name](), baseline, pivot)["changed"]
            row["seeds_exact"] += int(bad == 0)
            row["seeded_changes"] += bad
    for name in sorted(names, key=lambda z: rows[z]["ms"]):
        row = rows[name]
        ok = not (row["changed"] or row["seeded_changes"])
        print(json.dumps(dict(name=name, **row, seeds=opt.seeds, tested_exact=ok)), flush=True)


if __name__ == "__main__":
    main()
