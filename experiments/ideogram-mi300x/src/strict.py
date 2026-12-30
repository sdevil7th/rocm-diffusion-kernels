"""Single GPU, serial 12-step BF16. All activations are recomputed for each request."""

import ctypes
import json
import statistics
from pathlib import Path

import gemm
import norm
import torch
import torch.nn.functional as F
from scripts.ideogram46_optimize import fuse_projections

P, I = ctypes.c_void_p, ctypes.c_int
roi = ctypes.CDLL(str(Path("librotate.so").resolve()))
roi.rotate.argtypes = [P] * 7 + [ctypes.c_float, I, I, I, P]
act = ctypes.CDLL(str(Path("libkernels.so").resolve()))
act.gate.argtypes = [P, P, P, I, P]
BF = torch.bfloat16


def gate(x, table):
    assert x.is_contiguous() and x.dtype == BF and x.size(-1) == 24576
    y = x.new_empty((*x.shape[:-1], 12288))
    rc = act.gate(
        x.data_ptr(),
        y.data_ptr(),
        table.data_ptr(),
        x.numel() // 24576,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError("HIP gate failed")
    return y


def heads(x, wq, wk, c, s, eps):
    b, n, _ = x.shape
    p = (n + 127) // 128 * 128
    assert x.shape == (b, n, 13824) and b in (1, 2) and 4000 < n < 4500
    assert c.shape == s.shape == (b, n, 256) and wq.shape == wk.shape == (256,)
    c, s = c.contiguous(), s.contiguous()
    items = [x, wq, wk, c, s]
    assert all(
        t.is_contiguous() and t.is_cuda and t.dtype == BF and t.data_ptr() % 8 == 0 for t in items
    )
    q = x.new_empty((b, p, 18, 256))
    k = x.new_empty((b, n, 18, 256))
    v = x[..., 9216:].view(b, n, 18, 256)
    rc = roi.rotate(
        *[t.data_ptr() for t in items],
        q.data_ptr(),
        k.data_ptr(),
        eps,
        b,
        n,
        p,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError("HIP rotation failed")
    return q, k, v


def millis(fn, n):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(n + 1)]
    for _ in range(2):
        fn()
    events[0].record()
    for j in range(n):
        fn()
        events[j + 1].record()
    events[-1].synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))


def same_bits(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype == BF
        and torch.equal(a.view(torch.int16), b.view(torch.int16))
    )


def tune(x, w, wt, key):
    m, n, k = key
    reference = F.linear(x, w)
    choices = []
    for fmt in (0, 1):
        weights = (w, wt)[fmt]
        plan = gemm.Plan(m, n, k, fmt)
        if plan.count == 0:
            continue
        contenders = []
        for i in range(plan.count):
            fn = lambda: plan.run(x, weights, i)
            try:
                y = fn()
            except RuntimeError:
                continue
            if not same_bits(y, reference):
                continue
            contenders.append((millis(fn, 4), i))
        for _, i in sorted(contenders)[:6]:
            fn = lambda: plan.run(x, weights, i)
            if same_bits(fn(), reference):
                choices.append((millis(fn, 15), fmt, i))
        plan.close()
    choices.append((millis(lambda: F.linear(x, w), 15), -1, -1))
    best = min(choices)
    print("PLAN", key, best, "ordinary", choices[-1][0], flush=True)
    return best


class Engine:
    def __init__(self, pipe, mode, strict, graph=False):
        self.mode = mode
        self.strict = strict
        self.use_graph = graph
        self.plans = {}
        self.table = F.silu(torch.arange(65536, device="cuda", dtype=torch.int32).short().view(BF))
        self.wts = []
        self.db = Path("plans.json")
        self.entries = json.loads(self.db.read_text()) if self.db.exists() else {}
        self.stream = torch.cuda.Stream()
        self.reset()
        self.graphs = {}
        self.seen = {}
        for i, b in enumerate(pipe.transformer.layers):
            fuse_projections(b)
            a, ff = b.attention, b.feed_forward
            weights = [a.qkv_weight, a.to_out[0].weight, ff.gate_up_weight, ff.w2.weight]
            assert all(t.dtype == BF for t in weights)
            self.wts.append([(w, gemm.tile(w) if mode != "plain" else None) for w in weights])
            b.forward = self.patch(b, i)
        pipe.transformer.register_forward_pre_hook(self.begin, with_kwargs=True)
        if graph:
            self.graph(pipe.transformer.layers)

    def reset(self):
        self.calls = 0
        self.steps = []
        self.step = -1
        self.blocks = 0

    def begin(self, module, args, kw):
        assert kw.get("segment_ids") is None and kw.get("reference_hidden_states") is None
        self.step = self.calls % 12
        self.calls += 1
        self.steps.append(0)

    def validate(self, n):
        assert self.calls == n and self.steps == [34] * n, (n, self.calls, self.steps)
        print("AUDIT", n, "full denoiser calls", sum(self.steps), "block executions", flush=True)

    def linear(self, x, i, j):
        w, wt = self.wts[i][j]
        if wt is None:
            return F.linear(x, w)
        n, k = w.shape
        m = x.numel() // k
        key = (m, n, k)
        if key not in self.plans:
            tag = str(key)
            if tag not in self.entries:
                self.entries[tag] = tune(x, w, wt, key)
                self.db.write_text(json.dumps(self.entries, indent=2))
            _, fmt, idx = self.entries[tag]
            if fmt == -1:
                self.plans[key] = None
            else:
                p = gemm.Plan(m, n, k, fmt)
                eligible = 0 <= idx < p.count
                if eligible:
                    try:
                        eligible = same_bits(p.run(x, (w, wt)[fmt], idx), F.linear(x, w))
                    except RuntimeError:
                        eligible = False
                if eligible:
                    self.plans[key] = (p, fmt, idx)
                else:
                    p.close()
                    print("Rejected historical GEMM, using torch", key, flush=True)
                    self.plans[key] = None
        call = self.plans[key]
        if call is None:
            return F.linear(x, w)
        p, fmt, idx = call
        return p.run(x, (w, wt)[fmt], idx)

    def attention(self, q, k, v, i):
        n = k.size(1)
        kt, vt = k.transpose(1, 2), v.transpose(1, 2)

        def run(z):
            return F.scaled_dot_product_attention(z.transpose(1, 2), kt, vt).transpose(1, 2)

        if self.step >= self.strict or n % 128 == 0:
            return run(q)[:, :n].contiguous()
        if self.mode == "full":
            return run(q[:, :n]).contiguous()
        pivot = n // 128 * 128
        if q.size(0) == 2:
            main = torch.cuda.current_stream()
            self.stream.wait_stream(main)
            with torch.cuda.stream(self.stream):
                suffix = run(q[:, pivot:n])
            prefix = run(q[:, :pivot])
            main.wait_stream(self.stream)
            suffix.record_stream(main)
        else:
            prefix, suffix = run(q[:, :pivot]), run(q[:, pivot:n])
        return torch.cat((prefix, suffix), 1).contiguous()

    def patch(self, b, i):
        a = b.attention

        def blk(hidden_states, attention_mask, image_rotary_emb, adaln_input):
            assert attention_mask is None and hidden_states.dtype == BF
            assert self.steps[-1] == i
            self.steps[-1] += 1
            u, g, d, h = b.adaln_modulation(adaln_input).chunk(4, -1)

            def rms(x, layer, m, r=None):
                return norm.run(x, layer.weight, m, r, layer.eps, 256)

            x = rms(hidden_states, b.attention_norm1, 1.0 + u)
            x = self.linear(x, i, 0)
            q, k, v = heads(x, a.norm_q.weight, a.norm_k.weight, *image_rotary_emb, a.norm_q.eps)
            x = self.attention(q, k, v, i)
            att = self.linear(x.flatten(2), i, 1)
            x = rms(att, b.attention_norm2, torch.tanh(g), hidden_states)
            ff = self.linear(rms(x, b.ffn_norm1, 1.0 + d), i, 2)
            if self.mode == "nogate":
                z, w = ff.chunk(2, -1)
                mid = F.silu(z) * w
            else:
                mid = gate(ff, self.table)
            out = self.linear(mid, i, 3)
            return rms(out, b.ffn_norm2, torch.tanh(h), x)

        return blk

    def graph(self, layers):
        stages = [b.forward for b in layers]
        stream = torch.cuda.Stream()

        def loop(x, c, s, t):
            for f in stages:
                x = f(x, None, (c, s), t)
            return x

        def first(x, mask, rot, t):
            assert mask is None
            live = (x, *rot, t)
            key = (tuple(x.shape), self.step >= self.strict)
            if key not in self.graphs:
                cnt = self.seen.get(key, 0)
                self.seen[key] = cnt + 1
                if cnt < 3:
                    main = torch.cuda.current_stream()
                    stream.wait_stream(main)
                    with torch.cuda.stream(stream):
                        out = loop(*live)
                    main.wait_stream(stream)
                    return out
                args = [z.clone() for z in live]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out = loop(*args)
                assert self.steps[-1] == 34
                self.graphs[key] = (graph, args, out, self.steps[-1])
            graph, args, out, blocks = self.graphs[key]
            for dst, src in zip(args, live, strict=True):
                assert dst.shape == src.shape and dst.dtype == src.dtype
                dst.copy_(src)
            graph.replay()
            self.steps[-1] = blocks
            return out

        layers[0].forward = first
        for layer in layers[1:]:
            layer.forward = lambda x, *args: x
