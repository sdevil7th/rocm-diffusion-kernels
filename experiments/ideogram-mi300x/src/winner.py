"""Final batch-one fast path. Fail if the archived solver or an exact check fails."""

import ctypes as ct
import json
from pathlib import Path

import actv
import catalog
import gemm
import kxvperm
import norm
import spans
import strict
import torch
import torch.nn.functional as F
from ideogram_packed import attention_packed
from mapping import Map, lookup
from pitch_impl import _pitch

P, I = ct.c_void_p, ct.c_int
lib = ct.CDLL(str(Path("libpitch.so").resolve()))
lib.pitched.argtypes = [P] * 8 + [ct.c_float, I, I, P]


def heads(x, wq, wk, c, s, eps, pitch):
    if not pitch:
        return kxvperm.heads(x, wq, wk, c, s, eps)
    n = x.size(1)
    assert x.shape == (1, n, 13824) and n in (4136, 4137, 4139) and wq.shape == wk.shape == (256,)
    assert c.shape == s.shape == (1, n, 256)
    q = x.new_empty((1, 4224, 18, 256))
    k = x.new_empty((18, pitch, 256))
    v = torch.empty_like(k)
    args = (x, wq, wk, c.contiguous(), s.contiguous(), q, k, v)
    assert all(z.is_cuda and z.dtype == torch.bfloat16 and z.is_contiguous() for z in args)
    rc = lib.pitched(
        *[z.data_ptr() for z in args], eps, n, pitch, torch.cuda.current_stream().cuda_stream
    )
    assert not rc
    return q, k[:, :n].transpose(0, 1)[None], v[:, :n].transpose(0, 1)[None]


def exact(x, y):
    if isinstance(x, tuple):
        return isinstance(y, tuple) and len(x) == len(y) and all(exact(a, b) for a, b in zip(x, y))
    return (
        x.shape == y.shape
        and x.dtype == y.dtype == torch.bfloat16
        and torch.equal(x.view(torch.int16), y.view(torch.int16))
    )


class Winner(strict.Engine):
    def __init__(self, pipe):
        self.layers = pipe.transformer.layers
        super().__init__(pipe, "packed", 12, False)
        self.entries = json.loads(Path("historical.json").read_text())
        self.targets = json.loads(Path("control.json").read_text())["plans"]
        self.mapped = {}
        self.mod_bank = {}
        self.scale_tables = None
        self.mod_orig = [b.adaln_modulation.forward for b in self.layers]
        self.setup_affine(2)
        self.audit = True
        self.checks = {}

    def verify(self, key, y, ref):
        if not exact(y, ref):
            raise ArithmeticError(
                f"{key} changed BF16 bits at step {self.step + 1}, block {self.steps[-1]}"
            )
        self.checks[key] = self.checks.get(key, 0) + 1

    def linear(self, x, i, j):
        if x.shape[:2] != (1, 4137):
            return super().linear(x, i, j)
        raw, tiled = self.wts[i][j]
        if j not in self.mapped:
            cat = catalog.Catalog(x, tiled, 1, gemm.scratch)
            sid, wg = self.targets[str(j)]
            idx = lookup(cat).get(f"1:{sid}")
            if idx is None:
                raise RuntimeError(f"hipBLASLt solver {sid} unavailable for projection {j}")
            self.mapped[j] = (Map(cat, wg), idx)
        solver, idx = self.mapped[j]
        y = solver.run(idx, x, tiled)
        if self.audit:
            self.verify(f"gemm{j}", y, super().linear(x, i, j))
        return y

    def setup_affine(self, chunk):
        self.affine = chunk
        self.aff_params = {}
        if not chunk:
            return
        if self.scale_tables is None:
            self.scale_tables = spans.tables()
        for start in range(0, 34, chunk):
            group = [b.adaln_modulation for b in self.layers[start : start + chunk]]
            self.aff_params[start] = (
                torch.cat([m.weight for m in group], 0),
                torch.cat([m.bias for m in group], 0),
                len(group),
            )

    def prepared_mod(self, i, t):
        assert t.shape[:2] == (1, 1)
        start = i // self.affine * self.affine
        w, b, size = self.aff_params[start]
        if i == start:
            raw = F.linear(t, w, b)
            ready = spans.scales(raw, self.scale_tables)
            self.mod_bank[start] = ready.chunk(size, -1), raw.chunk(size, -1) if self.audit else None
        ready, raw = self.mod_bank[start]
        parts = ready[i - start].chunk(4, -1)
        if self.audit:
            orig = self.mod_orig[i](t)
            self.verify("mod", raw[i - start], orig)
            u, g, d, h = orig.chunk(4, -1)
            self.verify("scales", parts, (1.0 + u, torch.tanh(g), 1.0 + d, torch.tanh(h)))
        if i + 1 == start + size:
            del self.mod_bank[start]
        return parts

    def patch(self, b, i):
        ordinary = super().patch(b, i)
        a = b.attention

        def block(hidden_states, attention_mask, image_rotary_emb, adaln_input):
            hidden = hidden_states
            if hidden.size(0) != 1 or hidden.size(1) not in (4136, 4137, 4139):
                return ordinary(hidden, attention_mask, image_rotary_emb, adaln_input)
            assert attention_mask is None and hidden.dtype == torch.bfloat16
            assert self.steps[-1] == i
            self.steps[-1] += 1
            u, g, d, h = self.prepared_mod(i, adaln_input)

            def rms(x, layer, m, r=None):
                return norm.run(x, layer.weight, m, r, layer.eps, 256)

            x = rms(hidden, b.attention_norm1, u)
            projected = self.linear(x, i, 0)
            args = (projected, a.norm_q.weight, a.norm_k.weight, *image_rotary_emb, a.norm_q.eps)
            q, k, v = heads(*args, 4144)
            n = k.shape[1]
            y = q.new_empty((1, n, 18, 256))
            _pitch[(594,)](
                q,
                k,
                v,
                y,
                n,
                128,
                False,
                False,
                0,
                4144,
                1,
                0,
                num_warps=4,
                num_stages=1,
                waves_per_eu=1,
                matrix_instr_nonkdim=32,
                kpack=2,
                enable_fp_fusion=False,
                schedule_hint="memory-bound-attention",
            )
            if self.audit:
                plain = q, k.contiguous(), v.contiguous()
                self.verify("producer", plain, kxvperm.heads(*args))
                self.verify("attention", y, attention_packed(*plain))
            att = self.linear(y.flatten(2), i, 1)
            residual = rms(att, b.attention_norm2, g, hidden)
            z = rms(residual, b.ffn_norm1, d)
            ff = self.linear(z, i, 2)
            mid = actv.run(ff, self.table, 131)
            if self.audit:
                self.verify("gate", mid, strict.gate(ff, self.table))
            return rms(self.linear(mid, i, 3), b.ffn_norm2, h, residual)

        return block
