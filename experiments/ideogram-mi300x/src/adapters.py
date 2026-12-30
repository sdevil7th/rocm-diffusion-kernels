"""A scoped BF16 decoder dispatcher shared by the VAE and full model trials."""

import json
from pathlib import Path

import torch

from rocm_diffusion_kernels import GroupNormSiLU, LaunchConfig


class Policy:
    def __init__(self, screen=None, contiguous=False):
        self.contiguous = contiguous
        self.base = GroupNormSiLU()
        self.verify = True
        self.ops = {}
        self.counts = {}
        self.calls = self.fallbacks = 0
        self.shapes = {}
        if screen:
            data = json.loads(Path(screen).read_text())
            assert data["arch"] == self.base.arch and data["torch"] == torch.__version__
            for shape, row in data["shapes"].items():
                k = row["winner"]
                if k == "0":
                    continue
                assert k not in data["rejected"]
                if k not in self.ops:
                    self.ops[k] = GroupNormSiLU(config=LaunchConfig(**data["configs"][k]))
                self.shapes[shape] = self.ops[k]

    def __call__(self, x, m):
        original = x
        if x.shape[0] != 1:
            return torch.nn.functional.silu(m(x))
        if self.contiguous and not x.is_contiguous():
            x = x.contiguous()
        op = (
            self.shapes.get(f"{x.shape[1]}x{x.shape[2]}", self.base)
            if x.shape[2] == x.shape[3]
            else self.base
        )
        n = op.calls
        got = op(x, m)
        if op.calls == n:
            self.fallbacks += 1
        else:
            self.calls += 1
        if self.verify:
            expected = torch.nn.functional.silu(m(original))
            if not torch.equal(got.view(torch.int16), expected.view(torch.int16)):
                raise ArithmeticError(f"decoder change {tuple(x.shape)}")
        return got
