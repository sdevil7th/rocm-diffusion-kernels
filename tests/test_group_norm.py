import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from rocm_diffusion_kernels import GroupNormSiLU
from rocm_diffusion_kernels.group_norm import _shape_ok


def fallback_only():
    # Exercise the CPU path without needing the HIP toolchain.
    op = object.__new__(GroupNormSiLU)
    op.device = torch.device("cuda:0")
    op.calls = op.fallbacks = 0
    return op


class Guards(unittest.TestCase):
    def test_shape(self):
        for shape, groups in [
            ((1, 128, 128, 128), 32),
            ((2, 64, 48, 48), 32),
            ((3, 8, 8, 64), 8),
            ((1, 512, 9, 32), 32),
        ]:
            self.assertTrue(_shape_ok(shape, groups))
        for shape, groups in [
            ((1, 128, 35, 41), 32),
            ((1, 64, 1, 8), 32),
            ((1, 63, 64, 64), 32),
            ((1, 512, 1, 1), 1),
            ((2, 64, 16), 32),
            ((0, 64, 16, 16), 32),
            ((1, 64, 16, 16), 0),
            ((1, 128, 8192, 8192), 1),
            ((64, 1024, 32, 32), 8),
        ]:
            self.assertFalse(_shape_ok(shape, groups))

    def test_no_build_if_rocm_unavailable(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "ROCm"):
                GroupNormSiLU()

    def test_fallback_with_backward(self):
        op = fallback_only()
        m = nn.GroupNorm(8, 16)
        x = torch.randn(1, 16, 16, 16, requires_grad=True)
        got = op(x, m)
        ref = F.silu(m(x))
        self.assertTrue(torch.equal(got, ref))
        args = (x, m.weight, m.bias)
        for a, b in zip(torch.autograd.grad(got.sum(), args), torch.autograd.grad(ref.sum(), args)):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(op.fallbacks, 1)

    def test_fallback_cpu_and_strict(self):
        op = fallback_only()
        with torch.inference_mode():
            x = torch.randn(1, 16, 16, 16)
            for affine in (False, True):
                m = nn.GroupNorm(8, 16, affine=affine).eval()
                self.assertTrue(torch.equal(op(x, m), F.silu(m(x))))
                with self.assertRaises(ValueError):
                    op(x, m, strict=True)
        self.assertEqual(op.fallbacks, 2)
        self.assertEqual(op.calls, 0)


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "Requires ROCm")
class OnDevice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op = GroupNormSiLU(verify=True)
        torch.manual_seed(768)

    @staticmethod
    def layer(c, g, eps):
        m = nn.GroupNorm(g, c, eps=eps, device="cuda", dtype=torch.bfloat16).eval()
        m.weight.normal_()
        m.bias.normal_()
        return m

    @torch.inference_mode()
    def test_sizes_and_tails(self):
        for n, c, h, w, g in [
            (1, 128, 256, 256, 32),
            (2, 64, 48, 48, 32),
            (1, 512, 64, 64, 32),
            (3, 8, 8, 64, 8),
            (2, 192, 80, 64, 16),
            (1, 64, 32, 16, 1),
        ]:
            for eps in (1e-5, 1e-6):
                with self.subTest(n=n, c=c, h=h, w=w, g=g, eps=eps):
                    m = self.layer(c, g, eps)
                    x = torch.randn(n, c, h, w, device="cuda", dtype=torch.bfloat16)
                    self.op(x, m, strict=True)

    @torch.inference_mode()
    def test_low_variance_and_near_zero(self):
        x = torch.randn(1, 128, 128, 128, device="cuda", dtype=torch.bfloat16)
        m = self.layer(128, 32, 1e-6)
        for sample in (
            torch.zeros_like(x),
            torch.full_like(x, -0.5),
            x * 1e-5,
            2 + x * 0.01,
            x * 250,
            x.sign(),
        ):
            self.op(sample, m, strict=True)

    @torch.inference_mode()
    def test_epsilon_rounds_to_bfloat16(self):
        # The earlier fp32-epsilon path failed this low-variance case.
        torch.manual_seed(20261230)
        for _ in range(8):
            m = self.layer(32, 32, 1e-6)
            x = torch.randn(1, 32, 16, 32, device="cuda", dtype=torch.bfloat16)
            self.op(x * 0.001 + 0.5, m, strict=True)

    @torch.inference_mode()
    def test_fallbacks(self):
        x = torch.randn(1, 64, 64, 64, device="cuda", dtype=torch.bfloat16)
        m = self.layer(64, 32, 1e-6)
        offset = x.flatten()[1 : 1 + 64 * 32 * 32].view(1, 64, 32, 32)
        for sample, norm in [
            (x.movedim(-1, -2), m),
            (offset, m),
            (x.contiguous(memory_format=torch.channels_last), m),
            (x.float(), self.layer(64, 32, 1e-6).float()),
            (x, self.layer(64, 32, 1e-6).train()),
            (x[:, :, :9, :9].contiguous(), m),
        ]:
            self.assertFalse(self.op.supports(sample, norm))
            self.assertTrue(torch.equal(self.op(sample, norm), F.silu(norm(sample))))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            self.assertFalse(self.op.supports(x, m))

    @torch.inference_mode()
    def test_nondefault_stream(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            m = self.layer(128, 32, 1e-6)
            x = torch.randn(1, 128, 64, 64, device="cuda", dtype=torch.bfloat16)
            self.op(x, m, strict=True)
        stream.synchronize()


if __name__ == "__main__":
    unittest.main()
