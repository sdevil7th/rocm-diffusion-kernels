import unittest

import torch
from torch import nn
from torch.nn import functional as F

from rocm_diffusion_kernels.decoder import fused_decoder

try:
    from diffusers import AutoencoderKL
except ImportError:
    AutoencoderKL = None


@unittest.skipIf(AutoencoderKL is None, "Requires the decoder extra")
class DecoderIntegration(unittest.TestCase):
    def setUp(self):
        self.vae = AutoencoderKL(
            in_channels=3,
            out_channels=3,
            block_out_channels=(8,),
            latent_channels=4,
            norm_num_groups=4,
            layers_per_block=1,
            mid_block_add_attention=False,
        ).eval()
        self.z = torch.randn(1, 4, 8, 8)
        self.calls = []

    def pair(self, x, norm):
        self.calls.append(norm)
        return F.silu(norm(x))

    @torch.inference_mode()
    def test_restores_modules_and_exact_output(self):
        original = dict(self.vae.named_modules())
        expected = self.vae.decode(self.z).sample
        with fused_decoder(self.vae, self.pair):
            got = self.vae.decode(self.z).sample
            with self.assertRaises(ValueError):
                with fused_decoder(self.vae, self.pair):
                    pass
        self.assertEqual(dict(self.vae.named_modules()), original)
        self.assertTrue(torch.equal(expected, got))
        self.assertIn(self.vae.decoder.up_blocks[0].resnets[0].norm1, self.calls)
        self.assertIn(self.vae.decoder.mid_block.resnets[0].norm2, self.calls)
        self.assertIn(self.vae.decoder.conv_norm_out, self.calls)
        self.assertFalse(set(self.calls).intersection(self.vae.encoder.modules()))

    @torch.inference_mode()
    def test_restores_after_exception(self):
        state = dict(self.vae.named_modules())
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with fused_decoder(self.vae, self.pair):
                raise RuntimeError("abort")
        self.assertEqual(state, dict(self.vae.named_modules()))

    @torch.inference_mode()
    def test_leaves_hooked_pairs_and_other_activations_alone(self):
        decoder = self.vae.decoder
        decoder.conv_act = nn.ReLU().eval()
        block = decoder.up_blocks[0].resnets[0]
        hook = block.norm2.register_forward_hook(lambda m, a, y: y + 1)
        self.addCleanup(hook.remove)
        ref = self.vae.decode(self.z).sample
        with fused_decoder(self.vae, self.pair):
            got = self.vae.decode(self.z).sample
        self.assertTrue(torch.equal(got, ref))
        self.assertNotIn(block.norm1, self.calls)
        self.assertNotIn(block.norm2, self.calls)
        self.assertNotIn(decoder.conv_norm_out, self.calls)

    def test_rejects_training_or_grad_context(self):
        with self.assertRaises(ValueError):
            with fused_decoder(self.vae, self.pair):
                pass
        self.vae.train()
        with torch.inference_mode(), self.assertRaises(ValueError):
            with fused_decoder(self.vae, self.pair):
                pass


if __name__ == "__main__":
    unittest.main()
