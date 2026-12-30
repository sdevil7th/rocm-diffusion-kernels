"""Scoped integration for plain, eager Diffusers VAE decoders."""

from contextlib import contextmanager

import torch
from torch import nn


class _Pair(nn.Module):
    def __init__(self, norm, kernel):
        super().__init__()
        self.norm = norm
        self.kernel = kernel

    def forward(self, x):
        return self.kernel(x, self.norm)


def _plain(module, cls):
    return (
        type(module) is cls
        and not module.training
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not hasattr(module, "_hf_hook")
        and "forward" not in vars(module)
    )


@contextmanager
def fused_decoder(vae, kernel):
    """Replace known adjacent pairs, restoring original modules even on error.

    Use one isolated, eval-mode, non-offloaded VAE under inference_mode().
    Do not share, serialize, trace or compile the model while inside the context.
    """
    from diffusers.models.autoencoders.vae import Decoder
    from diffusers.models.resnet import ResnetBlock2D

    dec = vae.decoder
    if (
        not torch.is_inference_mode_enabled()
        or vae.training
        or not _plain(dec, Decoder)
        or getattr(dec, "_gn_silu_active", False)
    ):
        raise ValueError("Expected an unwrapped eval Decoder under inference_mode")
    pairs = []
    for layer in dec.modules():
        if (
            _plain(layer, ResnetBlock2D)
            and layer.time_emb_proj is None
            and layer.time_embedding_norm in {"default", "group"}
            and layer.upsample is None
            and layer.downsample is None
        ):
            pairs.append((layer, ("norm1", "norm2"), "nonlinearity"))
    pairs.append((dec, ("conv_norm_out",), "conv_act"))
    saved = []
    dec._gn_silu_active = True
    try:
        for layer, norms, act in pairs:
            activation = getattr(layer, act)
            if not _plain(activation, nn.SiLU) or activation.inplace:
                continue
            if not all(_plain(getattr(layer, name), nn.GroupNorm) for name in norms):
                continue
            for name in norms:
                original = getattr(layer, name)
                saved.append((layer, name, original))
                setattr(layer, name, _Pair(original, kernel).eval())
            saved.append((layer, act, activation))
            setattr(layer, act, nn.Identity().eval())
        if not saved:
            raise ValueError("No eligible GroupNorm/SiLU pairs in decoder")
        yield
    finally:
        for layer, name, original in reversed(saved):
            setattr(layer, name, original)
        del dec._gn_silu_active
