"""Fingerprints only for untimed full generations. Never store model outputs for reuse."""

import hashlib

import torch


def capture(bucket):
    def hook(module, inputs, result):
        (y,) = result
        if y.dtype not in (torch.bfloat16, torch.float32) or not torch.isfinite(y).all():
            raise ValueError("Invalid denoiser output")
        digest = hashlib.sha256(
            y.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest()
        bucket.append(dict(shape=list(y.shape), dtype=str(y.dtype), sha256=digest))

    return hook
