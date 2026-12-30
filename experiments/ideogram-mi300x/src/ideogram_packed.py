"""Optional MI300X attention fast path. Reorder Q and K together, exactly once."""

import torch
from ideogram_bf16_kernels import _attention, _check


def pack_last_dim(t):
    """Reference mapping for the producer. Self-inverse. Leave V unchanged."""
    if t.size(-1) != 256:
        raise ValueError("Expected head width 256")
    return t.reshape(*t.shape[:-1], 16, 2, 2, 4).transpose(-3, -2).contiguous().view_as(t)


@torch.inference_mode()
def attention_packed(q, k, v):
    """q and k MUST come from pack_last_dim or the equivalent fused HIP producer."""
    _check(q, k, v)
    length = k.shape[1]
    if length not in (4136, 4137, 4139) or k.shape != v.shape or k.shape != (1, length, 18, 256):
        raise ValueError("Unexpected key or value shape")
    if q.shape != (1, 4224, 18, 256):
        raise ValueError("Expected contiguous storage for 4224 query rows")
    with torch.cuda.device(q.device):
        y = torch.empty_like(k)
        _attention[(33, 18)](
            q,
            k,
            v,
            y,
            length,
            num_warps=4,
            num_stages=1,
            waves_per_eu=1,
            matrix_instr_nonkdim=32,
            kpack=2,
            enable_fp_fusion=False,
        )
    return y
