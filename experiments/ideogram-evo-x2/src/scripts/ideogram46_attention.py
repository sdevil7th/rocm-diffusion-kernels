"""Optional projection fusion and local AITER attention for the single-process Ideogram 4.6 benchmark.

Targets the Diffusers e4de371 pipeline's left-padded sequences. Only denoiser
blocks are compiled. The uncompiled transformer hook prepares their common
boundaries once per denoising pass, including separate passes for guidance.
"""

import torch
mi300x_dispatch = None


def _mha():
    if not torch.version.hip:
        raise RuntimeError("AITER requires a ROCm build of PyTorch.")
    import aiter_flash_attn as mha

    return mha


def _offsets(ids: torch.Tensor) -> torch.Tensor | None:
    """Convert [-1 ... -1, 1 ... 1] rows to nonempty runs in flattened order."""
    batch, length = ids.shape
    padding = (ids == -1).sum(dim=1, dtype=torch.int32)
    left = torch.arange(length, device=ids.device) < padding[:, None]
    if not (torch.where(left, ids == -1, ids == 1).all() & (padding < length).all()):
        raise ValueError("Expected Ideogram left padding followed by valid tokens.")
    starts = torch.arange(batch, dtype=torch.int32, device=ids.device) * length
    # Retain each row's padding as its own sequence to match the original
    # block-diagonal mask, omitting empty padding for the longest prompt.
    ends = torch.stack((starts + padding, starts + length), dim=1).flatten()
    boundaries = torch.unique_consecutive(torch.cat((starts[:1], ends)))
    return boundaries if boundaries.numel() > batch + 1 else None


@torch.library.custom_op("ideogram46_bench::aiter", mutates_args=())
def _flash(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offsets: torch.Tensor | None) -> torch.Tensor:
    """Keep local AITER dispatch opaque to Inductor. Both APIs return a Tensor."""
    mha = _mha()
    name = "flash_attn_func" if offsets is None else "flash_attn_varlen_func"
    kernel = getattr(mha, name, None)
    if not callable(kernel):
        raise RuntimeError(f"Local AITER does not provide {name}.")
    if offsets is None:
        output = kernel(q, k, v)
        expected = q.shape
    else:
        # Pass the exact same offsets object for Q and K so AITER can use
        # its packed self-attention kernels where the GPU supports them.
        output = kernel(
            q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1),
            cu_seqlens_q=offsets, cu_seqlens_k=offsets,
            max_seqlen_q=q.size(1), max_seqlen_k=q.size(1),
        )
        expected = (q.size(0) * q.size(1), *q.shape[2:])
    if (not isinstance(output, torch.Tensor) or output.shape != expected
            or output.dtype != q.dtype or output.device != q.device):
        raise RuntimeError(f"AITER {name} returned an incompatible tensor.")
    return output.contiguous().view_as(q)


@_flash.register_fake
def _fake_flash(q, k, v, offsets):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


class _Processor:
    offsets = None

    def __init__(self, *, fused=False):
        self.fused = fused

    def prepare(self, module, args, kwargs):
        ids = kwargs["segment_ids"]
        self.offsets = None if ids is None else _offsets(ids)
        # The processor now owns segment isolation. Prevent the upstream
        # transformer from materializing the [batch, 1, tokens, tokens] mask.
        kwargs["segment_ids"] = None
        return args, kwargs

    def __call__(self, attn, hidden_states, attention_mask, image_rotary_emb):
        if (attention_mask is not None and not self.fused) or hidden_states.dtype != torch.bfloat16 or attn.head_dim != 256:
            raise ValueError("Expected prepared Ideogram BF16 attention with 256-wide heads.")
        shape = (*hidden_states.shape[:2], attn.num_heads, attn.head_dim)
        cos, sin = (part.unsqueeze(2) for part in image_rotary_emb)

        def rotate(x):
            first, second = x.chunk(2, dim=-1)
            return x * cos + torch.cat((-second, first), dim=-1) * sin

        if self.fused:
            q, k, v = (attn.qkv8(hidden_states) if hasattr(attn, "qkv8") else torch.nn.functional.linear(hidden_states, attn.qkv_weight)).chunk(3, -1)
        else:
            q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
        q = rotate(attn.norm_q(q.view(shape)))
        k = rotate(attn.norm_k(k.view(shape)))
        v = v.view(shape)
        if self.fused:
            from diffusers.models.attention_dispatch import dispatch_attention_fn

            output = (mi300x_dispatch or dispatch_attention_fn)(q, k, v, attn_mask=attention_mask)
        else:
            output = _flash(q, k, v, self.offsets)
        return attn.to_out[0](output.flatten(2))


def install_aiter(pipe):
    """Install once on a dedicated pipeline before compiling repeated blocks."""
    _mha()
    processor = _Processor()
    pipe.transformer.register_forward_pre_hook(processor.prepare, with_kwargs=True)
    for layer in pipe.transformer.layers:
        layer.attention.set_processor(processor)
