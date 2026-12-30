"""Opt-in BF16 optimizations for an isolated Ideogram 4.6 Diffusers process."""

import torch


def compile_options(dynamic):
    # Preserve intermediate BF16 rounding even where Inductor fuses operations.
    return dict(fullgraph=True, dynamic=dynamic,
                options={"emulate_precision_casts": True, "triton.autotune_pointwise": False})


@torch.library.custom_op("ideogram46_bench::inverse_rms", mutates_args=())
def _inverse_rms(squared: torch.Tensor, eps: float) -> torch.Tensor:
    # A different reduction tree can change BF16 rounding even with
    # emulate_precision_casts. Keep the eager mean and rsqrt together.
    return torch.rsqrt(squared.mean(-1, keepdim=True) + eps)


@_inverse_rms.register_fake
def _inverse_rms_fake(squared, eps):
    return squared.new_empty((*squared.shape[:-1], 1))


def _rms_forward(norm):
    if norm.bias is not None or norm.weight is None or norm.weight.dtype != torch.bfloat16:
        raise ValueError("Expected a bias-free Ideogram RMSNorm with BF16 weights.")

    def forward(hidden_states):
        inverse = _inverse_rms(hidden_states.float().square(), norm.eps)
        return (hidden_states * inverse).to(norm.weight.dtype) * norm.weight

    return forward


def preserve_rms_reductions(block):
    from diffusers.models.normalization import RMSNorm

    for layer in block.modules():
        if isinstance(layer, RMSNorm):
            layer.forward = _rms_forward(layer)


def _normalize(x, weight, bias, eps):
    # [N, groups, channels/group, pixels], including the attention's 1D features.
    xf = x.float()
    var, mean = torch.var_mean(xf, dim=(-2, -1), correction=0, keepdim=True)
    norm = (xf - mean) * torch.rsqrt(var + eps)
    return (norm * weight.float() + bias.float()).to(x.dtype)


def _group_forward(layer, normalize):
    groups = layer.num_groups

    def forward(input):
        x = input.contiguous().reshape(input.size(0), groups, input.size(1) // groups, -1)
        w = layer.weight.view(groups, -1, 1)
        b = layer.bias.view(groups, -1, 1)
        return normalize(x, w, b, layer.eps).view_as(input)

    return forward


def tune_decoder(decoder):
    """Share one dynamic normalization function across decoder resolutions."""
    norm = torch.compile(_normalize, fullgraph=True, dynamic=True)
    decoder.mid_block.attentions[0].register_forward_hook(lambda _m, _a, out: out.contiguous())
    for layer in decoder.modules():
        if isinstance(layer, torch.nn.GroupNorm) and layer.affine:
            layer.forward = _group_forward(layer, norm)


def _combine(layers):
    if any(layer.bias is not None for layer in layers):
        raise ValueError("Projection fusion expects bias-free Ideogram projections.")
    return torch.cat([layer.weight.detach() for layer in layers])


def fuse_projections(block):
    """Combine linear maps sharing one input, without approximating the activation."""
    from scripts.ideogram46_attention import _Processor

    attn = block.attention
    mlp = block.feed_forward
    attn.register_buffer("qkv_weight", _combine([attn.to_q, attn.to_k, attn.to_v]), persistent=False)
    mlp.register_buffer("gate_up_weight", _combine([mlp.w1, mlp.w3]), persistent=False)
    # This pipeline is disposable and never serialized. Drop original weights
    # immediately so the peak includes only one extra layer during packing.
    del attn.to_q, attn.to_k, attn.to_v, mlp.w1, mlp.w3
    attn.set_processor(_Processor(fused=True))

    def forward(x):
        gate, up = torch.nn.functional.linear(x, mlp.gate_up_weight).chunk(2, -1)
        return mlp.w2(torch.nn.functional.silu(gate) * up)

    mlp.forward = forward


def optimize(pipe, *, mode, attention, dynamic):
    """Configure once on a disposable, already loaded pipeline, before warmup."""
    if attention == "fused":
        for block in pipe.transformer.layers:
            fuse_projections(block)
    elif attention == "aiter":
        from scripts.ideogram46_attention import install_aiter

        install_aiter(pipe)
    if mode == "native-rms":
        for block in pipe.transformer.layers:
            preserve_rms_reductions(block)
    if mode != "eager":
        pipe.transformer.compile_repeated_blocks(**compile_options(dynamic))
    if mode == "decoder":
        tune_decoder(pipe.vae.decoder)
