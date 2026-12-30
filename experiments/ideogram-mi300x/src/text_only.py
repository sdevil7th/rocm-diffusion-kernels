from types import SimpleNamespace

import torch
from PIL import Image


class Graphed:
    def __init__(self, f, keys):
        self.f = f
        self.keys = keys
        self.table = {}
        self.count = 0

    def __call__(self, **kw):
        assert set(kw) >= set(self.keys)
        const = tuple(sorted((k, v) for k, v in kw.items() if k not in self.keys))
        assert all(isinstance(x, (int, str, float, type(None), bool)) for k, x in const)
        data = tuple(kw[k] for k in self.keys)
        key = (const, tuple((tuple(x.shape), tuple(x.stride()), x.dtype) for x in data))
        if key not in self.table:
            args = [x.clone() for x in data]
            call = lambda: self.f(**{**dict(const), **dict(zip(self.keys, args))})
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for i in range(3):
                    call()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    out = call()
            torch.cuda.current_stream().wait_stream(stream)
            self.table[key] = (args, g, out)
        args, g, out = self.table[key]
        for buf, x in zip(args, data):
            buf.copy_(x)
        g.replay()
        self.count += 1
        return out


def install(p):
    text = p.text_encoder
    lm = text.language_model
    old = text.forward

    def compute(ids, pos):
        x = lm.embed_tokens(ids)
        rot = lm.rotary_emb(x, pos[None, ...].expand(3, ids.size(0), -1))
        states = [x]
        for layer in lm.layers:
            x = layer(
                x,
                position_embeddings=rot,
                position_ids=pos,
                attention_mask=None,
                cache=None,
                use_cache=False,
            )
            states.append(x)
        return tuple(states), lm.norm(x)

    g = Graphed(compute, ("ids", "pos"))

    def forward(*args, **kw):
        if (
            args
            or set(kw) != {"input_ids", "attention_mask", "position_ids", "output_hidden_states"}
            or not kw["output_hidden_states"]
        ):
            return old(*args, **kw)
        ids = kw["input_ids"]
        if ids.shape[0] != 1 or not bool(kw["attention_mask"].all()):
            return old(**kw)
        states, final = g(ids=ids, pos=kw["position_ids"])
        return SimpleNamespace(hidden_states=states, last_hidden_state=final)

    text.forward = forward
    return g


def rgb_fast(pipe):
    proc = pipe.image_processor
    original = proc.postprocess

    def packed(image, output_type="pil", do_denormalize=None):
        if (
            output_type != "pil"
            or image.dtype != torch.float32
            or image.ndim != 4
            or image.shape[1] != 3
        ):
            return original(image, output_type=output_type, do_denormalize=do_denormalize)
        x = proc._denormalize_conditionally(image, do_denormalize)
        rgb = x.mul(255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
        return [Image.fromarray(a) for a in rgb]

    raw = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(torch.bfloat16).float()
    raw[~raw.isfinite()] = 0.0
    t = raw.view(1, 1, 256, 256).expand(1, 3, -1, -1).contiguous()
    assert packed(t)[0].tobytes() == original(t)[0].tobytes()
    proc.postprocess = packed
