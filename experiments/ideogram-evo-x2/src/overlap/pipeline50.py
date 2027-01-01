from best import *
from fast import call

side = None


def pipeline(q, k, v, g=4, mode=0, alias=False, secondary=None):
    """Mode 3 sends score groups to one stream and full-row softmax to a second.

    Before consuming each group, the main stream waits for its softmax event.
    That join also protects the temporary buffers allocated on the main stream.
    The published run uses six heads per group and separate probability storage.
    """
    b, n, d = q.shape
    assert b in (18, 36) and d == 256 and 1 <= g <= 18 and mode in range(5)
    assert all(
        t.is_cuda
        and t.device == q.device
        and t.dtype == torch.float32
        and t.shape == q.shape
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
        for t in (q, k, v)
    )
    assert b % 18 == 0 and n in (4136, 4137, 4139) and d == 256
    y = torch.empty((b // 18, n, 4608), device=q.device, dtype=bf)
    scores = q.new_empty((b, n, n))
    probs = scores if alias else torch.empty_like(scores)
    main = torch.cuda.current_stream()
    sub = secondary

    def score(h, r):
        assert qklib.launch(35, r - h, n, *ptr(q[h], k[h], scores[h]), st()) == 0

    def probabil(h, r):
        torch.ops.aten._softmax.out(scores[h:r], -1, False, out=probs[h:r])

    def value(h, r):
        view = y[h // 18, 0, (h % 18) * 256 :]
        assert pvlib.launch(4, r - h, n, *ptr(probs[h], v[h], view), st()) == 0

    for head in range(0, b, 18):
        chunks = [(h, min(head + 18, h + g)) for h in range(head, head + 18, g)]
        if mode == 0:
            for h, r in chunks:
                score(h, r)
                probabil(h, r)
                value(h, r)
        if mode in (1, 2, 3):
            events = []
            for i, (h, r) in enumerate(chunks):
                score(h, r)
                sub.wait_stream(main)
                with torch.cuda.stream(sub):
                    probabil(h, r)
                    events.append(sub.record_event())
                if mode < 3 and i >= mode:
                    main.wait_event(events[i - mode])
                    value(*chunks[i - mode])
            for j in range(max(0, len(chunks) - mode) if mode < 3 else 0, len(chunks)):
                main.wait_event(events[j])
                value(*chunks[j])
        if mode == 4:
            sub.wait_stream(main)
            for i, (h, r) in enumerate(chunks):
                with torch.cuda.stream(sub if i % 2 else main):
                    score(h, r)
                    probabil(h, r)
                    value(h, r)
            main.wait_stream(sub)
    return y


@torch.inference_mode()
def check():
    torch.manual_seed(9821)
    sub = torch.cuda.Stream()
    hipri = torch.cuda.Stream(priority=-1)
    shape = 18, 4137, 256
    q, k, v = [rand(*shape).float() * 0.25 for _ in range(3)]
    ref = mm(q, k, v)
    fs = {"base": lambda: mm(q, k, v)}
    for g in [2, 4, 6, 8, 10, 12, 14, 16, 18]:
        for mode in range(5 if g <= 8 else (4 if g < 18 else 1)):
            for alias in (False, True):
                if mode == 2 and g >= 8 or mode == 3 and g >= 10:
                    continue
                if g == 18 and not alias:
                    continue
                stream = hipri if mode == 2 else sub
                f = lambda g=g, m=mode, a=alias, s=stream: pipeline(q, k, v, g, m, a, s)
                guard()
                name = f"{g}-{mode}-{int(alias)}"
                if same(f(), ref):
                    fs[name] = f
                else:
                    print("diff", name)
    t = timed(fs, 4, 2)
    print("screen", med(t["base"]), rank(t)[:6])
    top = {k: fs[k] for _, k in rank(t)[:6]}
    top["base"] = fs["base"]
    final = timed(top, 12, 3)
    print("confirm", rank(final))
    save([t, final])


if __name__ == "__main__":
    check()
