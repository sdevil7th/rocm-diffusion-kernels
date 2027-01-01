"""Replay the exact attention change on gfx1151. No AOTriton build required."""
import ctypes
from pathlib import Path
import random
from statistics import median
import sys

import torch

import xchamp
from strict import R, Visits, atomic, bench, call, install, model, order, read, verify_stack


def selective_mm(q, k, v):
    """Switch just QK. Keep one softmax over the full key length."""
    heads, length, width = q.shape
    assert heads in (18, 36) and length in (4136, 4137, 4139) and width == 256
    assert all(t.shape == q.shape and t.is_contiguous() and t.dtype == torch.float32
               and t.device == q.device and t.is_cuda and t.data_ptr() % 16 == 0
               for t in (q, k, v))
    scores = q.new_empty((heads, length, length))
    code = kernel.launch(0, 10, heads, length, *xchamp.ptr(q, k, scores), xchamp.st())
    if code:
        raise RuntimeError(f"selectq launch error {code}")
    probs = scores.softmax(-1)
    del scores
    out = torch.empty((heads // 18, length, 4608), device=q.device, dtype=torch.bfloat16)
    code = xchamp.pvlib.launch(22, heads, length, *xchamp.ptr(probs, v, out), xchamp.st())
    if code:
        raise RuntimeError(f"weighted values launch error {code}")
    return out


def pairs():
    flips = [0, 1] * 5
    random.Random(309).shuffle(flips)
    for index, flip in enumerate([0, 1, 0, 1, 0] + flips, start=-5):
        names = ("previous", "selective")
        yield index, names[::-1] if flip else names


def check_images(case, images):
    hashes = [bench.digest(img.tobytes()) for img in images]
    if hashes != read(R / "base" / (case + ".json"))["hashes"]:
        raise ValueError(f"RGB mismatch for {case}")
    return hashes


def qualify(pipe, obj, dest):
    visits = Visits(pipe)
    xchamp.mm = selective_mm
    panel = {}
    for case in order:
        images, _ = call(obj, case)
        visits.check()
        panel[case] = check_images(case, images)
        for i, image in enumerate(images):
            image.save(dest / f"{case}{i}.png")
    if sum(map(len, panel.values())) != 11:
        raise ValueError("Incomplete panel")
    atomic(dest / "panel.json", panel)


def measure(obj, dest):
    variants = {"previous": xchamp.mm, "selective": selective_mm}
    records = []
    for index, sequence in pairs():
        for name in sequence:
            xchamp.mm = variants[name]
            images, seconds = call(obj, "main")
            rgb, = check_images("main", images)
            records.append(dict(round=index, variant=name, elapsed=seconds, rgb=rgb))
            print(index, name, seconds)
        atomic(dest / "times.json", records)
    for name in variants:
        print(name, median(r["elapsed"] for r in records
                           if r["round"] >= 0 and r["variant"] == name))


@torch.inference_mode()
def run(phase):
    global kernel
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    dest = R / "selective"
    verify_stack()
    if phase == "poster":
        assert read(dest / "panel.json") == {
            c: read(R / "base" / (c + ".json"))["hashes"] for c in order}
        assert not (dest / "times.json").exists()
    elif phase == "panel":
        dest.mkdir()
    else:
        raise ValueError(phase)
    kernel = ctypes.CDLL(str(Path("libselectq.so").resolve()))
    kernel.launch.argtypes = xchamp.qklib.launch.argtypes
    pipe = model()
    obj = install(pipe, 12)
    xchamp.configure(obj, "xnext")
    assert obj.clean == 12 and obj.exact == 0 and not obj.plans
    if phase == "panel":
        qualify(pipe, obj, dest)
    else:
        measure(obj, dest)


if __name__ == "__main__":
    run(sys.argv[1])
