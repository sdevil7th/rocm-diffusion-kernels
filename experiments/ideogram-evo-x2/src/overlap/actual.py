from common import *
import best
from strict import verify_stack, model, install, Visits, call, R, read, atomic, order, bench
from PIL import Image

dest = D / sys.argv[1]


def ready():
    f = D / ("interrupted-" + tag)
    for j in range(60):
        assert (
            not Path("pause").exists() and not (D / "stop").exists() and not (Z / "stop").exists()
        )
        if not f.exists():
            return 0
        if time.time() - f.stat().st_mtime >= 8:
            return f.stat().st_mtime_ns
        time.sleep(2)
    raise RuntimeError("other usage")


def images_check(case, imgs):
    rgb = []
    for i, im in enumerate(imgs):
        with Image.open(R / "base" / f"{case}{i}.png") as ref:
            assert ref.mode == im.mode == "RGB" and ref.size == im.size == (1024, 1024)
            if ref.tobytes() != im.tobytes():
                import numpy as np

                diff = np.abs(np.asarray(ref).astype(int) - np.asarray(im))
                raise ValueError(
                    (case, i, "changed pixels", int((diff != 0).any(-1).sum()), int(diff.max()))
                )
            rgb.append(bench.digest(im.tobytes()))
    assert rgb == read(R / "base" / (case + ".json"))["hashes"]
    return rgb


def setup():
    assert __debug__
    ready()
    verify_stack()
    pipe = model()
    obj = install(pipe, 12)
    obj.clean_fns = [best.build(b) for b in obj.tr.layers]
    assert obj.clean == 12 and obj.exact == 0 and not obj.plans
    return pipe, obj


def qualify(pipe, obj):
    visits = Visits(pipe)
    panel = {}
    for case in order:
        ready()
        images, elapsed = call(obj, case)
        visits.check()
        rgb = images_check(case, images)
        print("PANEL", case, elapsed, "all bytes identical", len(rgb), time.ctime())
        for j, im in enumerate(images):
            im.save(dest / f"{case}{j}.png")
        panel[case] = dict(hashes=rgb, elapsed=elapsed, visits=408)
        atomic(dest / "checks.json", panel)
    assert sum(len(v["hashes"]) for v in panel.values()) == 11
    for h in visits.handles:
        h.remove()


def measure(obj):
    assert {k: v["hashes"] for k, v in read(dest / "checks.json").items()} == {
        k: read(R / "base" / (k + ".json"))["hashes"] for k in order
    }
    assert not (dest / "times.json").exists()
    times = []
    for i in range(-5, 10):
        for j in range(4):
            signal = ready()
            images, elapsed = call(obj, "main")
            (rgb,) = images_check("main", images)
            valid = signal == ready()
            times.append(dict(index=i, attempt=j, ok=valid, rgb=rgb, elapsed=elapsed))
            print("TIME", i, j, valid, elapsed, time.ctime())
            atomic(dest / "times.json", times)
            if valid:
                break
        else:
            raise RuntimeError("contention")
    samples = [v["elapsed"] for v in times if v["ok"] and v["index"] >= 0]
    assert len(samples) == 10
    print("MEDIAN", med(samples), min(samples), max(samples))


@torch.inference_mode()
def run():
    phase = sys.argv[2]
    if phase != "time":
        dest.mkdir()
    pipe, obj = setup()
    if phase in ("both", "panel"):
        qualify(pipe, obj)
    if phase in ("both", "time"):
        measure(obj)


if __name__ == "__main__":
    run()
