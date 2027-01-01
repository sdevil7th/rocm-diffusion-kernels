from best import *
from pathlib import Path
from statistics import mean

hw = next(Path("/sys/class/drm").glob("card*/device/hwmon/hwmon*/freq1_input")).parent


def sample():
    return tuple(
        int((hw / key).read_text()) for key in ("freq1_input", "temp1_input", "power1_average")
    )


def nap():
    e = torch.cuda.Event()
    e.record()
    while not e.query():
        time.sleep(0.002)


def block():
    e = torch.cuda.Event(blocking=True)
    e.record()
    e.synchronize()


@torch.inference_mode()
def run():
    torch.manual_seed(55)
    q, k, v = [rand(18, 4137, 256).float() * 0.25 for _ in range(3)]
    w = xc.row_pad(rand(24576, 4608), 384)
    x = xc.row_pad(rand(4137, 4608), 64)

    def f():
        y = mm(q, k, v)
        z = linear(x, w, -1162084623)
        z = linear(x, w, -1162084623)
        return y, z

    baseline = F.linear(x, w)
    assert -1162084623 in solutions(x, w, baseline)
    ref = f()
    methods = {"spin": torch.cuda.synchronize, "nap": nap, "block": block}
    record = []
    for mode in ["spin", "nap", "block", "nap", "spin", "block", "spin", "nap", "nap", "spin"]:
        guard()
        sync = methods[mode]
        stamps = []
        wall = time.perf_counter()
        cpu = time.process_time()
        for step in range(6):
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for j in range(6):
                out = f()
            b.record()
            sync()
            stamps.append([a.elapsed_time(b) / 6, *sample()])
        elapsed = time.perf_counter() - wall
        usage = (time.process_time() - cpu) / elapsed
        assert all(same(x, y) for x, y in zip(out, ref))
        rec = dict(mode=mode, ms=elapsed * 1000 / 36, cpu=usage, samples=stamps)
        print(mode, round(rec["ms"], 3), round(usage, 3), [round(mean(v), 3) for v in zip(*stamps)])
        record.append(rec)
        save(record)


if __name__ == "__main__":
    run()
