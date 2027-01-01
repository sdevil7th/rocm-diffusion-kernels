"""Check the archived EVO X2 measurements with the Python standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median, stdev

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "traces"
PROFILES = {"hip_v1": "xtrace", "hip_strided": "xtraceplus", "hip_prefetch": "xtracelast"}
STAGES = ("stock", "dense", *PROFILES)


def load(name):
    return json.loads((DATA / name).read_text())


def rows(name):
    with (DATA / name).open(newline="") as source:
        return list(csv.DictReader(source))


def check(value, context):
    if not value:
        raise ValueError(f"Mismatch in {context}")


def close(actual, expected, context):
    check(math.isclose(float(actual), expected, abs_tol=1e-9), context)


def check_sources(record):
    for name, expected in record["source"].items():
        if name.endswith(".so"):
            continue  # Host binaries are built locally.
        source = ROOT / "src" / name
        if not source.is_file():
            source = ROOT / "src/scripts" / name
        check(hashlib.sha256(source.read_bytes()).hexdigest() == expected, name)


def check_requests():
    reference = load("reference-rgb.json")
    expected = {f"{case}{i}.png": h for case, group in reference.items()
                for i, h in enumerate(group)}
    check(len(reference) == 10 and len(expected) == 11, "workload count")
    quality = rows("quality.csv")
    timings = rows("timings.csv")
    stats = rows("speedups.csv")
    check(len(quality) == 44 and len(timings) == 75 and len(stats) == 5, "panel sizes")
    medians = []
    for stage, summary in zip(STAGES, stats, strict=True):
        record = load(f"records/{stage}-poster.json")
        check_sources(record)
        if stage in PROFILES:
            panel = load(f"records/{stage}-panel.json")
            check(record["source"] == panel["source"], stage)
            for report in (panel, record):
                check(report["steps"] == 12 and report["count"] == 34 and
                      report["dtype"] == "bfloat16" and report["fresh"], stage)
            check(panel["passed"] == 11 and len(panel["raw"]) == 10, stage)
            check({r["name"] for r in panel["raw"]} == set(reference), stage)
            for r in panel["raw"]:
                check(r["visits"] == 408 and r["match"] and
                      r["rgb"] == r["ref"] == reference[r["name"]], (stage, r["name"]))
            samples = [r["seconds"] for r in record["raw"]]
            hashes = [r["rgb"] for r in record["raw"]]
            check(record["warmups"] == 5 and record["measured"] == 10, stage)
        else:
            samples = record["warmups_s"] + record["wall_s"]
            hashes = record["hashes"]
            check(record["setup"]["counts"] == [34] * 12, stage)
            check(len(record["warmups_s"]) == 5, stage)
        check(len(samples) == 15 and hashes == [reference["main"]] * 15, stage)
        actual = [r for r in timings if r["stage"] == stage]
        for i, (r, t) in enumerate(zip(actual, samples, strict=True)):
            check(t > 0 and math.isfinite(t) and float(r["seconds"]) == t, stage)
            check(r["phase"] == ("warmup" if i < 5 else "measured"), stage)
            check(r["sha256_rgb"] == reference["main"][0], stage)
        sample = samples[5:]
        result = median(sample)
        medians.append(result)
        close(record.get("median", record.get("median_s")), result, stage)
        check(summary["stage"] == stage, stage)
        for field, value in {"median_s": result, "min_s": min(sample), "max_s": max(sample),
                             "sample_sd_s": stdev(sample), "speedup_vs_stock": medians[0]/result,
                             "saved_vs_previous_s": (medians[-2]-result if len(medians)>1 else 0)}.items():
            close(summary[field], value, (stage, field))
        if stage != "stock":
            panel_rows = [r for r in quality if r["stage"] == stage]
            check({r["image"]: r["sha256_rgb"] for r in panel_rows} == expected, stage)
            check(all(r["changed_pixels"] == r["max_channel_delta"] == "0"
                      for r in panel_rows), stage)
        print(f"{stage:14s} {result:9.4f} s   {medians[0]/result:.4f}x")
    check(load("records/dense-quality.json")["exact"] == 11, "dense panel")


def check_profiles():
    blocks, steps, profiles = rows("blocks.csv"), rows("steps.csv"), rows("profile.csv")
    check((len(blocks), len(steps), len(profiles)) == (1224, 36, 39), "profile dimensions")
    events = load("raw/stock-boundaries.json")["events"]
    labels = ["T", *(f"b{i}" for i in range(34)), "D"]
    check([label for label, t in events] == labels * 12, "stock boundaries")
    times = [t for label, t in events]
    check(times == sorted(times), "stock timestamps")
    count = 0
    for stage, stem in PROFILES.items():
        trace = load(f"raw/{stem}.json")
        check(trace["exact"] and len(trace["values"]) == 12, stage)
        summary = {r["operation"]: r for r in profiles if r["stage"] == stage}
        close(summary["full_wall"]["total_s"], trace["total"], stage)
        visits = [r for r in blocks if r["stage"] == stage]
        by_step = [r for r in steps if r["stage"] == stage]
        check(len(visits) == 408 and len(by_step) == 12, stage)
        for i, r in enumerate(visits):
            check((int(r["step"]), int(r["block"]), int(r["visit"])) ==
                  (i // 34 + 1, i % 34 + 1, i + 1), (stage, i))
        for op, durations in trace["values"].items():
            width = 4 if op == "norm" else 1
            check(len(durations) == 408 * width == int(summary[op]["calls"]), op)
            check(all(t >= 0 and math.isfinite(t) for t in durations), op)
            count += len(durations)
            close(summary[op]["total_s"], sum(durations)/1000, op)
            close(summary[op]["median_call_ms"], median(durations), op)
            for i, row in enumerate(visits):
                values = durations[i*width:(i+1)*width]
                close(row[op+"_ms"], sum(values), (stage, op, i))
                if width == 4:
                    for j, ms in enumerate(values, 1):
                        close(row[f"norm{j}_ms"], ms, (stage, i, j))
            for i, row in enumerate(by_step):
                check(int(row["step"]) == i + 1, stage)
                close(row[op+"_ms"], sum(durations[34*width*i:34*width*(i+1)]), (op, i))
    check(count == 18360, "event count")
    print(f"{count:,} durations, 1,224 block visits and 44 image hash comparisons verified.")


def check_split():
    data = load("evo-query-split.json")
    check(data["split_at"] == 4096 and data["inputs"][1]["shape"][2] == 4137, "split")
    cases = {r["layout"]: r for r in data["rows"] if r["queries"] == 4137}
    for name in ("original", "split_q"):
        row = cases[name]
        close(row["median_ms"], median(row["samples_ms"]), name)
        print(f"{name}: {row['median_ms']:.3f} ms, {row['vs_original']['changed']:,} changed values")
    check(cases["split_q"]["vs_original"]["changed"] == 1690352, "split differences")


def check_selective():
    reference = load("reference-rgb.json")
    hashes = load("selective/manifest.json")
    original = load("records/hip_prefetch-panel.json")["source"]
    for name, digest in original.items():
        check(hashes[name] == digest, name)
    check_sources({"source": {k: hashes[k] for k in ("selectq.hip", "iqk.py")}})
    timings = load("selective/times.json")
    summary = rows("selective/paired.csv")
    check(len(timings) == 30 and len(summary) == 15, "pair count")
    previous, selective, first = [], [], []
    for i, row in enumerate(summary):
        pair = timings[2*i:2*i+2]
        check(int(row["pair_negative_is_warmup"]) == i-5, i)
        for r in pair:
            check(r["round"] == i-5 and r["rgb"] == reference["main"][0], i)
            check(math.isfinite(r["elapsed"]) and r["elapsed"] > 0, i)
        values = {r["variant"]: r["elapsed"] for r in pair}
        old, new = values["previous"], values["selective"]
        close(row["prior_sec"], old, i)
        close(row["new_sec"], new, i)
        close(row["saved_sec"], old-new, i)
        if i >= 5:
            previous.append(old)
            selective.append(new)
            first.append(pair[0]["variant"])
            check(new < old, i)
    check(first.count("previous") == 5, "order balance")
    before, after = median(previous), median(selective)
    stock = float(rows("speedups.csv")[0]["median_s"])
    close(before, 55.09739505549078, "paired baseline")
    close(after, 53.674862589497934, "selective")
    print(f"Paired HIP {before:.4f} to {after:.4f} s, {100*(1-after/before):.2f}% less time, "
          f"{stock/after:.4f}x vs historical stock")
    qk = load("selective/iqk.json")
    check(len(qk["screen"]) == 14, "13 candidates and control")
    for name in ("screen", "18-4137", "18-4136", "18-4139", "36-4137"):
        group = qk[name]
        check(all(len(samples) == (8 if name == "screen" else 16)
                  and all(math.isfinite(x) and x > 0 for x in samples)
                  for samples in group.values()), name)
        check(median(group["10"]) < median(group["-1"]), name)
    total = changed = calls = 0
    events = {"one": [], "three": []}
    for case, expected in reference.items():
        record = load(f"selective/{case}.json")
        check(record["case"] == case and record["calls"] == 408, case)
        check(record["images"] == [[f"{case}{i}.png", digest]
                                   for i, digest in enumerate(expected)], case)
        batch, heads, length, dim = record["shape"]
        check(batch == len(expected) and heads == 18 and dim == 256
              and length in (4136, 4137, 4139), case)
        check(record["full"][0] == record["full"][1], case)
        if batch == 2:
            check(record["tail"] == [12, 12] and not record["bits"] and not record["events"], case)
            continue
        check(record["tail"] == [12, 13] and len(record["bits"]) == 408, case)
        for delta, diff, count in record["bits"]:
            check(delta == 0 and 0 < diff <= count == (length-4096)*heads*dim, case)
            changed += diff
            total += count
            calls += 1
        check(set(record["events"]) == {"0", "203", "407"}, case)
        for event in record["events"].values():
            for variant, samples in events.items():
                check(len(event[variant]) == 30 and all(math.isfinite(x) and x > 0
                                                        for x in event[variant]), case)
                samples.extend(event[variant])
    check((calls, changed, total) == (3672, 97831706, 695623680), "tail counts")
    print(f"11 selective RGB hashes matched. AOTriton tail medians "
          f"{median(events['one']):.3f} / {median(events['three']):.3f} ms. "
          f"{changed:,} of {total:,} values differed from HIP.")



def check_overlap():
    reference = load("reference-rgb.json")
    for name in ("first", "checks"):
        panel = load(f"overlap/{name}.json")
        check(panel.keys() == reference.keys(), name)
        for case, expected in reference.items():
            record = panel[case]
            check(record["hashes"] == expected and record["visits"] == 34 * 12, case)
            check(0 < record["elapsed"] < math.inf, case)

    runs = load("overlap/times.json")
    table = rows("overlap/timings.csv")
    log = (DATA / "overlap/run.txt").read_text().splitlines()
    lines = [s.split() for s in log if s.startswith("TIME ")]
    check(len(runs) == len(lines) == len(table) == 15, "overlap call count")
    check("NORMALIZATION CHECKS 250 40" in log, "decoder checks")
    for i, (run, entry, line) in enumerate(zip(runs, table, lines)):
        check(run["index"] == i - 5 and run["attempt"] == 0 and run["ok"] is True, i)
        check(line[1:4] == [str(i - 5), "0", "True"], i)
        check(entry["phase"] == ("warmup" if i < 5 else "measured"), i)
        check(int(entry["number"]) == (i + 1 if i < 5 else i - 4), i)
        check(run["rgb"] == reference["main"][0] == entry["sha256_rgb"], i)
        check(0 < run["elapsed"] < math.inf, i)
        close(entry["seconds"], run["elapsed"], i)
        close(line[4], run["elapsed"], i)
    samples = [run["elapsed"] for run in runs[5:]]
    final = median(samples)
    close(final, 49.1742452364997, "overlap median")
    check(max(samples) < 50, "under 50 seconds")
    previous = median(float(row["new_sec"]) for row in rows("selective/paired.csv")[5:])
    stock = float(rows("speedups.csv")[0]["median_s"])
    viewer = (DATA / "index.html").read_text()
    check(f"{previous}, {final}];" in viewer, "trace viewer medians")
    probes = load("overlap/bench/widened.json")
    shapes = {"(1, 4137)": 18, "(2, 4137)": 4, "(1, 4136)": 4, "(1, 4139)": 4}
    check(probes.keys() == shapes.keys(), "attention shapes")
    for shape, count in shapes.items():
        probe = probes[shape]
        check(set(probe) == {"base", "2-True", "2-False", "3-True", "3-False"}, shape)
        for timings in probe.values():
            check(len(timings) == count and all(0 < t < math.inf for t in timings), shape)
        check(median(probe["3-False"]) < median(probe["base"]), shape)
    manifest = load("overlap/manifest.json")
    for name, digest in manifest.items():
        path = (ROOT / name).resolve()
        check(path.is_relative_to(ROOT), name)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, name)
    print(f"Overlap {final:.3f} s ({min(samples):.3f}–{max(samples):.3f}), "
          f"{stock / final:.3f}× stock, {previous - final:.3f} s saved. "
          "All 11 RGB digests matched in both panels.")


if __name__ == "__main__":
    check_requests()
    check_profiles()
    check_split()
    check_selective()
    check_overlap()
