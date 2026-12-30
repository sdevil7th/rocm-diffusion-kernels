"""Recompute the reported comparisons using only the published records and Python 3.10+."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
TRACE = HERE / "traces"


def require(ok, what):
    if not ok:
        raise ValueError(what)


def read(name):
    return json.loads((TRACE / name).read_text())


def rows(name):
    with (TRACE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def attention():
    raw = (TRACE / "attention.log").read_bytes()
    require(
        hashlib.sha256(raw).hexdigest()
        == "a91fae1eeb275dadf20ec7c85c5896ef110496694dd028a53d34245637b0720c",
        "attention log changed",
    )
    lines = raw.splitlines()
    methods = {}
    for r in rows("attention.csv"):
        item = json.loads(lines[int(r["log_line"]) - 1])
        name = r["method"]
        methods[name] = item["ms"]
        require(item["name"] == name and item["ms"] == float(r["median_ms"]), name)
        for k, src in [
            ("changed", "changed_values"),
            ("max_abs", "max_abs"),
            ("seeds_exact", "extra_seeds_exact"),
            ("seeds", "extra_seeds"),
        ]:
            require(item[k] == float(r[src]), (name, k))
        require(item["tested_exact"] == (name != "padded"), name)
        require(
            sum(map(int, r["query_rows"].split("+"))) == (4224 if name == "padded" else 4137)
            and int(r["kv_rows"]) == 4137,
            name,
        )
    require(set(methods) == {"full", "split", "padded"}, "attention methods")
    print(
        f"Attention {methods['full']} -> {methods['split']} ms, {1 - methods['split'] / methods['full']:.2%} less time"
    )


def quality(cases, tags, historical, current):
    table = rows("mi-final-rgb.csv" if current else "mi-rgb.csv")
    mapping = {
        f"{case}{i}.png": sha
        for case, case_data in cases.items()
        for i, sha in enumerate(case_data["original"])
    }
    require(len(mapping) == 11 and len(table) == len(tags) * 11, "RGB count")
    observed = {}
    for row in table:
        if current:
            key = row["configuration"], row["image"]
            same = row["different_pixels_fresh"], row["max_channel_fresh"]
            old = row["different_pixels_archive"], row["max_channel_archive"]
        else:
            key = row["test"], row["file"]
            same = row["stock_changed_pixels"], row["stock_max_channel"]
            old = row["archive_changed_pixels"], row["archive_max_channel"]
            require(
                row["stock_sha256"] == row["rgb_sha256"] and row["archive_sha256"] == mapping[key[1]],
                key,
            )
        require(key not in observed and same == ("0", "0"), key)
        observed[key] = row["rgb_sha256"], old
        exact = mapping[key[1]] == row["rgb_sha256"]
        require(all((int(value) == 0 if exact else int(value) > 0) for value in old), key)
    for tag in tags:
        for name in mapping:
            require(observed[tag, name] == observed["stock", name], (tag, name))
    baseline = {name: observed["stock", name][0] for name in mapping}
    require(sum(baseline[k] == v for k, v in mapping.items()) == historical, "archive count")
    return baseline


def earlier(cases):
    tags = set("stock matrices text layout attention decoder extended rgb repeat".split())
    baseline = quality(cases, tags, 9, False)
    samples = defaultdict(dict)
    for row in rows("mi-poster.csv"):
        tag, idx = row["test"], int(row["sample"])
        require(row["measured_rgb_hashes"] == baseline["main0.png"], tag)
        require((row["warmups"], row["steps"], row["blocks_per_step"]) == ("5", "12", "34"), tag)
        require(idx not in samples[tag] and float(row["seconds"]) > 0, tag)
        samples[tag][idx] = float(row["seconds"])
    require(
        set(samples) == tags and all(set(r) == set(range(1, 11)) for r in samples.values()),
        "earlier panel",
    )
    report(
        "Earlier",
        median(samples["stock"].values()),
        [t for tag in ("rgb", "repeat") for t in samples[tag].values()],
        9,
    )
    return baseline


def report(label, stock, times, archive):
    m = median(times)
    print(
        f"{label} {stock:.6f} -> {m:.6f} s ({stock / m:.4f}x), 11/11 same rental, {archive}/11 archive"
    )


def latest(cases, prior):
    tags = set("stock stock-repeat control final0 final1 decoder-graph repeat extra".split())
    baseline = quality(cases, tags, 0, True)
    records = rows("mi-final-times.csv")
    require(len(records) == len(tags) and {r["configuration"] for r in records} == tags, "latest panel")
    samples = {}
    for row in records:
        tag = row["configuration"]
        s = samples[tag] = [float(row[f"run_{i}"]) for i in range(1, 11)]
        require(
            0 < min(s)
            and (min(s), median(s), max(s))
            == tuple(float(row[k]) for k in ("min_s", "median_s", "max_s")),
            tag,
        )
        require((row["same_fresh"], row["same_archive"]) == ("11", "0"), tag)
        if tag in ("final1", "repeat"):
            profile = read(tag + "-profile.json")
            require(profile["steps"] == [34] * 12 and len(profile["device_ms"]["denoise"]) == 12, tag)
            for key, field in (
                ("encode", "text_ms"),
                ("denoise", "denoising_ms"),
                ("decode", "decoder_ms"),
            ):
                require(abs(sum(profile["device_ms"][key]) - float(row[field])) < 0.0001, (tag, key))
    stock = min(median(samples[t]) for t in ("stock", "stock-repeat"))
    for row in records:
        require(
            abs(stock / float(row["median_s"]) - float(row["speedup_vs_first_stock"])) < 1e-10, "ratio"
        )
    stamps = read("raw-sha256.json")
    require(set(stamps) == tags and len(set(stamps.values())) == 1, "raw file fingerprints")
    raw = read("stock-raw.json")
    for tag in ("stock", "final1", "repeat"):
        name = tag + "-raw.json"
        require(
            hashlib.sha256((TRACE / name).read_bytes()).hexdigest() == stamps[tag] and read(name) == raw,
            tag,
        )
    latents = read("all-latents.json")
    aba = read("solver-aba.json")
    require(set(raw) == set(cases) == set(latents) and len(cases) == 10, "request list")
    for key, r in raw.items():
        require(r["steps"] == [34] * 12 and len(r["predictions"]) == 12, key)
        require(
            all(p["dtype"] == "torch.bfloat16" and len(p["sha256"]) == 64 for p in r["predictions"]), key
        )
        names = [f"{key}{i}.png" for i in range(cases[key]["num_images_per_prompt"])]
        require(r["rgb"] == [baseline[n] for n in names], key)
        z = latents[key]
        require(z["old"] == z["new"] == r["input"] and z["equal"], key)
        probe = aba[key]
        if key in ("main", "pair"):
            require(probe["initial"] == probe["restored"]["rgb"] == r["rgb"], key)
            require(probe["pinned_previous"]["rgb"] == [prior[n] for n in names], key)
        else:
            require(
                probe["stock"] == probe["restored"] == r["rgb"]
                and probe["alternate"] == [prior[n] for n in names],
                key,
            )
    require(sum(z["count"] for z in latents.values()) == 5767168, "latent count")
    require(set(read("final1-kernels.json").values()) == {408}, "kernel audit")
    report("Latest", stock, samples["final1"] + samples["repeat"], 0)
    print(
        "120 prediction hashes, 10 decoder input/output pairs and 11 RGB hashes agree with fresh stock."
    )


if __name__ == "__main__":
    attention()
    cases = json.loads((HERE / "manifest.json").read_text())["cases"]
    latest(cases, earlier(cases))
