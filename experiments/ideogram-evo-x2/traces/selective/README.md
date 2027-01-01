# EVO X2 selective attention measurements

[Kernel](../../src/selectq.hip) · [GPU replay](../../src/selective.py) · [Offline audit](../../verify.py) · [Paired times](paired.csv)

The North Sea poster went from **55.097 to 53.675 seconds** in the paired run. The original 111.347 s measurement is from an earlier session. All timings cover 12 BF16 steps at 1024 × 1024. The score kernel uses FP32 accumulation.

- [times.json](times.json) preserves execution order, seconds and SHA-256 of decoded RGB bytes. Negative rounds are warmups. Rounds 0–9 are measured. [paired.csv](paired.csv) places each pair on one row. The final timing series completed without flagged interference. Two interrupted warmup attempts were excluded. MIOpen warned about an unreadable system performance database during warmup. Both paths used the same software and decoder.
- [iqk.json](iqk.json) stores individual GPU event durations in milliseconds. The control is `-1`, the selected variant is `10`. The screen used three warmups and eight samples per candidate. The follow-up used three warmups and 16 samples. The group names give batch times heads, then sequence length.
- [main.json](main.json) and the nine other case files contain 408 visits per request. [pair.json](pair.json) has two images. Compare each `images` entry with the [stock digests](../reference-rgb.json). The extra probes make `instrumented_s` unsuitable for speed claims. An interrupted batch attempt was repeated with the same [source manifest](manifest.json). The manifest also identifies local binaries and capture scripts by hash. We exclude compiled libraries, weights, private images and environment-specific launchers.
- The original three per-operation profiles are [one directory up](../). This run recorded paired wall times, score timings and attention probes. It did not capture a fourth full per-operation profile.

## What the AOTriton probes measured

[ROCm/AOTriton #309](https://github.com/ROCm/aotriton/pull/309) changes dispatch for short queries. We ran the compiled selector and the two GPU images built with ROCm/triton aa3cf1a on the actual block inputs. The full sequence stayed on its original path. In single-image requests we separately tested the last 40, 41 or 43 queries with all keys. The two-image batch kept the original selection.

- `full` and `tail` contain the original and proposed lookup indices. Indices 12 and 13 identify the one-wave and three-wave images in this build.
- Each `bits` triple counts differing BF16 elements between the two AOTriton results, differing elements between three waves and exact HIP, and all elements compared. These counts describe intermediate values, not pixels.
- `events` contains 30 GPU timings per setting in milliseconds after five warmups at zero-based visits 0, 203 and 407. Across the samples the median fell from 0.736 to 0.643 ms.

Both AOTriton variants agreed on all 695,623,680 elements. They differed from HIP on 97,831,706. Only HIP results fed the pipeline. The paired poster gain comes from dividing **key columns** inside the score multiplication. It does not measure a gain from AOTriton or splitting query rows.
