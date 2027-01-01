# 49.174 seconds on the Radeon 8060S

Start with [the ten measured posters](timings.csv) and [the RGB checks](checks.json). The prompt, noise hashes, software and model revision are in [the original workload record](../records/stack.json). Each request used 12 BF16 steps. The 11 images came from ten requests, including one batch of two.

## What to compare

- [times.json](times.json) records five warmups (indices −5 to −1) and ten timed runs (0 to 9). All 15 returned the stock poster hash. No sample required a retry. The ten measurements ranged from 49.144 to 49.253 seconds, with a sample standard deviation of 0.035 seconds. Timing includes prompt encoding through RGB output. The model and kernels were already loaded.
- [first.json](first.json) and [checks.json](checks.json) are separate qualification passes. The first used revised projections and attention kernels. The second added the grouped schedule, padded outputs, fused rotation, decoder operations and host pacing. Each request checked the full sequence of 408 BF16 block outputs and compared the image bytes with the [stock panel](../reference-rgb.json). The elapsed fields include validation work or cold starts. Use the independent timing file for performance.
- [Run excerpts](run.txt) include the decoder counters. During qualification 250 calls matched the original GroupNorm and SiLU outputs bit for bit. Another 40 calls used the ordinary PyTorch path. A brief machine-activity alert occurred during qualification, before the five warmups. The original run also reported a missing MIOpen tuning database at startup.
- The [previous 53.675 s result](../selective/paired.csv) and the [stock 111.347 s result](../speedups.csv) came from earlier sessions. The improvement of 4.501 seconds combines multiple changes. The timing records do not establish the exact saving from each change.

## Why six heads?

[The schedule sweep](bench/tests-pipeline50.json) tested different group sizes, launch orders and buffer reuse. In the [follow-up probe](bench/widened.json), read `base` for all heads together and `3-False` for the implementation used in the final run. Mode 3 submits the score groups before the value multiplications. False means scores and probabilities use separate storage. Some in-place variants measured slightly faster. We used separate storage in the model.

| Images | Positions | Sequential (ms) | Six heads per group (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 4,137 | 54.344 | 48.873 |
| 1 | 4,136 | 51.767 | 47.277 |
| 1 | 4,139 | 54.824 | 49.806 |
| 2 | 4,137 | 107.523 | 98.880 |

The entries are medians of GPU events on synthetic inputs. The [test](../../src/overlap/widened.py) required bitwise agreement on the output before recording each shape. It measured the two schedules using the same new kernels. The records contain durations, without a hardware timeline of overlapping instructions.

## Follow the code

1. [best.py](../../src/overlap/best.py) builds the block. [widened.py](../../src/overlap/widened.py) installs the final layout and calls the [two-stream schedule](../../src/overlap/pipeline50.py). [q1.hip](../../src/overlap/q1.hip) uses candidate 35 and [v0.hip](../../src/overlap/v0.hip) uses candidate 4.
2. The [projection sweep](bench/compare50.json) and [output stride test](bench/tests-pitch.json) record milliseconds. The projection indices 0 to 3 denote QKV, attention output, gate/up and down. The final code uses a gap of 384 BF16 values for QKV and gate/up outputs. The [rocBLAS wrapper](../../src/overlap/slab.hip) uses the second integer argument as the output row stride in its single-matrix path.
3. [The rotation probe](bench/tests-rotation.json) used unpadded inputs. Compare variant 1 against base. [wide.hip](../../src/overlap/wide.hip) reads the padded layout in the final run. [The decoder probe](bench/tests-decode50.json) uses random latents and reports milliseconds for just the decoder. [Host pacing](bench/powers2.json) reduced CPU usage in a synthetic loop but had little impact on latency.
4. [The final benchmark](../../src/overlap/final50.py) uses the [image checks and synchronized timing loop](../../src/overlap/actual.py). The public driver replaces local launch paths and uses the package's HIP_HEADERS setting. The archived HIP sources are the measured versions. [The manifest](manifest.json) checks the published files. Run `python3 verify.py` from the [experiment directory](../../) to verify the archive offline.
