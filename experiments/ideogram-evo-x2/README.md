# Ideogram 4.6 on the EVO X2

**111.347 → 55.277 seconds per poster, 2.014× as fast.** On a GMKtec EVO X2 with integrated Radeon 8060S graphics, all 11 optimized images matched the original RGB bytes on the same machine. Each request kept all 12 BF16 steps and ran all 34 transformer blocks at every step.

[Article and film](https://sourav-das.in/blogs/ideogram-4-6-on-amd/) · [Final block implementation](src/xchamp.py) · [Request timings](traces/timings.csv) · [GPU measurements](traces/profile.csv) · [RGB checks](traces/quality.csv) · [Query split](#why-keep-all-4137-queries-together)

## Check the result in a minute

From a checkout of this repository, run the following with Python 3.10 or newer. The offline check needs only the standard library.

```bash
cd experiments/ideogram-evo-x2
python3 verify.py
```

The verifier recomputes all five medians from individual samples, checks the recorded source and image hashes, and reconciles 18,360 HIP event durations with the tables. To inspect a step or block, open [traces/index.html](traces/index.html) locally in a browser. The viewer works offline. Start with **Down projection**, then choose **Weighted values**.

The archive contains timings and RGB digests. The GPU runner described below generates both image sets locally and compares their actual bytes. The model weights, private inputs, compiled libraries and generated PNGs are excluded.

## Where the 56 seconds went

Each row builds on the previous version. The last column is the difference between adjacent medians. A row can combine several changes.

| One 1024 × 1024 poster | Median | Speedup over stock | Time saved in this step |
| --- | ---: | ---: | ---: |
| Original BF16 pipeline | 111.347 s | 1.000× | — |
| Dense attention and combined projections | 100.777 s | 1.105× | 10.569 s |
| Custom HIP attention and fused operations | 67.259 s | 1.656× | 33.519 s |
| Grouped columns and revised row spacing | 59.304 s | 1.878× | 7.955 s |
| Prefetch and further layout changes | **55.277 s** | **2.014×** | **4.027 s** |

The timed request was the North Sea poster, seed 1, guidance 1, batch one. Each process ran five warmups and ten synchronized measurements. Timing starts just before pipeline invocation and ends after the PIL image is ready and the GPU has synchronized. It includes prompt encoding, denoising and decoding. Model loading, weight preparation, kernel compilation, file writes and comparisons are outside the measured window.

The stock and dense measurements came from earlier sessions on the same EVO with matching software, inputs and references. The final ten calls ranged from 55.242 to 55.307 s. The median cleared the half-time target by 0.396 s, a small enough margin that a different system or thermal state could change the result. See [sample statistics](traces/speedups.csv) and the [software and prompt record](traces/records/stack.json).

### 1. Combine repeated reads

The query, key and value projections all read the same input. We [combined their weights](src/scripts/ideogram46_optimize.py) once so one multiplication could produce all three. We also combined the gate and up projections. [Dense attention](src/densemath.py) uses explicit FP32 matrix products and softmax for these unmasked inputs.

### 2. Keep the sums in the right order

Adding the same products in a different order can change the rounded answer. A cancellation experiment on the Radeon suggested a repeating pattern in groups of 32 output columns for the first attention multiplication. Several orders can give the same answer. We used the observed pattern as a starting point and checked the actual outputs.

The [first HIP version](src/xwinner.py) combined normalization, positional rotation, gates and residual work around the large multiplications. The final version uses [xq4.hip](src/xq4.hip) for query × key, ordinary FP32 softmax and [xpf3.hip](src/xpf3.hip) to apply the resulting weights to values. [xmean.hip](src/xmean.hip) and [xstride2.hip](src/xstride2.hip) implement the surrounding reductions and fused operations. Attention accumulates in FP32 and returns to BF16 at the original boundaries.

### 3. Leave room between rows

A row of the feed-forward input still holds 12,288 numbers. In the [strided version](src/xbest.py), the next row starts 12,352 elements later. The 64 unused slots change the layout without adding multiplications. The gate writes directly into that layout. Across 408 block visits the down projection dropped from 11.285 to 5.575 s. We also grouped attention columns with compatible accumulation orders.

On one captured layer, a separate [row-spacing test](traces/row-spacing/repeat2.json) measured 26.602 ms originally, 12.379 ms when both matrices were ready, and 13.646 ms including a fresh input copy. [Reversing trial order](traces/row-spacing/reverse2.json) and [testing another layer](traces/row-spacing/block2.json) also favoured the gap. Include the copy when your model has to perform it on each call.

### 4. Load the next tile early

The [final version](src/xchamp.py) reads upcoming data into registers while multiplying the current tile. Normalization writes directly into the layout required for the combined query, key and value projection. The input gap is 32 elements and the weight gap is 288. The weighted value multiplication dropped from 12.897 to 8.988 s. The down projection got slightly slower, but the total time fell.

## Read the traces

Each column below is a **single instrumented call**. GPU events, validation hooks and first-use work add overhead. The 2.014× result uses the independent warmed requests above.

| Seconds summed over 408 visits | [First HIP](traces/raw/xtrace.json) | [Strided](traces/raw/xtraceplus.json) | [Prefetch](traces/raw/xtracelast.json) |
| --- | ---: | ---: | ---: |
| Query × key | 13.040 | 10.800 | 10.163 |
| Softmax | 5.252 | 5.237 | 5.269 |
| Attention weights × values | 13.083 | 12.897 | 8.988 |
| Feed-forward down projection | 11.285 | 5.575 | 5.685 |
| All transformer blocks | 65.990 | 57.260 | 53.461 |
| Instrumented request, wall clock | 69.416 | 60.657 | 56.872 |

- [Per-step CSV](traces/steps.csv) and [per-block CSV](traces/blocks.csv) use milliseconds and one-based indexes. The block duration encloses the operation timings. The normalization total includes four calls per visit.
- The [recording scripts](src/xtracelast.py) use PyTorch’s ROCm interface to record event pairs. The raw JSON stores durations in milliseconds and total wall time in seconds. These recordings lack absolute timestamps and stream information, so they cannot reconstruct a Perfetto timeline.
- The [earlier stock recording](traces/raw/stock-boundaries.json) has relative timestamps in milliseconds at transformer entry, block entry and transformer exit. It includes first-use overhead. The dense version has request timings only.
- Ten requests produced 11 images including one two-image batch. All four optimized versions matched the same [stock digests](traces/reference-rgb.json). Each saved panel was checked separately from timing. No FP8, skipped layers, distillation or reuse of earlier model answers contributed to these results.

## Why keep all 4,137 queries together?

The poster has 4,096 image tokens and 41 text tokens. Splitting the **queries only** lets us make two attention calls. Both still use all 4,137 keys and values. The timed split includes joining the answers.

| Separate attention test | One call | 4,096 + 41 | Changed output values |
| --- | ---: | ---: | ---: |
| EVO X2, synthetic BF16 Flash Attention | 26.705 ms | 51.021 ms | 1,690,352 |
| MI300X, captured BF16 layer | 1.946 ms | 1.379 ms | 0 |

The [MI300X log](../ideogram-mi300x/traces/attention.log) records the [split](../ideogram-mi300x/traces/attention.log#L6) and [full call](../ideogram-mi300x/traces/attention.log#L18). The [MI300X experiment](../ideogram-mi300x/) includes the probe and end-to-end results. On the EVO it was slower and changed intermediate values. The winning EVO implementation processes the full sequence. The input tensors, backends and software builds differ between the tests. Compare within each row. The count refers to intermediate attention values. No final images were scored in this probe.

The [EVO probe JSON](traces/evo-query-split.json) includes individual samples, layouts, ATen operators and output differences. Run the following from the [tested skill checkout](https://github.com/sdevil7th/optimize-diffusers-skill/tree/333d702c45d8c3a6874800163ca8660ea4a34299) to repeat the synthetic probe without model weights.

```bash
python scripts/probe_sdpa.py --heads 18 --dim 256 --kv 4137 \
  --queries 4137 4223 4224 --split-at 4096 --profile
```

## Reproduce on an EVO X2

This is a hardware-specific research benchmark. The target is Linux on a single visible gfx1151 device with sufficient shared memory. The recorded device exposed about 98 GiB. The kernels assume 18 heads of width 256, unmasked text-to-image sequences of 4,136, 4,137 or 4,139 tokens and batch size one or two. Use an idle machine. The full sequence of runs can take hours.

1. Prepare a Python 3.12 environment matching [stack.json](traces/records/stack.json). The tested setup used a PyTorch 2.9.1 ROCm 7.2 build, ROCm 7.13 system tools and [Diffusers at e4de371](https://github.com/huggingface/diffusers/tree/e4de37173a69081565cd9f93feb7861351122423). The runner checks package versions, model class hashes, input noise and GPU architecture. The general-purpose decoder extra in the parent package targets a different Diffusers release.
2. Make hipcc and HIP headers available. If necessary, set HIP_HEADERS to the directory containing hip/hip_runtime.h. Obtain the [pinned Ideogram 4.6 dev checkpoint](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/tree/3293483fef40536b15b2edbb9696ecb870432493) with your own authorized access. The benchmark runs offline.
3. From this folder, supply absolute paths and choose one mode.

```bash
export VENV=/path/to/rocm-python
export SNAP=/path/to/snapshots/3293483fef40536b15b2edbb9696ecb870432493
export EVO_OUTPUT=/path/to/existing/scratch
bash run.sh final
```

Use `bash run.sh all` instead to include the dense and two earlier HIP versions. Each invocation creates a new directory under EVO_OUTPUT. Keep it private. It includes local inputs, generated images, caches and compiled libraries. The stock capture also writes a block fixture to tmp. Never load fixtures from untrusted sources.

The [runner](run.sh) generates fresh stock images, checks an independent poster control, then measures stock and qualifies each selected implementation against those images. A mismatch stops the run. The final panel and poster timings are in results/xnext, and the final event durations are in results/xtracelast.json. To compare an existing pair of panels again, run `python compare_rgb.py /path/to/results/base /path/to/results/xnext` with Pillow installed.

The original benchmark sources in [src](src) retain the filenames used in the recorded hashes. The initialization code also constructs alternate Flash and Triton functions. The selected paths replace them before generation. The wrapper and offline verifier were added for publication. The saved GPU measurements predate that wrapper.

Inspired by [Sayak Paul’s B200 experiments](https://sayak.dev/posts/ideogram46-b200.html) and [optimization skill](https://github.com/sayakpaul/optimize-diffusers-skill). The reusable profiling tools are in [skill PR #1](https://github.com/sayakpaul/optimize-diffusers-skill/pull/1).
