# Ideogram 4.6 on the MI300X

**3.228 → 1.889 seconds per poster, 1.709× as fast.** We ran all 12 BF16 steps and all 34 blocks per step. The optimized pipeline produced the same RGB bytes as stock for all 11 images on that GPU. The older reference images tell a different story, explained [below](#which-images-matched).

[Original attention log](traces/attention.log) · [Three-row comparison](traces/attention.csv) · [Pipeline timings](traces/mi-final-times.csv) · [RGB checks](traces/mi-final-rgb.csv) · [Final block](src/winner.py) · [EVO X2 results](../ideogram-evo-x2/) · [Blog and video](https://sourav-das.in/blogs/ideogram-4-6-on-amd/)

## Why did splitting the queries help?

Think of each query as a question about the image and the prompt. We can ask the questions in two groups as long as **each group can still see every key and value**. The poster has 4,096 image tokens and 41 text tokens. Splitting only the queries put the first 4,096 on a 128-row boundary and left 41 for a second call.

| Query rows | Keys and values per call | Median | Changed BF16 values in the captured layer | Extra seeds matching exactly |
| --- | ---: | ---: | ---: | ---: |
| [4,137 together](traces/attention.log#L18) | 4,137 | 1.94604 ms | 0 | 4/4 |
| [4,096 + 41](traces/attention.log#L6) | 4,137 | 1.37916 ms | 0 | 4/4 |
| [Pad to 4,224 and crop](traces/attention.log#L4) | 4,137 | 1.05105 ms | 1 | 0/4 |

The split took **29.13% less time** including the join and contiguous output. Padding was faster still, but we rejected it because one output value changed. The timings establish a shape-dependent difference. They don't identify the exact cause in the backend.

The [original probe](src/attn_extra.py) used unmasked, non-causal attention with 18 heads of width 256. The [24-line log](traces/attention.log) includes two startup warnings, the software versions and tensor strides, then medians and bitwise comparisons for 21 variants. The command exited successfully. The saved record has no individual event samples or GPU timeline. The captured inputs are private. The four extra inputs were synthetic.

This was an **earlier single-layer experiment**. The final single-image pipeline uses [a custom Triton kernel](src/pitch_impl.py) over the full sequence. It handles the partial tile internally. On the [EVO X2 synthetic test](../ideogram-evo-x2/traces/evo-query-split.json), splitting took 51.021 ms versus 26.705 ms together and changed 1,690,352 values. Inputs and backends differed between devices.

## Check the numbers locally

From the repository root, run this with Python 3.10 or later. It uses only the standard library.

```bash
python experiments/ideogram-mi300x/verify.py
```

[The verifier](verify.py) checks the original attention log against the table, reads 170 poster timings across both rentals, checks 187 image comparison records and compares the saved tensor fingerprints. It checks the recorded evidence. To regenerate images, use the GPU runner below.

| MI300X rental | Stock median | Optimized median | Speedup | Match to local stock | Match to historical archive |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Earlier](traces/mi-poster.csv) | 3.438068 s | 1.896787 s | 1.813× | [11/11](traces/mi-rgb.csv) | 9/11 |
| [Latest](traces/mi-final-times.csv) | 3.228151 s | 1.888583 s | 1.709× | [11/11](traces/mi-final-rgb.csv) | 0/11 |

The latest machine finished slightly sooner. Its stock pipeline was also faster, so its relative speedup was smaller. To double the latest stock speed we needed 1.61408 s, another 274.5 ms off the measured time.

Each timing run used five warmups and ten synchronized wall-clock measurements in a fresh process. We pooled the 20 samples from two runs of the selected configuration, **rgb** and **repeat** on the earlier rental, **final1** and **repeat** on the latest. We used the faster of the two latest stock medians. We timed one 1024 × 1024 North Sea poster, seed 1, guidance 1, from text encoding through PIL output. Model loading, compilation, graph capture and file writes are outside the timer. The other nine requests test quality and include a two-image batch. [Prompts, seeds and model revision](manifest.json)

## What saved time?

1. **Put the weights in the order the GPU reads them.** We combined projections that share an input, [repacked weights once](src/gemm.py) and selected [hipBLASLt algorithms and workgroup mappings](traces/control.json) for the four main projections. [Mapping](src/mapping.hip) changes which GPU workgroup visits each output tile. We kept the reduction over input features intact.
2. **Produce the layout attention needs.** The [HIP kernel](src/pitch.hip) does normalization and rotary position encoding while separating the heads. Each head has room for 4,144 key and value rows. The [Triton kernel](src/pitch_impl.py) reads only real rows. It visits keys in order and uses a separate summation pattern for partial tiles, where rounding differences mattered.
3. **Reduce repeated launches.** The [text encoder](src/text_only.py) and [denoiser](src/strict.py) replay GPU graphs with fresh inputs. [Neighboring blocks](src/winner.py) compute their conditioning projections in pairs. Each step uses its own timestep. We used no activation reuse across steps, block skipping, FP8 or distillation.
4. **Spend less time turning the result into pixels.** Changing memory layout alone did little. The [earlier stage profiles](traces/mi-stages.csv) show the decoder at 96.32 ms before [fused GroupNorm + SiLU](../../rocm_diffusion_kernels/group_norm.hip), 63.14 ms after it and 58.25 ms with broader coverage. Finally we packed RGB bytes on the GPU before copying them to the CPU. The [six-model decoder study](../../docs/mi300x.md) has its own [measurements](traces/mi-decoders.csv).

Most of the gain was already present in the previous recipe. Remeasuring it on the latest machine gave 1.89550 s. The [final configuration](traces/final1-config.json) saved a further 6.92 ms. Small differences deserve caution because the runs were sequential. Two exploratory runs aborted while switching between GPU graphs. The figures above use completed, independent processes.

The [first profile](traces/final1-profile.json) put 14.59 ms in text encoding, 1,801.50 ms in denoising and 58.54 ms in decoding. [Repeat profile](traces/repeat-profile.json). These are GPU events from separate requests. The end-to-end measurements also include host work and transfers.

## Which images matched?

On the latest rental the [stock](traces/stock-raw.json), [optimized](traces/final1-raw.json) and [repeat](traces/repeat-raw.json) records agree across 120 denoiser predictions, ten decoder inputs and outputs, and all 11 RGB images. The untimed poster audit also checked [nine operations at all 408 blocks](traces/final1-kernels.json). These comparisons cover the listed inputs and software versions.

**Stock itself reproduced 0/11 historical images on the latest rental.** The poster differed at 568,653 pixels, by up to 5 out of 255 in a channel. All [5,767,168 BF16 values entering the decoder](traces/all-latents.json) matched across rentals. We traced the first difference to a decoder convolution. In a [separate diagnostic](traces/solver-aba.json), changing the MIOpen convolution algorithm from 107 to 88 restored the nine earlier single images. Switching back reproduced the new result. For the two-image batch, 107 to 137 recovered the earlier rental's pair, which already differed from the historical pair. That older discrepancy remains unresolved. We used no per-image solver overrides in the timed runs.

## Run the attention probes

With ROCm PyTorch on an MI300X, run from this directory.

```bash
python src/probe.py > synthetic.jsonl
# Optional, with your own trusted BF16 (q, k, v) tuple in the layout below
python src/attn_extra.py heads.pt
```

The [synthetic probe](src/probe.py) recreates the recorded strides and saves individual GPU event times for three variants and four seeds. It uses new inputs, so timings and bit differences can vary. For the original script use Q shaped `[1,4224,18,256]` with zero padding and K and V shaped `[1,4137,18,256]`. The recorded V has a token stride of 13,824 elements.

## Run the full pipeline

The [runner](run.sh) targets one MI300X VF (gfx942), Python 3.12, PyTorch 2.12.1+rocm7.2, Triton 3.7.1, Transformers 5.27.1 and [Diffusers 0.44.0.dev0](https://github.com/huggingface/diffusers/commit/e4de37173a69081565cd9f93feb7861351122423). Use a Linux environment with the matching ROCm compiler, hipBLASLt extension headers, rocBLAS, the pipeline dependencies and a local, authorized [Ideogram 4.6 dev snapshot](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev). Use the whole repository checkout because the runner shares the EVO projection helper and the package decoder. The model weights are excluded.

```bash
cd experiments/ideogram-mi300x
export SNAP=/absolute/path/to/snapshots/3293483fef40536b15b2edbb9696ecb870432493
export MI_OUTPUT=/absolute/path/to/existing/scratch
bash run.sh
```

The launcher compiles the HIP sources in a fresh directory, runs stock, the winner twice and stock again, and writes images, hashes, profiles and timings there. [The benchmark](src/benchmark.py) stops on a mismatch with local stock. Archive matches are reported separately. The recorded solver IDs depend on the installed libraries. An unavailable solver stops the run.

This is a smaller reproduction harness extracted from the campaign. It omits the search controller and uses the selected settings directly. The published measurements came from the original MI300X runs. The packaged launcher has had offline checks only.
