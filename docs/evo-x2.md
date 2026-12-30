# GroupNorm + SiLU on the GMKtec EVO X2

These measurements use the original default kernel at `cdd7353`. They predate the optional launch settings.

On this Radeon 8060S, combining GroupNorm and SiLU cut roughly **11–15 ms** from a 512 × 512 VAE decode. The largest individual operation speedup was **2.40×**. In a decoder, convolutions and other operations still occupy most of the time.

## Pretrained decoders

Each row uses a separate safetensors file. The links identify the exact VAE revisions. Times are median wall milliseconds for a single complete `vae.decode` call at 512 × 512. Every row matched the original BF16 decoder output and the resulting RGB pixels at both 512 × 512 and 1024 × 1024 on the tested inputs.

| Checkpoint | Latent channels | PyTorch (ms) | With HIP (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/tree/3293483fef40536b15b2edbb9696ecb870432493/vae) | 32 | 253.76 | 243.00 | 1.044× |
| [AuraFlow v0.3](https://huggingface.co/fal/AuraFlow-v0.3/tree/2cd8588f04c886002be4571697d84654a50e3af3/vae) | 4 | 259.41 | 244.79 | 1.060× |
| [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6/vae) | 16 | 257.38 | 242.91 | 1.060× |
| [Latte-1](https://huggingface.co/maxin-cn/Latte-1/tree/0653024365272f061fc44d1078134df22842b687/vae) | 4 | 258.19 | 243.62 | 1.060× |
| [FLUX.1 Canny dev](https://huggingface.co/black-forest-labs/FLUX.1-Canny-dev/tree/27c3d8bdc17509b47cf4fd9ba25ab1c7508a69a2/vae) | 16 | 257.70 | 244.32 | 1.055× |
| [FLUX.3 image klein](https://huggingface.co/black-forest-labs/flux-3-image-klein/tree/8454017f9ebaada30c998fccd9f67a80c7580f68/vae) | 32 | 258.53 | 243.78 | 1.061× |

In a separate Ideogram 4.6 dev benchmark at 1024 × 1024, the median decode went from 1,288.80 to 1,219.24 ms (1.057×). This timing used the built-in pattern and the same five warmups and ten measurements per order. The other five models were checked for correctness at 1024 without timing them.

The two decoder classes were AutoencoderKL and AutoencoderKLFlux2. Six checkpoint files do not imply six independent architectures. The local Z-Image Turbo and FLUX.1 Krea VAE files had identical SHA-256 hashes, so only one appears here.

## What the comparison covers

- Radeon 8060S (gfx1151, wave32), PyTorch 2.9.1+rocm7.2.0.git7e1940d4, HIP compiler 7.13.99004, Diffusers 0.43.0. The benchmark used eager BF16 on both sides. Some pipelines ordinarily use a different dtype. MIOpen warned that its device-specific tuning database was unavailable. Both sides used the same environment.
- For every checkpoint and resolution, the runner checks an encoded image and a seeded random latent. At 512 it encoded the built-in pattern. At 1024 it encoded a travel poster. Each decode used 25 HIP pairs and four PyTorch fallbacks for noncontiguous inputs. Each HIP result was compared to unfused PyTorch before timing. All 24 decoder comparisons matched, including the raw bits before RGB conversion.
- For timing, each path got five warmups and ten measured calls, first PyTorch then HIP, then in reverse order. The tables use the median of the 20 calls per path. The 512 decoder improvement held in both orders for all six checkpoints. Every timed output and warmup was also checked. Synchronization brackets each call. Model loading, encoding, compilation, adapter setup, verification and RGB conversion are outside the timed region.
- These are decoder measurements. They say nothing about how much time a whole sampling pipeline will save. Decoding a poster or random latent does not exercise a denoiser or establish equivalence across devices.

## One GroupNorm + SiLU pair

Batch one, square feature maps, 32 groups, epsilon 0.000001, random BF16 input and learned-parameter shapes with random scale and bias. Measurements include allocating the output and scratch space. Input creation and building the activation table are excluded.

| Channels | Width and height | PyTorch (ms) | HIP (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 64 | 0.07582 | 0.04193 | 1.808× |
| 512 | 128 | 0.37194 | 0.16463 | 2.259× |
| 256 | 256 | 0.94455 | 0.39360 | 2.400× |
| 128 | 512 | 1.93603 | 0.83300 | 2.324× |
| 128 | 1024 | 7.92042 | 3.50838 | 2.258× |

## A mismatch the real decoders missed

The initial kernel passed the checkpoint tests. Nearly constant groups exposed a problem. When the variance is tiny, the epsilon added to it matters. Passing epsilon in FP32 kept more digits than [the PyTorch path](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/group_norm_kernel.cu#L611-L639), which rounds it to the input dtype first. Matching that step removed the discrepancy. The final kernel passed 3,072 comparisons across six shapes, two epsilon values and four input distributions.

To reproduce the timings from a checkout, use `python -m benchmarks.pair` and the [decoder runner](../benchmarks/decoder.py) with `--size 512` and no image argument. For a separate high-resolution check, use `--size 1024 --image poster.png --check-only` with your own image. No weights or input images are included.
