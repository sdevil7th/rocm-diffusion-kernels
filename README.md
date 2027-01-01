# ROCm diffusion kernels

## Ideogram 4.6 on the EVO X2

The [EVO X2 benchmark, HIP kernels and traces](experiments/ideogram-evo-x2/) show how a 1024 × 1024 poster went from **111.347 to 49.174 seconds** on a Radeon 8060S. All 12 BF16 steps ran and all 11 images matched stock pixel for pixel. [Scheduling six heads at a time](experiments/ideogram-evo-x2/src/overlap/pipeline50.py) lets the GPU start normalizing one group while scoring the next. With revised matrix layouts and fused HIP operations, [all ten timed requests](experiments/ideogram-evo-x2/traces/overlap/timings.csv) finished under 50 seconds. See the [evidence and limits](experiments/ideogram-evo-x2/traces/overlap/).

## Ideogram 4.6 on the MI300X

The [MI300X benchmark, HIP and Triton kernels, and traces](experiments/ideogram-mi300x/) cover two rentals. The latest ran the same poster in **1.889 seconds**, down from 3.228 seconds. All 11 images matched stock on that machine. The [attention log](experiments/ideogram-mi300x/traces/attention.log) shows why we tested splitting 4,137 queries into 4,096 and 41. The [comparison](experiments/ideogram-mi300x/#why-did-splitting-the-queries-help) explains why that result did not transfer to the EVO X2.

## GroupNorm and SiLU

This experimental HIP implementation for PyTorch inference combines **GroupNorm and SiLU** in BF16. A small Diffusers adapter lets you try it on the part of an image generator that converts a latent tensor into pixels.

On a Radeon 8060S, the individual operation ran **1.81–2.40×** as fast across five shapes. Six pretrained 512 × 512 decoders ran **1.04–1.06×** as fast. All six reproduced the original decoder tensors bit for bit on the tested inputs. Most decoder time is spent outside these two operations.

On an AMD Instinct MI300X, the same six decoders ran **1.51–1.52×** as fast at 512 × 512 and **1.57–1.58×** as fast at 1024 × 1024. All 24 test decodes matched the PyTorch tensors and RGB pixels. These figures cover the decoder only.

[EVO X2 results and checkpoints](docs/evo-x2.md) · [MI300X results and reproduction steps](docs/mi300x.md) · [HIP source](rocm_diffusion_kernels/group_norm.hip) · [Validation runner](benchmarks/decoder.py)

## Try one layer

Use a Linux environment with ROCm PyTorch already installed, plus a matching HIP compiler and headers. Check that `hipcc` is on your PATH. If headers are separate, set `HIP_HEADERS` to the directory containing `hip/hip_runtime.h`. Importing the package does not compile code. Creating the operator compiles one shared library in a temporary directory and initializes a 128 KiB activation table. Reuse that instance.

```bash
git clone https://github.com/sdevil7th/rocm-diffusion-kernels.git
cd rocm-diffusion-kernels
python -m pip install --no-deps .
python -m benchmarks.pair
```

```python
import torch
from rocm_diffusion_kernels import GroupNormSiLU

op = GroupNormSiLU(verify=True)
norm = torch.nn.GroupNorm(32, 128, eps=1e-6, device="cuda", dtype=torch.bfloat16).eval()
x = torch.randn(1, 128, 256, 256, device="cuda", dtype=torch.bfloat16)
with torch.inference_mode():
    y = op(x, norm, strict=True)
```

PyTorch uses the `cuda` device name on ROCm. With `verify=True`, every HIP call also runs the PyTorch reference and raises on any changed BF16 bit. This synchronizes the device. Disable verification for timing only after checking the actual inputs and software stack. With `strict=True`, an ineligible call raises instead of using PyTorch. The counters `op.calls` and `op.fallbacks` show which path ran.

## Try a decoder

Install the optional dependencies with `python -m pip install ".[decoder]"` in your ROCm environment. Run the commands from the checkout. Supply a **local** Diffusers VAE directory with a config and a single safetensors file. The runner never downloads weights. It supports AutoencoderKL and AutoencoderKLFlux2 in eager BF16 and writes a new JSON file for each run.

```bash
python -m benchmarks.decoder "$VAE" --size 512 1024 --check-only --output check.json
python -m benchmarks.decoder "$VAE" --size 512 --warmups 5 --runs 10 --output timings.json
```

The first input comes from encoding a generated test pattern or your own `--image`. The second is seeded random noise. The runner checks every substituted operation, the raw decoder output and converted RGB pixels. It refuses to report an all-fallback run. See [the measurement notes](docs/evo-x2.md) for timing boundaries.

To test an existing BF16 VAE and a latent tensor prepared for that decoder, use the scoped adapter. Use a dedicated model instance. The adapter temporarily replaces adjacent modules in the decoder and restores them on exit, including after an exception. It leaves the encoder alone.

```python
from rocm_diffusion_kernels.decoder import fused_decoder

vae.eval()
with torch.inference_mode():
    reference = vae.decode(z).sample
    with fused_decoder(vae, op):
        candidate = vae.decode(z).sample
    assert torch.equal(reference.view(torch.int16), candidate.view(torch.int16))
```

## Compare launch settings

From the checkout, run `python -m benchmarks.sweep --output launch.json` on an idle ROCm GPU. It screens 13 distinct settings on eight decoder shapes. These change how many values a thread reads, how many threads write the output and whether the final statistics are computed separately or inside the output kernel. The order of additions stays fixed.

The runner compares BF16 bits with PyTorch before timing and checks the result of every call after stopping the timer. A mismatch anywhere disqualifies that setting across all shapes. It takes five warmups and ten measurements per setting, then repeats in reverse order. A winner must lower the median by more than 1% in both orders. A winner of `"0"` means keep the default.

The report never changes the operator automatically. For example, to check the setting selected for a 128-channel, 512 × 512 activation on the same device and software stack, use the following code.

```python
import json
from pathlib import Path
from rocm_diffusion_kernels import GroupNormSiLU, LaunchConfig

report = json.loads(Path("launch.json").read_text())
key = report["shapes"]["128x512"]["winner"]
op = GroupNormSiLU(config=LaunchConfig(**report["configs"][key]), verify=True)
```

Recheck on actual model inputs and time the entire decoder before using a setting. The fastest single layer can still slow down a complete decode.

## How the kernel works

1. Each group has 512 running estimates of its mean and variance. Separate HIP workgroups process these in parallel. Each one contains a single hardware wave, 32 lanes on gfx1151 or 64 on gfx942.
2. The second launch combines partial results in the same two-level reduction order as the reference. It rounds epsilon, the mean and the reciprocal standard deviation at the BF16 boundaries used by PyTorch.
3. The last launch applies the learned scale and bias, rounds to BF16, and looks up SiLU for that exact bit pattern. The table comes from PyTorch on the same device. This avoids writing a full normalized tensor to memory and reading it back for activation.

The target behavior comes from PyTorch’s [GroupNorm](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/group_norm_kernel.cu), [block reduction](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/block_reduce.cuh) and [Welford operations](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/SharedReduceOps.h). A different build can change arithmetic. Recheck after upgrading.

## Scope

- **Tested on hardware** — Radeon 8060S (gfx1151) and AMD Instinct MI300X (gfx942). Construction rejects other GPU targets.
- **Fast path** — finite BF16 inputs in contiguous NCHW order, a 16-byte aligned input pointer, affine BF16 GroupNorm on the same device in eval mode, no gradients or autocast. Spatial area must divide evenly by eight and each group must contain a multiple of 512 elements. The implementation bounds indexing to signed 32 bits and batch times channels to 65,535.
- **Fallback** — after successful construction, unsupported tensors and modes use ordinary PyTorch. A compiler or kernel launch failure raises. Use plain, unhooked modules. Training, offloading, graph capture, compilation, concurrent use of the same decoder and model serialization inside the context are outside the adapter’s scope.
- **Quality** — equality is an observation for specific models, inputs and builds. Test your own workload before enabling the fast path. The benchmark forces the same BF16 dtype on both sides, including when a pipeline would ordinarily decode in FP32.

## Tests

```bash
python -m unittest discover -s tests -v
python -m benchmarks.stress --trials 512
```

The unit suite skips GPU tests without ROCm and skips the decoder integration tests without Diffusers. The stress runner requires ROCm and exercises low variance, small magnitudes and different channel counts. [Run the same checks on MI300X](docs/mi300x.md).
