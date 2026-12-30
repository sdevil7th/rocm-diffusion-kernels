// GroupNorm + SiLU inference for contiguous NCHW BF16 tensors.
// The caller verifies the tensor metadata, device, alignment and workspace size.
#include <hip/hip_runtime.h>
#include <cstdint>

#ifndef GN_FETCH
#define GN_FETCH 0
#endif
#ifndef GN_VEC
#define GN_VEC 8
#endif
#ifndef GN_THREADS
#define GN_THREADS 256
#endif
#ifndef GN_INLINE
#define GN_INLINE 0
#endif

namespace {
using Bits = uint16_t;
using Vector = Bits __attribute__((ext_vector_type(GN_VEC)));
struct Moments { float mean, m2; };

constexpr int chains = 512;
constexpr int threads = GN_THREADS;
constexpr int vector_size = GN_VEC;

__device__ __forceinline__ float expand(Bits x) {
    return __uint_as_float(static_cast<uint32_t>(x) << 16);
}

__device__ __forceinline__ Bits round_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    return static_cast<Bits>((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}

// Every pair has equal population. Preserve the two trees (within a wave,
// then across waves) of the reference instead of flattening the reduction.
template<int Count>
__device__ __forceinline__ Moments merge(Moments a, float n) {
    #pragma unroll
    for (int offset = Count / 2; offset; offset /= 2) {
        float delta = __shfl_down(a.mean, offset) - a.mean;
        float right = __shfl_down(a.m2, offset);
        a.mean += delta * 0.5f;
        a.m2 = (a.m2 + right) + delta * delta * (n * 0.5f);
        n *= 2.f;
    }
    return a;
}

template<int Wave>
constexpr int items = GN_FETCH ? GN_FETCH : (Wave == 32 ? 8 : 16);

template<int Wave, bool Full>
__global__ void partials(const Bits* __restrict__ x, Moments* scratch, int length) {
    const int group = blockIdx.x / (chains / Wave);
    const int lane = (blockIdx.x % (chains / Wave)) * Wave + threadIdx.x;
    const Bits* src = x + group * length + lane;
    const int size = length / chains;
    Moments a{0.f, 0.f};
    // Fetch several loads before the dependent arithmetic. Each thread still
    // consumes the original strided subsequence in its original order.
    constexpr int tile = items<Wave>;
    #pragma unroll 1
    for (int i = 0; i < size; i += tile) {
        Bits values[tile];
        #pragma unroll
        for (int j = 0; j < tile; ++j)
            if (Full || i + j < size) values[j] = src[(i + j) * chains];
        #pragma unroll
        for (int j = 0; j < tile; ++j) {
            if (!Full && i + j >= size) break;
            float value = expand(values[j]);
            float delta = value - a.mean;
            a.mean += delta / static_cast<float>(i + j + 1);
            a.m2 += delta * (value - a.mean);
        }
    }
    a = merge<Wave>(a, static_cast<float>(size));
    if (threadIdx.x == 0) scratch[blockIdx.x] = a;
}

struct Stats { Bits mean, inv; };

template<int Wave>
__device__ __forceinline__ Stats finalize(const Moments* scratch, int group, int length, float eps) {
    constexpr int waves = chains / Wave;
    // Only lanes 0..waves-1 of each wave contribute to the leader.
    Moments a = scratch[group * waves + threadIdx.x % waves];
    a = merge<waves>(a, static_cast<float>(length / waves));
    // PyTorch casts eps through the input type before promoting it for
    // the variance computation. This matters for nearly constant inputs.
    float epsilon = expand(round_bf16(eps));
    return {round_bf16(a.mean), round_bf16(rsqrtf(a.m2 / length + epsilon))};
}

template<int Wave>
__global__ void finish(const Moments* scratch, Stats* stats, int length, float eps) {
    Stats s = finalize<Wave>(scratch, blockIdx.x, length, eps);
    if (threadIdx.x == 0) stats[blockIdx.x] = s;
}

template<int Wave>
__global__ void activate(const Vector* __restrict__ x, const Stats* stats,
                         const Bits* weight, const Bits* bias,
                         const Bits* silu, Vector* __restrict__ y,
                         int channels, int groups, int spatial, const Moments* scratch,
                         int length, float eps) {
    const int row = blockIdx.y;
    const int channel = row % channels;
    const int group = row / (channels / groups);
    float mean, inv;
    if constexpr (GN_INLINE) {
        // A second option for small maps. Repeat the final merge per wave
        // rather than launching a separate kernel. Broadcast before masking.
        Stats s = finalize<Wave>(scratch, group, length, eps);
        mean = __shfl(expand(s.mean), 0, Wave);
        inv = __shfl(expand(s.inv), 0, Wave);
    } else {
        mean = expand(stats[group].mean);
        inv = expand(stats[group].inv);
    }
    float a = expand(weight[channel]) * inv;
    float b = expand(bias[channel]) - a * mean;
    int col = blockIdx.x * threads + threadIdx.x;
    if (col >= spatial / vector_size) return;
    int index = row * (spatial / vector_size) + col;
    Vector input = x[index], result;
    #pragma unroll
    for (int i = 0; i < vector_size; ++i) {
        // Round before activation, just as two separate operators would.
        result[i] = silu[round_bf16(a * expand(input[i]) + b)];
    }
    y[index] = result;
}

template<int Wave>
int launch(const Bits* x, const Bits* weight, const Bits* bias, const Bits* silu,
           Moments* scratch, Bits* stats, Bits* y, int batch, int channels,
           int spatial, int groups, float eps, hipStream_t stream) {
    int length = (channels / groups) * spatial;
    int count = groups * batch;
    const int blocks = count * (chains / Wave);
    if (length % (chains * items<Wave>) == 0)
        partials<Wave, true><<<blocks, Wave, 0, stream>>>(x, scratch, length);
    else
        partials<Wave, false><<<blocks, Wave, 0, stream>>>(x, scratch, length);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    static_assert(sizeof(Stats) == 2 * sizeof(Bits));
    Stats* final_stats = reinterpret_cast<Stats*>(stats);
    if constexpr (!GN_INLINE) {
        finish<Wave><<<count, Wave, 0, stream>>>(scratch, final_stats, length, eps);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    dim3 grid((spatial / vector_size + threads - 1) / threads, batch * channels);
    activate<Wave><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const Vector*>(x), final_stats, weight, bias, silu,
        reinterpret_cast<Vector*>(y), channels, groups, spatial, scratch, length, eps);
    return hipGetLastError();
}
} // namespace

extern "C" int group_norm_silu_v1(
    const Bits* x, const Bits* weight, const Bits* bias, const Bits* silu,
    Moments* scratch, Bits* stats, Bits* y, int batch, int channels, int spatial,
    int groups, float eps, int wave, hipStream_t stream) {
    if (!x || !weight || !bias || !silu || !scratch || !stats || !y ||
        batch <= 0 || channels <= 0 || spatial <= 0 || groups <= 0 ||
        channels % groups || spatial % vector_size || !(eps > 0) ||
        int64_t(batch) * channels > 65535 ||
        int64_t(batch) * channels * spatial > INT32_MAX ||
        (channels / groups) * spatial % chains ||
        ((uintptr_t(x) | uintptr_t(y)) & 15)) return -1;
    #define RUN(W) launch<W>(x, weight, bias, silu, scratch, stats, y, batch, channels, spatial, groups, eps, stream)
    if (wave == 32) return RUN(32);
    if (wave == 64) return RUN(64);
    return -2;
}
