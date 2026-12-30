// BF16 RMS normalization for 18 x 256 heads or one 4608-wide row on gfx942.
// Build without FP contraction. The order of the FP32 sums matters here.
#include <hip/hip_runtime.h>
using U16 = unsigned short;
using Vec = U16 __attribute__((ext_vector_type(4)));

__device__ inline float decode(U16 u) {
    return __uint_as_float(static_cast<unsigned>(u) << 16);
}

__device__ inline U16 encode(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    return (u + 0x7fffU + ((u >> 16) & 1U)) >> 16;
}

template<int N>
__global__ void rms(const Vec* __restrict__ x, const Vec* __restrict__ w,
                    Vec* __restrict__ y, int rows, int stride, float eps) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 64;
    if (row >= rows) return;
    const int lane = threadIdx.x % 64;
    constexpr int heads = 4608 / N;
    const int start = (row / heads) * (stride / 4) + (row % heads) * (N / 4);
    float sums[4] = {};
    Vec xs[N / 256];
    #pragma unroll
    for (int i = 0; i < N / 256; ++i) {
        xs[i] = x[start + lane + i * 64];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = decode(xs[i][j]);
            sums[j] += v * v;
        }
    }
    float s = sums[0] + sums[1] + sums[2] + sums[3];
    #pragma unroll
    for (int offset = 1; offset < 64; offset *= 2)
        s += __shfl_xor(s, offset, 64);
    // Widen only after the FP32 mean and epsilon addition.
    float inv = ::rsqrt(double(s * (1.f / N) + eps));
    #pragma unroll
    for (int i = 0; i < N / 256; ++i) {
        int col = lane + i * 64;
        Vec weight = w[col], out;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            U16 rounded = encode(decode(xs[i][j]) * inv);
            out[j] = encode(decode(rounded) * decode(weight[j]));
        }
        y[row * (N / 4) + col] = out;
    }
}

extern "C" int launch(const Vec* x, const Vec* w, Vec* y, int rows,
                      int n, int stride, float eps, hipStream_t stream) {
    if (n == 4608)
        rms<4608><<<(rows + 3) / 4, 256, 0, stream>>>(x, w, y, rows, stride, eps);
    else if (n == 256)
        rms<256><<<(rows + 3) / 4, 256, 0, stream>>>(x, w, y, rows, stride, eps);
    else return 1;
    return hipGetLastError();
}
