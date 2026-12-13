// Standalone SM70 value-cache experiment. See README.md for source references.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int dim = 256;
constexpr int rows_per_warp = 32;
constexpr int max_rows = 262144;
constexpr int groups = dim / 128;
static_assert(QK8_0 == 32 && sizeof(block_q8_0) == 34, "unexpected Q8_0 layout");

static void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CUDA(call) check((call), __LINE__)

template <typename T> static T * allocate(size_t count) {
    T * result;
    CUDA(cudaMalloc(&result, count * sizeof(T)));
    return result;
}

// Dyadic values make the original, unquantized reference reproducible on host and device.
static __host__ __device__ float value(int row, int d) {
    if (!row) return 0.f;
    unsigned x = row * dim + d;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    x ^= x >> 16;
    return (int(x & 2047) - 1024) * ((x >> 24) == 0 ? 0x1p-7f : 0x1p-10f);
}

static __host__ __device__ float weight(int row) { return float(1 + row % 16); }

// One warp packs a V row. Q8_0 uses the rounding in ggml-cuda/cpy-utils.cuh.
// FP8 uses one positive power-of-two scale per 128 values in a separate plane.
static __global__ void pack(block_q8_0 * q8, uint8_t * fp8, uint8_t * scales, float * weights) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (lane == 0) weights[row] = weight(row);
    for (int group = 0; group < groups; ++group) {
        float amax = 0.f, v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = 128 * group + 32 * i + lane;
            v[i] = value(row, d);
            float peak = fabsf(v[i]);
            for (int s = 16; s; s >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, s));
            amax = fmaxf(amax, peak);
            const float scale = peak / 127.f;
            block_q8_0 & b = q8[(row * dim + d) / 32];
            if (lane == 0) b.d = __float2half_rn(scale);
            b.qs[lane] = int8_t(roundf(v[i] * (scale ? 1.f / scale : 0.f)));
        }
        int e = 0;
        if (amax > 0) {
            e = ilogbf(amax) - 8;
            e += amax > ldexpf(448.f, e);
        }
        if (lane == 0) scales[row * groups + group] = uint8_t(e + 127);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            fp8[row * dim + 128 * group + 32 * i + lane] =
                __nv_cvt_float_to_fp8(ldexpf(v[i], -e), __NV_SATFINITE, __NV_E4M3);
        }
    }
}

// For finite E4M3FN, the half bits below represent x/256 including subnormals.
// The common scale range admits an exact half2 multiplier. Use FP32 otherwise.
static __device__ __forceinline__ float2 expand(unsigned bytes, int exponent) {
    const unsigned pair = __byte_perm(bytes, 0, 0x4140);
    const unsigned bits = (pair & 0x00800080u) << 8 | (pair & 0x007f007fu) << 7;
    const half2 h = __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
    if (exponent >= 105 && exponent <= 134) {
        const half m = __ushort_as_half((exponent - 104) << 10);
        return __half22float2(__hmul2(h, __half2half2(m)));
    }
    const float2 f = __half22float2(h);
    return make_float2(ldexpf(f.x, exponent - 119), ldexpf(f.y, exponent - 119));
}

static __global__ void test_expansion(int * mismatches) {
    const int code = threadIdx.x, scale = blockIdx.x;
    if ((code & 127) == 127) return; // NaNs are never emitted for these inputs.
    const float2 got = expand(code | ((code ^ 128) << 8), scale);
    const int exp = (code >> 3) & 15, mant = code & 7;
    const float x = ldexpf((code & 128 ? -1.f : 1.f) * (exp ? 8 + mant : mant),
                           (exp ? exp : 1) - 10 + scale - 127);
    const float expected = scale >= 105 && scale <= 134 ? __half2float(__float2half_rn(x)) : x;
    if (got.x != expected || got.y != -expected) atomicAdd(mismatches, 1);
}

template <bool fp>
static __global__ void reduce_rows(const block_q8_0 * q8, const uint8_t * codes, const uint8_t * scales,
                                   const float * weights, float * partial) {
    const int chunk = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int d = (threadIdx.x % 32) * 8;
    float sum[8] = {};
#pragma unroll 1
    for (int row = chunk * rows_per_warp; row < (chunk + 1) * rows_per_warp; ++row) {
        const int offset = row * dim + d;
        const float w = weights[row];
        if constexpr (fp) {
            const uint2 p = *reinterpret_cast<const uint2 *>(codes + offset);
            const int scale = scales[offset / 128];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 x = expand((j < 2 ? p.x : p.y) >> (16 * (j & 1)), scale);
                sum[2*j] += x.x * w;
                sum[2*j+1] += x.y * w;
            }
        } else {
            const block_q8_0 & b = q8[offset / 32];
            const float s = __half2float(b.d);
#pragma unroll
            for (int j = 0; j < 8; ++j) sum[j] += (s * b.qs[d % 32 + j]) * w;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) partial[chunk * dim + d + j] = sum[j];
}

static __global__ void finish(const float * partial, float * out, int chunks) {
    const int d = blockIdx.x, lane = threadIdx.x;
    float sum = 0.f;
    for (int i = lane; i < chunks; i += 32) sum += partial[i * dim + d];
    for (int s = 16; s; s /= 2) sum += __shfl_down_sync(0xffffffff, sum, s);
    if (!lane) out[d] = sum / (8.5f * rows_per_warp * chunks);
}

int main() {
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p, 0));
    if (p.major != 7 || p.minor != 0) {
        std::fprintf(stderr, "Expected SM70 on visible device 0, found %s\n", p.name);
        return 2;
    }
    int * errors = allocate<int>(1);
    CUDA(cudaMemset(errors, 0, sizeof(int)));
    test_expansion<<<255, 256>>>(errors);
    int failures;
    CUDA(cudaMemcpy(&failures, errors, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA(cudaFree(errors));
    std::fprintf(stderr, "%s, E4M3FN decode mismatches %d / %d pairs\n", p.name, failures, 254 * 255);
    if (failures) return 3;

    auto * q8 = allocate<block_q8_0>(max_rows * dim / 32);
    auto * codes = allocate<uint8_t>(max_rows * dim);
    auto * scales = allocate<uint8_t>(max_rows * groups);
    auto * weights = allocate<float>(max_rows);
    auto * partial = allocate<float>(max_rows / rows_per_warp * dim);
    auto * out = allocate<float>(dim);
    pack<<<max_rows / 8, 256>>>(q8, codes, scales, weights);
    CUDA(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));

    std::puts("rows,pair,q8_us,fp8_us,speedup,q8_rel_l2,fp8_rel_l2");
    for (int rows : {4096, 32768, 131072, max_rows}) {
        const int chunks = rows / rows_per_warp;
        const auto run = [&](bool fp) {
            if (fp) reduce_rows<true><<<chunks/4, 128>>>(q8, codes, scales, weights, partial);
            else reduce_rows<false><<<chunks/4, 128>>>(q8, codes, scales, weights, partial);
            finish<<<dim, 32>>>(partial, out, chunks);
        };
        std::array<double, dim> reference{};
        for (int i = 0; i < rows; ++i)
            for (int d = 0; d < dim; ++d) reference[d] += value(i, d) * weight(i);
        for (double & v : reference) v /= 8.5 * rows;

        double error[2]{};
        for (int fp = 0; fp < 2; ++fp) {
            for (int i = 0; i < 8; ++i) run(fp);
            float actual[dim];
            CUDA(cudaMemcpy(actual, out, sizeof(actual), cudaMemcpyDeviceToHost));
            double delta = 0, norm = 0;
            for (int d = 0; d < dim; ++d) {
                const double diff = reference[d] - actual[d];
                delta += diff * diff;
                norm += reference[d] * reference[d];
            }
            error[fp] = std::sqrt(delta / norm);
            if (!std::isfinite(error[fp])) return 4;
        }
        constexpr int repeats = 32;
        for (int pair = 0; pair < 12; ++pair) {
            float us[2];
            for (int order = 0; order < 2; ++order) {
                const int fp = order ^ (pair & 1);
                CUDA(cudaEventRecord(start));
                for (int i = 0; i < repeats; ++i) run(fp);
                CUDA(cudaEventRecord(stop));
                CUDA(cudaEventSynchronize(stop));
                float ms;
                CUDA(cudaEventElapsedTime(&ms, start, stop));
                us[fp] = 1000.f * ms / repeats;
            }
            std::printf("%d,%d,%.5f,%.5f,%.6f,%.8f,%.8f\n", rows, pair, us[0], us[1],
                        us[0] / us[1], error[0], error[1]);
        }
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    CUDA(cudaFree(out));
    CUDA(cudaFree(partial));
    CUDA(cudaFree(weights));
    CUDA(cudaFree(scales));
    CUDA(cudaFree(codes));
    CUDA(cudaFree(q8));
}
