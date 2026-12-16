#pragma once

// Each virtual dot product retains the original 256 accumulators and the
// exact XOR tree. Exchange only the operands needed for the final lane:
// at distance 16 each half-warp keeps two tokens, at 8 it keeps one.
// This uses six shuffles per warp rather than twenty.
template <int rows> static __global__ void swift_grid9(const float * r, const float * x, float * yr) {
    constexpr int threads      = 256;
    const int     row0         = rows * blockIdx.x;
    const int     tid          = threadIdx.x;
    const int     lane         = tid % 32;
    const int     warp         = tid / 32;
    float         acc[rows][4] = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int col = k * threads + tid;
        float2    b[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            b[t] = ((const float2 *) x)[t * 1024 + col];
        }
#pragma unroll
        for (int j = 0; j < rows; ++j) {
            const float2 a = ((const float2 *) r)[(row0 + j) * 1024 + col];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                ggml_cuda_mad(acc[j][t], a.x, b[t].x);
                ggml_cuda_mad(acc[j][t], a.y, b[t].y);
            }
        }
    }

    __shared__ float partial[rows][4][8];
#pragma unroll
    for (int j = 0; j < rows; ++j) {
        const bool hi  = (lane & 16) != 0;
        const bool odd = (lane & 8) != 0;
        float      a[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            float lo_val = acc[j][p], hi_val = acc[j][p + 2];
            float other = ggml_cuda_shfl_xor(hi ? lo_val : hi_val, 16, 32);
            a[p]        = hi ? other + hi_val : lo_val + other;
        }
        float other = ggml_cuda_shfl_xor(odd ? a[0] : a[1], 8, 32);
        float val   = odd ? other + a[1] : a[0] + other;
        val         = warp_reduce_sum<8>(val);
        if ((lane & 7) == 0) {
            partial[j][lane / 8][warp] = val;
        }
    }
    __syncthreads();
    if (warp < rows) {
        const int t   = lane / 8;
        const int pos = lane & 7;
        // The original final reduction extends eight lanes by 24 zeros.
        float     v   = partial[warp][t][pos];
        v             = __fadd_rn(v, 0.f);
        v             = __fadd_rn(v, 0.f);
        v             = warp_reduce_sum<8>(v);
        if (pos == t) {
            yr[t * 256 + row0 + warp] = v;
        }
    }
}

template <int mode> static __global__ void swift_prefetch10(const float * r, const float * x, float * yr) {
    constexpr int rows         = 1;
    const int     row0         = blockIdx.x;
    const int     tid          = threadIdx.x;
    const int     lane         = tid % 32;
    const int     warp         = tid / 32;
    float         acc[rows][4] = {};
    float2        w[4];
    // The entire CTA reads the same four input rows as every other
    // CTA, whereas each matrix value is consumed by just one thread.
    // Stage the four matrix loads before fetching the common input.
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 * p = (const float2 *) r + row0 * 1024 + k * 256 + tid;
        if constexpr (mode == 1) {
            w[k] = __ldg(p);
        } else if constexpr (mode == 2) {
            asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(w[k].x), "=f"(w[k].y) : "l"(p));
        } else {
            asm volatile("ld.global.ca.v2.f32 {%0,%1}, [%2];" : "=f"(w[k].x), "=f"(w[k].y) : "l"(p));
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 b = __ldg((const float2 *) x + t * 1024 + k * 256 + tid);
            ggml_cuda_mad(acc[0][t], w[k].x, b.x);
            ggml_cuda_mad(acc[0][t], w[k].y, b.y);
        }
    }

    __shared__ float partial[rows][4][8];
#pragma unroll
    for (int j = 0; j < rows; ++j) {
        const bool hi  = (lane & 16) != 0;
        const bool odd = (lane & 8) != 0;
        float      a[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            float lo_val = acc[j][p], hi_val = acc[j][p + 2];
            float other = ggml_cuda_shfl_xor(hi ? lo_val : hi_val, 16, 32);
            a[p]        = hi ? other + hi_val : lo_val + other;
        }
        float other = ggml_cuda_shfl_xor(odd ? a[0] : a[1], 8, 32);
        float val   = odd ? other + a[1] : a[0] + other;
        val         = warp_reduce_sum<8>(val);
        if ((lane & 7) == 0) {
            partial[j][lane / 8][warp] = val;
        }
    }
    __syncthreads();
    if (warp < rows) {
        const int t   = lane / 8;
        const int pos = lane & 7;
        // The original final reduction extends eight lanes by 24 zeros.
        float     v   = partial[warp][t][pos];
        v             = __fadd_rn(v, 0.f);
        v             = __fadd_rn(v, 0.f);
        v             = warp_reduce_sum<8>(v);
        if (pos == t) {
            yr[t * 256 + row0 + warp] = v;
        }
    }
}

template <int mode> static __global__ void swift_pack11(const float * r, const float * x, float * yr, float * work) {
    if (blockIdx.x >= 256) {
        const int i = (blockIdx.x - 256) * 256 + threadIdx.x;
        if (i < 17) {
            ((unsigned *) (work + 70656))[i] = 0;
        }
        if constexpr (mode == 3) {
            ((half2 *) (work + 65536))[i] = __float22half2_rn(((const float2 *) x)[i]);
        } else {
            const float xi               = x[i];
            ((half *) (work + 65536))[i] = __float2half(xi);
            auto *       q               = (block_q8_1 *) (work + 71040);
            const float  amax            = warp_reduce_max<32>(fabsf(xi));
            const float  d               = amax / 127.f;
            const int8_t a               = amax == 0.f ? 0 : roundf(xi / d);
            const int    sum             = warp_reduce_sum<32>((int) a);
            q[i / 32].qs[i % 32]         = a;
            if (i % 32 == 0) {
                q[i / 32].ds = make_half2(d, d * sum);
            }
        }
        return;
    }
    constexpr int rows         = 1;
    const int     row0         = blockIdx.x;
    const int     tid          = threadIdx.x;
    const int     lane         = tid % 32;
    const int     warp         = tid / 32;
    float         acc[rows][4] = {};
    float2        w[4];
    // The entire CTA reads the same four input rows as every other
    // CTA, whereas each matrix value is consumed by just one thread.
    // Stage the four matrix loads before fetching the common input.
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 * p = (const float2 *) r + row0 * 1024 + k * 256 + tid;
        if constexpr (mode == 1) {
            w[k] = __ldg(p);
        } else if constexpr (mode >= 2) {
            asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(w[k].x), "=f"(w[k].y) : "l"(p));
        } else {
            asm volatile("ld.global.ca.v2.f32 {%0,%1}, [%2];" : "=f"(w[k].x), "=f"(w[k].y) : "l"(p));
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 b = __ldg((const float2 *) x + t * 1024 + k * 256 + tid);
            ggml_cuda_mad(acc[0][t], w[k].x, b.x);
            ggml_cuda_mad(acc[0][t], w[k].y, b.y);
        }
    }

    __shared__ float partial[rows][4][8];
#pragma unroll
    for (int j = 0; j < rows; ++j) {
        const bool hi  = (lane & 16) != 0;
        const bool odd = (lane & 8) != 0;
        float      a[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            float lo_val = acc[j][p], hi_val = acc[j][p + 2];
            float other = ggml_cuda_shfl_xor(hi ? lo_val : hi_val, 16, 32);
            a[p]        = hi ? other + hi_val : lo_val + other;
        }
        float other = ggml_cuda_shfl_xor(odd ? a[0] : a[1], 8, 32);
        float val   = odd ? other + a[1] : a[0] + other;
        val         = warp_reduce_sum<8>(val);
        if ((lane & 7) == 0) {
            partial[j][lane / 8][warp] = val;
        }
    }
    __syncthreads();
    if (warp < rows) {
        const int t   = lane / 8;
        const int pos = lane & 7;
        // The original final reduction extends eight lanes by 24 zeros.
        float     v   = partial[warp][t][pos];
        v             = __fadd_rn(v, 0.f);
        v             = __fadd_rn(v, 0.f);
        v             = warp_reduce_sum<8>(v);
        if (pos == t) {
            yr[t * 256 + row0 + warp] = v;
        }
    }
}
