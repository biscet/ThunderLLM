#pragma once

struct swift_mm6_part {
    const half2 * w;
    float *       dst;
    int           rows;
};

#if defined(VOLTA_MMA_AVAILABLE)
struct swift_mm6_batch {
    int4   w[8];
    float2 y[4];
};

// Each group of eight lanes reads one complete 128-byte row fragment.
// Every lane fetches the same four input pairs it would in stock MMF.
template <int P>
static __device__ __forceinline__ void swift_mm6_fetch(swift_mm6_batch & batch,
                                                       const half2 *     w,
                                                       const float2 *    y,
                                                       int               base) {
    const int lane = threadIdx.x;
#    pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = 4 * i + lane / 8;
        ggml_cuda_memcpy_1<16>(&batch.w[i], w + row * P + base + (lane % 8) * 4);
    }
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
        batch.y[j] = y[j * P + base + lane];
    }
}
#endif

// P is the number of half2 pairs per row. W=8 sums in the CTA, otherwise
// each warp stores its own FP32 results for an ordered second kernel.
template <int P, int W>
static __global__ void __launch_bounds__(32 * W, 1) swift_mm6_main(swift_mm6_part a,
                                                                   swift_mm6_part b,
                                                                   swift_mm6_part c,
                                                                   const float2 * __restrict__ y,
                                                                   float * __restrict__ scratch) {
#if defined(VOLTA_MMA_AVAILABLE)
    using namespace ggml_cuda_mma;
    using A = tile<32, 4, half2, DATA_LAYOUT_I_MAJOR>;
    using B = tile<8, 4, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using C = tile<32, 8, float, DATA_LAYOUT_I_MAJOR>;
    static_assert((P == 1024 && W == 8) || (P == 2048 && (W == 1 || W == 2 || W == 8)), "unexpected Swift MM6 shape");
    constexpr int pitch = 36;
    const int     lane = threadIdx.x, warp = threadIdx.y;
    const int     part = blockIdx.y * W + warp;
    int           row  = blockIdx.x * 32;
    if constexpr (P == 1024) {
        if (row >= a.rows) {
            row -= a.rows;
            a = b;
            if (row >= b.rows) {
                row -= b.rows;
                a = c;
            }
        }
    }
    const half2 * __restrict__ x = a.w + row * P;
    extern __shared__ __align__(16) unsigned char swift_mm6_storage[];
    half2 *                                       tile_buf = (half2 *) swift_mm6_storage + warp * 40 * pitch;
    half2 *                                       tile_rhs = tile_buf + 32 * pitch;
    C                                             acc;
    swift_mm6_batch                               batch;
    swift_mm6_fetch<P>(batch, x, y, part * 32);

    // Keep the original eight independent K chains and the same Volta
    // MMA pairs. Issue the next global loads before using this tile.
#    pragma unroll 1
    for (int step = 0; step < P / 256; ++step) {
        ggml_cuda_syncwarp();
#    pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 4 * i + lane / 8;
            ggml_cuda_memcpy_1<16>(tile_buf + r * pitch + (lane % 8) * 4, &batch.w[i]);
        }
#    pragma unroll
        for (int j = 0; j < 4; ++j) {
            tile_rhs[j * pitch + lane]       = ggml_cuda_cast<half2>(batch.y[j]);
            tile_rhs[(j + 4) * pitch + lane] = ggml_cuda_cast<half2>(make_float2(0.f, 0.f));
        }
        if (step + 1 < P / 256) {
            swift_mm6_fetch<P>(batch, x, y, part * 32 + (step + 1) * 256);
        }
        ggml_cuda_syncwarp();
#    pragma unroll
        for (int k = 0; k < 32; k += 4) {
            A lhs;
            B rhs;
            load_ldmatrix(lhs, tile_buf + k, pitch);
            load_ldmatrix(rhs, tile_rhs + k, pitch);
            mma(acc, lhs, rhs);
        }
    }
    if constexpr (W == 8) {
        // Each warp reuses only its own tile until the block barrier.
        ggml_cuda_syncwarp();
        float * partial = (float *) tile_buf;
#    pragma unroll
        for (int l = 0; l < C::ne; ++l) {
            const int j = C::get_j(l);
            if (j < 4) {
                partial[j * 33 + C::get_i(l)] = acc.x[l];
            }
        }
        __syncthreads();
        if (warp < 4) {
            float sum = 0.f;
#    pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float * values = (const float *) swift_mm6_storage + p * 40 * pitch;
                sum += values[warp * 33 + lane];
            }
            a.dst[warp * a.rows + row + lane] = sum;
        }
    } else {
#    pragma unroll
        for (int l = 0; l < C::ne; ++l) {
            const int j = C::get_j(l);
            if (j < 4) {
                scratch[(part * 4 + j) * 2048 + row + C::get_i(l)] = acc.x[l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(a, b, c, y, scratch);
    NO_DEVICE_CODE;
#endif
}

static __global__ void swift_mm6_finish(const float * __restrict__ tmp, float * __restrict__ dst) {
    const int i   = blockIdx.x * 128 + threadIdx.x;
    float     sum = 0.f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        sum += tmp[p * (4 * 2048) + i];
    }
    dst[i] = sum;
}

static int swift_mm6_mode() {
    static const int mode = [] {
        const char * s = swift_cuda_setting("THUNDER_SWIFT_MM6", "5");
        return s && s[0] >= '1' && s[0] <= '7' && s[1] == 0 ? int(s[0] - '0') : 0;
    }();
    return mode;
}

// Each warp handles W*4 rows and 8/W of the original dot-product chains.
// All reads are 16-byte segments. Reuse shared storage for ordered reduction.
template <int P, int W, int Shift, int Steps>
static __global__ void __launch_bounds__(32 * W, 1) swift_mm12(swift_mm6_part a,
                                                               swift_mm6_part b,
                                                               swift_mm6_part c,
                                                               const float2 * __restrict__ y) {
#if defined(VOLTA_MMA_AVAILABLE)
    using namespace ggml_cuda_mma;
    using A            = tile<32, 4, half2, DATA_LAYOUT_I_MAJOR>;
    using B            = tile<8, 4, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using C            = tile<32, 8, float, DATA_LAYOUT_I_MAJOR>;
    constexpr int rows = 4 * W, groups = 8 / W, pitch = 32, span = (rows + 4) * pitch, slab = groups * span;
    int           row = blockIdx.x * rows;
    if constexpr (P == 1024) {
        if (row >= a.rows) {
            row -= a.rows;
            a = b;
            if (row >= b.rows) {
                row -= b.rows;
                a = c;
            }
        }
    }
    const auto * w    = a.w + row * P;
    const int    warp = threadIdx.y, lane = threadIdx.x;
    const int    sub = (lane / 4) % 4, g = sub % groups;
    const int    r = B::get_i(0), idx = (sub / groups) * 8 + r;
    const int    wrgroup = lane / (32 / groups), col = lane % (32 / groups);
    const int    kr = warp * groups * 32 + lane * groups;
    const int    kw = (warp * groups + lane / 8 % groups) * 32 + lane % 8 * 4;
    __shared__ __align__(16) unsigned char storage[W * slab * sizeof(half2)];
    half2 *                                buf = (half2 *) storage + warp * slab;
    int4                                   wt[8];
    float2                                 act[4 * groups];
    auto                                   fetch = [&](int base) {
#    pragma unroll
        for (int i = 0; i < 8; i++) {
            const int4 * p = (const int4 *) (w + (i * (4 / groups) + lane / (8 * groups)) * P + kw + base);
            wt[i]          = __ldcs(p);
        }
#    pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 * p = y + j * P + kr + base;
            if constexpr (groups == 1)
                act[j] = *p;
            else {
#    pragma unroll
                for (int h = 0; h < groups / 2; h++)
                    ggml_cuda_memcpy_1<16>(act + j * groups + 2 * h, p + 2 * h);
            }
        }
    };
    auto off = [](int row, int column) {
        return row * pitch + (column ^ ((row << Shift) & 28));
    };
    C acc;
    fetch(0);
#    pragma unroll Steps
    for (int q = 0; q < P / 256; q++) {
        ggml_cuda_syncwarp();
#    pragma unroll
        for (int i = 0; i < 8; i++) {
            ggml_cuda_memcpy_1<16>(
                buf + (lane / 8 % groups) * span + off(i * (4 / groups) + lane / (8 * groups), lane % 8 * 4), wt + i);
        }
#    pragma unroll
        for (int j = 0; j < 4; j++) {
            alignas(16) half2 val[groups];
#    pragma unroll
            for (int h = 0; h < groups; h++) {
                val[h] = ggml_cuda_cast<half2>(act[j * groups + h]);
            }
            ggml_cuda_memcpy_1<4 * groups>(buf + wrgroup * span + off(rows + j, col * groups), val);
        }
        if (q + 1 < P / 256) {
            fetch((q + 1) * 256);
        }
        ggml_cuda_syncwarp();
#    pragma unroll
        for (int k = 0; k < 32; k += 4) {
            alignas(16) A lhs;
            alignas(16) B rhs;
            ggml_cuda_memcpy_1<16>(lhs.x, buf + g * span + off(idx, k));
            if (r < 4) {
                ggml_cuda_memcpy_1<16>(rhs.x, buf + g * span + off(rows + r, k));
            }
            mma(acc, lhs, rhs);
        }
    }
    ggml_cuda_syncwarp();
    float * partial = (float *) buf;
#    pragma unroll
    for (int l = 0; l < 4; l++) {
        const int j = C::get_j(l), i = (idx & ~2) + (l & 2);
        partial[g * 4 * rows + j * rows + i] = acc.x[l];
    }
    __syncthreads();
    if (warp < W / 2) {
        const int t   = warp * 32 + lane;
        float     sum = 0.f;
#    pragma unroll
        for (int p = 0; p < 8; p++) {
            sum += ((const float *) storage)[(p / groups) * slab + (p % groups) * 4 * rows + t];
        }
        a.dst[(t / rows) * a.rows + row + t % rows] = sum;
    }
#else
    GGML_UNUSED_VARS(a, b, c, y);
    NO_DEVICE_CODE;
#endif
}

static bool swift_mm6_launch(ggml_backend_cuda_context & ctx,
                             const float2 *              x,
                             int                         k,
                             swift_mm6_part              a,
                             swift_mm6_part              b,
                             swift_mm6_part              c) {
    const int mode = swift_mm6_mode();
    if (k == 2048 ? !(mode & 4) : !(mode & 3)) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (dev.cc != GGML_CUDA_CC_VOLTA || dev.warp_size != 32 || (uintptr_t) x % alignof(float2) ||
        (uintptr_t) a.w % 16 || (uintptr_t) b.w % 16 || (uintptr_t) c.w % 16) {
        return false;
    }
    const int         blocks = (a.rows + b.rows + c.rows) / 32;
    constexpr size_t  smem   = 40 * 36 * sizeof(half2);  // 5760 bytes per warp
    auto              stream = ctx.stream();
    static const bool mm12   = []() {
        const char * f = swift_cuda_v21_setting("THUNDER_SWIFT_MM12", "1");
        return f && !strcmp(f, "1");
    }();
    if (mm12 && ((k == 2048 && (a.rows == 12288 || a.rows == 8192)) ||
                 (k == 4096 && (mode & 3) == 1 && a.rows == 2048 && !b.rows && !c.rows))) {
        if (k == 2048) {
            swift_mm12<1024, 8, 2, 2><<<blocks, dim3(32, 8), 0, stream>>>(a, b, c, x);
        } else {
            swift_mm12<2048, 8, 2, 1><<<64, dim3(32, 8), 0, stream>>>(a, b, c, x);
        }
        CUDA_CHECK(cudaGetLastError());
        static const bool notice = []() {
            GGML_LOG_WARN("Swift mm12: SM70 F16 staged projections active\n");
            return true;
        }();
        GGML_UNUSED(notice);
        return true;
    }
    if (k == 2048) {
        if (a.rows != 12288 && a.rows != 8192) {
            return false;
        }
        swift_mm6_main<1024, 8><<<blocks, dim3(32, 8), 8 * smem, stream>>>(a, b, c, x, nullptr);
    } else if (k == 4096 && a.rows == 2048 && !b.rows && !c.rows) {
        if ((mode & 3) == 1) {
            swift_mm6_main<2048, 8><<<64, dim3(32, 8), 8 * smem, stream>>>(a, b, c, x, nullptr);
        } else {
            ggml_cuda_pool_alloc<float> tmp(ctx.pool(), 8 * 4 * 2048);
            if ((mode & 3) == 2) {
                swift_mm6_main<2048, 1><<<dim3(64, 8), dim3(32, 1), smem, stream>>>(a, b, c, x, tmp.get());
            } else {
                swift_mm6_main<2048, 2><<<dim3(64, 4), dim3(32, 2), 2 * smem, stream>>>(a, b, c, x, tmp.get());
            }
            CUDA_CHECK(cudaGetLastError());
            swift_mm6_finish<<<64, 128, 0, stream>>>(tmp.get(), a.dst);
        }
    } else {
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    static thread_local unsigned reported = 0;
    const unsigned               bit      = k == 4096 ? 1u : (a.rows == 12288 ? 2u : 4u) << (b.rows ? 2 : 0);
    if (!(reported & bit)) {
        reported |= bit;
        GGML_LOG_WARN("THUNDER_SWIFT_MM6=%d SM70 F16 K=%d N=%d+%d+%d M4 active\n", mode, k, a.rows, b.rows, c.rows);
    }
    return true;
}

static bool swift_mm6_single(ggml_backend_cuda_context & ctx,
                             const ggml_tensor *         w,
                             const ggml_tensor *         x,
                             ggml_tensor *               d) {
    const int64_t k = w->ne[0], n = w->ne[1];
    if (w->type != GGML_TYPE_F16 || x->ne[1] != 4 ||
        !((k == 4096 && n == 2048) || (k == 2048 && (n == 12288 || n == 8192))) || x->type != GGML_TYPE_F32 ||
        d->type != GGML_TYPE_F32 || x->ne[0] != k || d->ne[0] != n || d->ne[1] != 4 || d->op != GGML_OP_MUL_MAT ||
        d->src[0] != w || d->src[1] != x || !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(d) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(d) || w->nb[0] != 2 ||
        w->nb[1] != size_t(2 * k) || x->nb[0] != 4 || x->nb[1] != size_t(4 * k) || d->nb[0] != 4 ||
        d->nb[1] != size_t(4 * n) || w->view_src || w->op != GGML_OP_NONE || !w->data || !x->data || !d->data ||
        (uintptr_t) d->data % sizeof(float) || !w->buffer ||
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
        ggml_cuda_op_mul_mat_use_fwht(d)) {
        return false;
    }
    auto apart = [d](const ggml_tensor * t) {
        const uintptr_t a = (uintptr_t) d->data, b = (uintptr_t) t->data;
        return a < b ? b - a >= ggml_nbytes(d) : a - b >= ggml_nbytes(t);
    };
    if (!apart(w) || !apart(x)) {
        return false;
    }
    return swift_mm6_launch(ctx, (const float2 *) x->data, int(k),
                            { (const half2 *) w->data, (float *) d->data, int(n) }, {}, {});
}

#if defined(VOLTA_MMA_AVAILABLE)
struct swift_small7_batch {
    int4   w[8];
    float4 y[8];
};

static __device__ __forceinline__ void swift_small7_prefetch(swift_small7_batch & batch,
                                                             const half2 *        w,
                                                             const float4 *       x,
                                                             const int            base) {
    // All lanes load consecutive 16-byte segments of the same matrix row.
    const int k = base + 4 * threadIdx.x;
#    pragma unroll
    for (int i = 0; i < 8; ++i) {
        ggml_cuda_memcpy_1<16>(&batch.w[i], w + i * 1024 + k);
    }
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
        batch.y[2 * j]     = x[j * 512 + k / 2];
        batch.y[2 * j + 1] = x[j * 512 + k / 2 + 1];
    }
}
#endif

// One block processes 8 rows. Each of the warp's four independent SM70
// m8n8k4 groups computes one of the stock kernel's eight K partitions.
template <bool pipeline>
static __global__ void __launch_bounds__(64, 1) swift_small7_mmf(const half2 * __restrict__ w,
                                                                 const float4 * __restrict__ x,
                                                                 float * __restrict__ d,
                                                                 int rows) {
#if defined(VOLTA_MMA_AVAILABLE)
    using namespace ggml_cuda_mma;
    using A                    = tile<32, 4, half2, DATA_LAYOUT_I_MAJOR>;
    using B                    = tile<8, 4, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using C                    = tile<32, 8, float, DATA_LAYOUT_I_MAJOR>;
    constexpr int pitch        = 36;
    constexpr int group_stride = 12 * pitch;  // 8 W rows, 4 RHS rows
    constexpr int warp_stride  = 4 * group_stride;
    __shared__ __align__(16) unsigned char storage[2 * warp_stride * sizeof(half2)];
    const int                              warp    = threadIdx.y;
    const int                              lane    = threadIdx.x;
    const int                              group   = (lane >> 2) & 3;
    const int                              part    = warp * 4 + group;
    const int                              r       = B::get_i(0);
    const int                              row0    = blockIdx.x * 8;
    const half2 *                          weights = w + row0 * 1024;
    half2 *                                stage   = (half2 *) storage + warp * warp_stride;
    half2 *                                write   = stage + (lane >> 3) * group_stride + (lane & 7) * 4;
    const half2 *                          read    = stage + group * group_stride + r * pitch;
    swift_small7_batch                     batch;
    C                                      acc;
    if constexpr (pipeline) {
        swift_small7_prefetch(batch, weights, x, warp * 128);
    }
#    pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int base = warp * 128 + step * 256;
        if constexpr (!pipeline) {
            swift_small7_prefetch(batch, weights, x, base);
        }
        ggml_cuda_syncwarp();
#    pragma unroll
        for (int i = 0; i < 8; ++i) {
            ggml_cuda_memcpy_1<16>(write + i * pitch, &batch.w[i]);
        }
#    pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4      a = batch.y[2 * j], b = batch.y[2 * j + 1];
            alignas(16) half2 rhs[4] = { ggml_cuda_cast<half2>(make_float2(a.x, a.y)),
                                         ggml_cuda_cast<half2>(make_float2(a.z, a.w)),
                                         ggml_cuda_cast<half2>(make_float2(b.x, b.y)),
                                         ggml_cuda_cast<half2>(make_float2(b.z, b.w)) };
            ggml_cuda_memcpy_1<16>(write + (8 + j) * pitch, rhs);
        }
        if constexpr (pipeline) {
            if (step < 3) {
                swift_small7_prefetch(batch, weights, x, base + 256);
            }
        }
        ggml_cuda_syncwarp();
#    pragma unroll
        for (int k = 0; k < 32; k += 4) {
            alignas(16) A lhs;
            alignas(16) B rhs;  // zero-padded columns 4..7, as in stock MMF
            ggml_cuda_memcpy_1<16>(lhs.x, read + k);
            if (r < 4) {
                ggml_cuda_memcpy_1<16>(rhs.x, read + 8 * pitch + k);
            }
            mma(acc, lhs, rhs);
        }
    }

    // Only overwrite the current warp's storage until the CTA barrier.
    ggml_cuda_syncwarp();
    float *   partial = (float *) stage;
    const int mask    = ((group & 1) << 1) | ((group & 2) << 2);
#    pragma unroll
    for (int i = 0; i < C::ne; ++i) {
        const int col = C::get_j(i);
        const int row = (r & ~2) | (i & 2);
        if (col < 4) {
            partial[(part & 3) * 32 + ((col * 8 + row) ^ mask)] = acc.x[i];
        }
    }
    __syncthreads();
    if (warp == 0) {
        float sum = 0.f;
#    pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int     swizzle = ((p & 1) << 1) | ((p & 2) << 2);
            const float * values  = (const float *) storage + (p >> 2) * warp_stride + (p & 3) * 32;
            sum += values[lane ^ swizzle];
        }
        d[(lane >> 3) * rows + row0 + (lane & 7)] = sum;
    }
#else
    GGML_UNUSED_VARS(w, x, d, rows);
    NO_DEVICE_CODE;
#endif
}

static bool swift_small7_try(ggml_backend_cuda_context & ctx,
                             const ggml_tensor *         w,
                             const ggml_tensor *         x,
                             ggml_tensor *               d) {
    if (w->type != GGML_TYPE_F16 || x->ne[1] != 4 || w->ne[0] != 2048) {
        return false;
    }
    const int64_t n = w->ne[1];
    if (n != 128 && n != 512 && n != 64) {
        return false;
    }
    static const int mode = [] {
        const char * s = swift_cuda_setting("THUNDER_SWIFT_SMALL7", "1");
        return s && s[0] >= '1' && s[0] <= '3' && !s[1] ? int(s[0] - '0') : 0;
    }();
    if (!mode) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (dev.cc != GGML_CUDA_CC_VOLTA || dev.warp_size != 32 || x->type != GGML_TYPE_F32 || d->type != GGML_TYPE_F32 ||
        x->ne[0] != 2048 || d->ne[0] != n || d->ne[1] != 4 || d->op != GGML_OP_MUL_MAT || d->src[0] != w ||
        d->src[1] != x || !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(d) || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(d) || w->nb[0] != 2 || w->nb[1] != 4096 || x->nb[0] != 4 ||
        x->nb[1] != 8192 || d->nb[0] != 4 || d->nb[1] != size_t(4 * n) || w->view_src || w->op != GGML_OP_NONE ||
        !w->data || !x->data || !d->data || (uintptr_t) d->data % sizeof(float) || (uintptr_t) x->data % 16 ||
        (uintptr_t) w->data % 16 || !w->buffer ||
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
        ggml_cuda_op_mul_mat_use_fwht(d)) {
        return false;
    }
    auto apart = [d](const ggml_tensor * t) {
        const uintptr_t a = (uintptr_t) d->data, b = (uintptr_t) t->data;
        return a < b ? b - a >= ggml_nbytes(d) : a - b >= ggml_nbytes(t);
    };
    if (!apart(w) || !apart(x)) {
        return false;
    }
    const auto * a   = (const half2 *) w->data;
    const auto * b   = (const float4 *) x->data;
    auto *       dst = (float *) d->data;
    if (mode == 3) {
        const swift_mm6_part p = { a, dst, int(n) }, empty = {};
        swift_mm6_main<1024, 8><<<n / 32, dim3(32, 8), 8 * 40 * 36 * sizeof(half2), ctx.stream()>>>(
            p, empty, empty, (const float2 *) x->data, nullptr);
    } else if (mode == 2) {
        swift_small7_mmf<false><<<n / 8, dim3(32, 2), 0, ctx.stream()>>>(a, b, dst, int(n));
    } else {
        swift_small7_mmf<true><<<n / 8, dim3(32, 2), 0, ctx.stream()>>>(a, b, dst, int(n));
    }
    CUDA_CHECK(cudaGetLastError());
    static thread_local unsigned reported = 0;
    const unsigned               bit      = n == 128 ? 1u : n == 512 ? 2u : 4u;
    if (!(reported & bit)) {
        reported |= bit;
        GGML_LOG_WARN("THUNDER_SWIFT_SMALL7=%d active SM70 F16 K2048 N%d M4\n", mode, int(n));
    }
    return true;
}
