#include "swift-config.cuh"
#include <cstdlib>
#include "moe-grouped.cuh"

#include "mmid.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"
#include "ggml-cuda-expert.cuh"

#include <cstdint>

// Grouped-expert MUL_MAT_ID kernel for Volta (sm_70).
//
// The kernel structure follows Strata's src/kernels/cuda/s2_expert_grouped.cu (MIT license):
// the activation rows of the (token, expert) entries routed to one expert are staged into
// shared memory, then a warp computes one output row against all staged entries. No column
// is padded to a fixed tile, unlike the MMQ MUL_MAT_ID path which pads every expert to a J
// wide tile. The weight row is read once per staged group and reused across the group.
//
// Both decode (T <= 8) and prefill use this kernel. The staged group width is picked at
// launch time (MOE_GROUPED_CT_DECODE / MOE_GROUPED_CT_PREFILL); the column loop keeps a hot
// expert correct when it receives more columns than the group width.

template <ggml_type type>
struct moe_grouped_traits;

#define MOE_GROUPED_TRAITS(type_, qk_, qi_, vdr_, block_, dot_)                                               \
    template <> struct moe_grouped_traits<type_> {                                                            \
        static constexpr int qk  = qk_;                                                                       \
        static constexpr int qi  = qi_;                                                                       \
        static constexpr int vdr = vdr_;                                                                      \
        static constexpr int bs  = sizeof(block_);                                                            \
        static __device__ __forceinline__ float dot(const void * vbq, const block_q8_1 * bq8_1,               \
                                                    const int & kbx, const int & iqs) {                       \
            return dot_(vbq, bq8_1, kbx, iqs);                                                                \
        }                                                                                                     \
    };

MOE_GROUPED_TRAITS(GGML_TYPE_Q4_K, QK_K,  QI4_K, VDR_Q4_K_Q8_1_MMVQ, block_q4_K, vec_dot_q4_K_q8_1)
MOE_GROUPED_TRAITS(GGML_TYPE_Q5_K, QK_K,  QI5_K, VDR_Q5_K_Q8_1_MMVQ, block_q5_K, vec_dot_q5_K_q8_1)
MOE_GROUPED_TRAITS(GGML_TYPE_Q6_K, QK_K,  QI6_K, VDR_Q6_K_Q8_1_MMVQ, block_q6_K, vec_dot_q6_K_q8_1)
MOE_GROUPED_TRAITS(GGML_TYPE_Q5_1, QK5_1, QI5_1, VDR_Q5_1_Q8_1_MMVQ, block_q5_1, vec_dot_q5_1_q8_1)
MOE_GROUPED_TRAITS(GGML_TYPE_Q8_0, QK8_0, QI8_0, VDR_Q8_0_Q8_1_MMVQ, block_q8_0, vec_dot_q8_0_q8_1)





template <ggml_type type, int ROWS, int CT, bool expert_store>
__launch_bounds__(256, 1)
static __global__ void moe_grouped_kernel(
        const char * __restrict__ vx, const int32_t * __restrict__ expert_bounds,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ ids_src1,
        const block_q8_1 * __restrict__ xq, float * __restrict__ dst,
        const int nrows_x, const int nblocks_weight, const int nblocks_row_q8,
        const int64_t nb01, const int64_t nb02, const int64_t dst_stride_col,
        const char * const * __restrict__ expert_ptrs) {
    constexpr int qk  = moe_grouped_traits<type>::qk;
    constexpr int qi  = moe_grouped_traits<type>::qi;
    constexpr int vdr = moe_grouped_traits<type>::vdr;
    constexpr int bs  = moe_grouped_traits<type>::bs;

    extern __shared__ block_q8_1 sh_q[];

    const int expert = blockIdx.y;
    const int col_start = expert_bounds[expert];
    const int col_diff  = expert_bounds[expert + 1] - col_start;
    if (col_diff <= 0) {
        return;
    }



    const char * expert_base;
    if constexpr (expert_store) {
        expert_base = expert_ptrs[expert];
    } else {
        expert_base = vx + (size_t) expert * nb02;
    }

    const int lane   = threadIdx.x % 32;
    const int warp   = threadIdx.x / 32;
    const int nwarps = blockDim.x / 32;
    const int row0   = blockIdx.x * ROWS;


    constexpr int blocks_per_iter = vdr * 32 / qi;
    const int     kbx0            = lane / (qi / vdr);
    const int     kqs0            = vdr * (lane % (qi / vdr));

    for (int cg = 0; cg < col_diff; cg += CT) {
        const int cg_n = min(CT, col_diff - cg);

        __syncthreads();
        for (int i = threadIdx.x; i < cg_n * nblocks_row_q8; i += blockDim.x) {
            const int e = i / nblocks_row_q8;
            const int b = i - e * nblocks_row_q8;
            const int row = ids_src1[col_start + cg + e];

            memcpy(sh_q + e * nblocks_row_q8 + b, xq + (size_t) row * nblocks_row_q8 + b, sizeof(block_q8_1));
        }
        __syncthreads();

        for (int rr = warp; rr < ROWS; rr += nwarps) {
            const int r = row0 + rr;
            if (r >= nrows_x) {
                break;
            }
            const char * wrow = expert_base + (size_t) r * nb01;

            float acc[CT] = {0.0f};
            for (int kbx = kbx0; kbx < nblocks_weight; kbx += blocks_per_iter) {


                const char * wb = wrow + (size_t) kbx * bs;
#pragma unroll
                for (int e = 0; e < CT; ++e) {
                    if (e < cg_n) {
                        const block_q8_1 * y = sh_q + e * nblocks_row_q8;
                        acc[e] += moe_grouped_traits<type>::dot(wb, &y[kbx * (qk / QK8_1)], 0, kqs0);
                    }
                }
            }
#pragma unroll
            for (int e = 0; e < CT; ++e) {
                if (e < cg_n) {
                    const float sum = warp_reduce_sum<32>(acc[e]);
                    if (lane == 0) {
                        const int c = col_start + cg + e;
                        dst[(size_t) ids_dst[c] * dst_stride_col + r] = sum;
                    }
                }
            }
        }
    }
}


bool ggml_cuda_moe_grouped_mul_mat_id_supported(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    if (cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    switch (src0->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            break;
        default:
            return false;
    }






    if (dst->ne[2] <= MOE_GROUPED_MAX_TOKENS) {
        return false;
    }
    if (src1->ne[3] != 1 || src0->ne[3] != 1) {
        return false;
    }
    if (src1->nb[2] % src1->nb[1] != 0) {
        return false;
    }

    if (src1->ne[0] % QK8_1 != 0 || src1->ne[0] % ggml_blck_size(src0->type) != 0) {
        return false;
    }
    if (src0->ne[0] % QK8_1 != 0 || src0->ne[0] % ggml_blck_size(src0->type) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || dst->nb[1] % sizeof(float) != 0 || dst->nb[2] % sizeof(float) != 0) {
        return false;
    }

    if (src0->extra != nullptr) {
        return false;
    }
    if (src0->ne[2] <= 0 || src0->ne[2] > 65535) {
        return false;
    }

    const int64_t nblocks_row_q8 = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING) / QK8_1;
    if (MOE_GROUPED_CT_DECODE * nblocks_row_q8 * (int64_t) sizeof(block_q8_1) > (int64_t) ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo) {
        return false;
    }
    return true;
}

template <ggml_type type, int ROWS, int CT, bool expert_store>
static void moe_grouped_launch_ct(
        const char * vx, const int32_t * expert_bounds, const int32_t * ids_dst, const int32_t * ids_src1,
        const block_q8_1 * xq, float * dst, const int64_t nrows_x, const int64_t nblocks_weight, const int64_t nblocks_row_q8,
        const int64_t nb01, const int64_t nb02, const int64_t dst_stride_col, const int n_experts, cudaStream_t stream,
        const char * const * expert_ptrs) {
    const size_t nbytes_shared = (size_t) CT * nblocks_row_q8 * sizeof(block_q8_1);

    const dim3 grid((nrows_x + ROWS - 1) / ROWS, n_experts);
    const dim3 block(256);


#if !defined(GGML_USE_HIP)
    CUDA_CHECK(cudaFuncSetAttribute((moe_grouped_kernel<type, ROWS, CT, expert_store>),
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nbytes_shared));
#endif

    moe_grouped_kernel<type, ROWS, CT, expert_store><<<grid, block, nbytes_shared, stream>>>(
        vx, expert_bounds, ids_dst, ids_src1, xq, dst,
        (int) nrows_x, (int) nblocks_weight, (int) nblocks_row_q8, nb01, nb02, dst_stride_col, expert_ptrs);
}

template <ggml_type type, bool expert_store>
static void moe_grouped_launch(
        const char * vx, const int32_t * expert_bounds, const int32_t * ids_dst, const int32_t * ids_src1,
        const block_q8_1 * xq, float * dst, const int64_t nrows_x, const int64_t nblocks_weight, const int64_t nblocks_row_q8,
        const int64_t nb01, const int64_t nb02, const int64_t dst_stride_col, const int n_experts, cudaStream_t stream,
        const char * const * expert_ptrs, const int64_t ncols_avg) {






    const size_t smpbo = ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo;
    const bool prefill = ncols_avg > MOE_GROUPED_CT_DECODE &&
        (size_t) MOE_GROUPED_CT_PREFILL * nblocks_row_q8 * sizeof(block_q8_1) <= smpbo;

    if (prefill) {
        moe_grouped_launch_ct<type, 64, MOE_GROUPED_CT_PREFILL, expert_store>(vx, expert_bounds, ids_dst, ids_src1, xq, dst,
            nrows_x, nblocks_weight, nblocks_row_q8, nb01, nb02, dst_stride_col, n_experts, stream, expert_ptrs);
    } else {
        moe_grouped_launch_ct<type, 32, MOE_GROUPED_CT_DECODE, expert_store>(vx, expert_bounds, ids_dst, ids_src1, xq, dst,
            nrows_x, nblocks_weight, nblocks_row_q8, nb01, nb02, dst_stride_col, n_experts, stream, expert_ptrs);
    }
}



template <ggml_type type>
static void moe_grouped_launch_dispatch(
        const char * vx, const int32_t * expert_bounds, const int32_t * ids_dst, const int32_t * ids_src1,
        const block_q8_1 * xq, float * dst, const int64_t nrows_x, const int64_t nblocks_weight, const int64_t nblocks_row_q8,
        const int64_t nb01, const int64_t nb02, const int64_t dst_stride_col, const int n_experts, cudaStream_t stream,
        const char * const * expert_ptrs, const int64_t ncols_avg) {
    if (expert_ptrs != nullptr) {
        moe_grouped_launch<type, true>(vx, expert_bounds, ids_dst, ids_src1, xq, dst, nrows_x, nblocks_weight,
            nblocks_row_q8, nb01, nb02, dst_stride_col, n_experts, stream, expert_ptrs, ncols_avg);
    } else {
        moe_grouped_launch<type, false>(vx, expert_bounds, ids_dst, ids_src1, xq, dst, nrows_x, nblocks_weight,
            nblocks_row_q8, nb01, nb02, dst_stride_col, n_experts, stream, expert_ptrs, ncols_avg);
    }
}


#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// The expansion maps every unsigned 6-bit code x to the signed byte x - 32.
// x + 96 fits in one byte (no carry between bytes). This removes the second
// dp4a of the original Q6_K dot product, which subtracts 32 per activation.
static __device__ __forceinline__ int swift_q6_signed14(unsigned lo, unsigned hi, int group) {
    const unsigned x = ((lo >> (4*group)) & 0x0f0f0f0fu) | (((hi >> (4*group)) << 4) & 0x30303030u);
    return (int) ((x + 0x60606060u) ^ 0x80808080u);
}

// XOR reductions of sixteen columns in the original 16,8,4,2,1 order.
// Each step assigns alternate half-warps/subgroups to different columns.
// The two lanes left for column e are 2*e and 2*e + 1.
template<int N>
static __device__ __forceinline__ float swift_q6_reduce14(float (&s)[16], int lane) {
    if constexpr (N == 1) {
        return s[0] + ggml_cuda_shfl_xor(s[0], 1, 32);
    } else {
        const bool hi = (lane & N) != 0;
#pragma unroll
        for (int i=0; i<N/2; ++i) {
            const float a = s[i], b = s[i+N/2];
            s[i] = (hi ? b : a) + ggml_cuda_shfl_xor(hi ? a : b, N, 32);
        }
        return swift_q6_reduce14<N/2>(s, lane);
    }
}

static __global__ void __launch_bounds__(256, 3) swift_preq6_14(
        const block_q6_K * __restrict__ bank, const int32_t * __restrict__ bounds,
        const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ ids_src1,
        const block_q8_1 * __restrict__ xq, float * __restrict__ dst) {
    static_assert(QI6_K == 32 && QR6_K == 2 && VDR_Q6_K_Q8_1_MMVQ == 2 && QK8_1 == 32,
                  "requires the 512-wide single-trip Q6_K MMVQ layout");
    constexpr int CT = 16, ROWS = 32;
    const int expert = blockIdx.x;
    const int start = bounds[expert], end = bounds[expert+1];
    if (start >= end) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.y*ROWS;
    const int iqs = 2*(lane%16);
    const int kb = lane/16;
    const int g0 = kb*8 + (iqs/16)*4 + ((iqs/8)&1);
    const int scale = (iqs/16)*8 + (iqs%16)/4;
    __shared__ int2 u[CT][2][32];
    __shared__ float2 d[CT][8];
    __shared__ float out[CT][ROWS+1];

    // Every column is owned by just one CTA for this row tile.
    for (int cg = start; cg < end; cg += CT) {
        const int n = min(CT, end-cg);
        // Prepack the Q8_1 data in the exact lane order used in vec_dot_q6_K_q8_1.
        // Padded columns repeat the last row, and are not written to the output.
#pragma unroll
        for (int e = warp; e < CT; e += 8) {
            const int src = ids_src1[cg+min(e,n-1)];
            const auto * y = xq + src*16 + g0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                u[e][j][lane] = make_int2(get_int_b4(y[2*j].qs,iqs%8),
                                           get_int_b4(y[2*j].qs,iqs%8+1));
            }
            if (lane%4 == 0) d[e][lane/4] = make_float2(__low2float(y[0].ds),__low2float(y[2].ds));
        }
        __syncthreads();
#pragma unroll 1
        for (int rr = warp; rr < ROWS; rr += 8) {
            const auto * b = bank + ((expert*2048 + row0 + rr)*2 + kb);
            const int shift = 2*((iqs/8)&1);
            const int off = (iqs/16)*8 + iqs%8;
            int w[2][2];
#pragma unroll
            for (int j=0; j<2; ++j) {
                const unsigned vl = (unsigned) get_int_b2(b->ql, iqs+j);
                const unsigned vh = (unsigned) get_int_b2(b->qh, off+j) >> shift;
                w[0][j] = swift_q6_signed14(vl,vh,0);
                w[1][j] = swift_q6_signed14(vl,vh,1);
            }
            const int s0=b->scales[scale], s1=b->scales[scale+4];
            const float gain=b->d;
            float acc[CT];
#pragma unroll
            for (int e=0; e<CT; ++e) {
                const int2 a = u[e][0][lane], z = u[e][1][lane];
                const float2 dy = d[e][lane/4];
                const int m = ggml_cuda_dp4a(w[0][1],a.y,ggml_cuda_dp4a(w[0][0],a.x,0));
                const int n1 = ggml_cuda_dp4a(w[1][1],z.y,ggml_cuda_dp4a(w[1][0],z.x,0));
                float sumf = 0.0f;
                sumf += dy.x * (m * s0);
                sumf += dy.y * (n1 * s1);
                acc[e] = 0.0f + gain*sumf;
            }
            const float value = swift_q6_reduce14<CT>(acc,lane);
            if ((lane&1)==0) out[lane>>1][rr] = value;
        }
        __syncthreads();
        for (int i=tid; i<n*ROWS; i+=256) {
            const int e=i/ROWS;
            dst[ids_dst[cg+e]*2048 + row0 + i%ROWS] = out[e][i%ROWS];
        }
    }
}
#endif

bool ggml_cuda_moe_grouped_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const char * const * expert_ptrs) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (!ggml_cuda_moe_grouped_mul_mat_id_supported(dst, cc)) {
        return false;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    const size_t ts_src1 = ggml_type_size(src1->type);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows   = ne12 * n_expert_used;

    cudaStream_t stream = ctx.stream();



    const int64_t nblocks_row_q8 = GGML_PAD(ne10, MATRIX_ROW_PADDING) / QK8_1;
    const int64_t nbytes_shared  = MOE_GROUPED_CT_DECODE * nblocks_row_q8 * (int64_t) sizeof(block_q8_1);
    if (nbytes_shared > (int64_t) ggml_cuda_info().devices[ggml_cuda_get_device()].smpbo) {
        return false;
    }




    const int64_t n_experts = ggml_cuda_mul_mat_id_n_expert_density(dst);
    const int64_t ncols_avg = (ne12 * n_expert_used + n_experts - 1) / n_experts;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), ne02 + 1);
    ggml_cuda_pool_alloc<int32_t> expert_fill(ctx.pool(), ne02);




    const ggml_cuda_expert_lut lut = ggml_cuda_mul_mat_id_lut(ctx, dst);



    if (ggml_mul_mat_id_is_expert_parallel(dst) && ctx.moe_reduce_local_slots != dst) {

        ggml_cuda_mmid_zero_nonlocal((float *) dst->data, (const int32_t *) ids->data, lut,
            ne12, (int) n_expert_used, dst->ne[0], ids->nb[1] / (int64_t) sizeof(int32_t),
            dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float), stream);
    }

    {
        GGML_ASSERT(ids->nb[0] == ggml_type_size(ids->type));
        const int si1  = ids->nb[1] / ggml_type_size(ids->type);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(),
            expert_bounds.get(), expert_fill.get(), ne02, ne12, n_expert_used, ne11, si1, sis1, /*write_inverse =*/false,
            lut, stream);
        CUDA_CHECK(cudaGetLastError());
    }


    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), ne11*ne12 * ne10_padded * sizeof(block_q8_1) / QK8_1);
    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda((const float *) src1->data, src1_q8_1.get(),
            ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const int64_t nblocks_weight = ne00 / ggml_blck_size(src0->type);
    const int64_t dst_stride_col = dst->nb[1] / sizeof(float);

    const block_q8_1 * xq = (const block_q8_1 *) src1_q8_1.get();

    switch (src0->type) {
        case GGML_TYPE_Q4_K:
            moe_grouped_launch_dispatch<GGML_TYPE_Q4_K>((const char *) src0->data, expert_bounds.get(), ids_dst.get(), ids_src1.get(),
                xq, (float *) dst->data, ne01, nblocks_weight, nblocks_row_q8, nb01, nb02, dst_stride_col, ne02, stream, expert_ptrs, ncols_avg);
            break;
        case GGML_TYPE_Q5_K:
            moe_grouped_launch_dispatch<GGML_TYPE_Q5_K>((const char *) src0->data, expert_bounds.get(), ids_dst.get(), ids_src1.get(),
                xq, (float *) dst->data, ne01, nblocks_weight, nblocks_row_q8, nb01, nb02, dst_stride_col, ne02, stream, expert_ptrs, ncols_avg);
            break;
        case GGML_TYPE_Q6_K:
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (const bool enabled = [] {
                    const char * mode = swift_cuda_v22_setting("THUNDER_SWIFT_PREQ614", "1");
                    return mode && mode[0]=='1' && mode[1]=='\0';
                }(); enabled && !expert_ptrs && ne00==512 && ne01==2048 && ne02==256 &&
                ne10==512 && ne11==8 && n_expert_used==8 && ne12>=128 && ne12<=2048 &&
                nblocks_row_q8==16 && nblocks_weight==2 && dst_stride_col==2048 &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
                cc==GGML_CUDA_CC_VOLTA) {
                static const bool notice = [] {
                    GGML_LOG_WARN("Swift preq614: SM70 packed grouped Q6_K prefill active\n");
                    return true;
                }();
                (void) notice;
                swift_preq6_14<<<dim3(256,64),256,0,stream>>>(
                    (const block_q6_K *) src0->data, expert_bounds.get(), ids_dst.get(),
                    ids_src1.get(), xq, (float *) dst->data);
                break;
            }
#endif
            moe_grouped_launch_dispatch<GGML_TYPE_Q6_K>((const char *) src0->data, expert_bounds.get(), ids_dst.get(), ids_src1.get(),
                xq, (float *) dst->data, ne01, nblocks_weight, nblocks_row_q8, nb01, nb02, dst_stride_col, ne02, stream, expert_ptrs, ncols_avg);
            break;
        case GGML_TYPE_Q5_1:
            moe_grouped_launch_dispatch<GGML_TYPE_Q5_1>((const char *) src0->data, expert_bounds.get(), ids_dst.get(), ids_src1.get(),
                xq, (float *) dst->data, ne01, nblocks_weight, nblocks_row_q8, nb01, nb02, dst_stride_col, ne02, stream, expert_ptrs, ncols_avg);
            break;
        case GGML_TYPE_Q8_0:
            moe_grouped_launch_dispatch<GGML_TYPE_Q8_0>((const char *) src0->data, expert_bounds.get(), ids_dst.get(), ids_src1.get(),
                xq, (float *) dst->data, ne01, nblocks_weight, nblocks_row_q8, nb01, nb02, dst_stride_col, ne02, stream, expert_ptrs, ncols_avg);
            break;
        default:
            GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());

    return true;
}
