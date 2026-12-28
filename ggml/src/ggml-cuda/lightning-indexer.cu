// The Volta (sm_70) scoring path for QSA_SELECT is ported from Strata-AC922, the AC922 fork of Strata
// (https://github.com/eelgaev/Strata-AC922, branch ac922, MIT License, see licenses/LICENSE-strata):
// scores_volta_kernel in src/kernels/cuda/qsa_select.cu.
#include "common.cuh"
#include "lightning-indexer.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"
#include "mma.cuh"

#include <cstdlib>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// TODO add support for AMD cards via rocWMMA
#include <mma.h>
namespace wmma = nvcuda::wmma;

#if defined(TURING_MMA_AVAILABLE)

typedef union {
    int2 i2;
    half2 h2[2];
} half4;

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_wmma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int HEADS_PER_INNER_LOOP = 8;
    constexpr int K_EMBD_PER_INNER_LOOP = 16;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each block processes K_VECS_PER_BLOCK K vectors
    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load weights and first Q tile to shared memory

    __shared__ float w_shared[N_HEAD];
    __shared__ int2  q_shared_h[HEADS_PER_INNER_LOOP][N_EMBD_PADDED / 4];

    if (tid < N_HEAD) {
        w_shared[tid] = w_base[tid];
    }

    // total number of half4 elements in HEADS_PER_INNER_LOOP x N_EMBD Q tile
    constexpr int N_Q_TILE = HEADS_PER_INNER_LOOP * (N_EMBD / 4);
    // number of registers needed in each thread to store Q tile in thread block
    constexpr int N_Q_NEXT = (N_Q_TILE + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

#pragma unroll
    for (int i_q = tid; i_q < N_Q_TILE; i_q += THREADS_PER_BLOCK) {
        const int i_head = i_q / (N_EMBD / 4);
        const int i_embd = i_q % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        half4 q_packed;
        q_packed.h2[0] = __float22half2_rn(make_float2(q.x, q.y));
        q_packed.h2[1] = __float22half2_rn(make_float2(q.z, q.w));
        q_shared_h[i_head][i_embd] = q_packed.i2;
    }

    // phase 2 - load (and dequantize if needed) K to shared mem

    __shared__ half2 k_shared_h[K_VECS_PER_BLOCK][N_EMBD_PADDED / 4][2];

    constexpr int n_k = K_VECS_PER_BLOCK * (N_EMBD / 4);

    if constexpr (TYPE_K == GGML_TYPE_F16) {
#pragma unroll
        for (int i_k = tid; i_k < n_k; i_k += THREADS_PER_BLOCK) {
            const int i_k_vec = i_k / (N_EMBD / 4);
            const int i_embd = i_k % (N_EMBD / 4);
            const int i_kv = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_base = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2*) &k_shared_h[i_k_vec][i_embd] = k_base[i_embd];
            } else {
                *(int2*) &k_shared_h[i_k_vec][i_embd] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
#pragma unroll
        for (int i_k = tid; i_k < n_k; i_k += THREADS_PER_BLOCK) {
            const int i_k_vec = i_k / (N_EMBD / 4);
            const int i_embd = i_k % (N_EMBD / 4);
            const int i_kv = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_shared_h[i_k_vec][i_embd][0], i_embd * 4);
            } else {
                *(int2*) &k_shared_h[i_k_vec][i_embd] = make_int2(0, 0);
            }
        }
    }

    __syncthreads();

    // phase 3 - calculate lightning indexer scores

    __shared__ float qk_shared[WARPS_PER_BLOCK][HEADS_PER_INNER_LOOP][K_VECS_PER_BLOCK];

    // load K fragment
    wmma::fragment<wmma::matrix_b, HEADS_PER_INNER_LOOP, K_VECS_PER_BLOCK, K_EMBD_PER_INNER_LOOP, half, wmma::col_major> frag_k;
    wmma::load_matrix_sync(frag_k, (half*) &k_shared_h[0][i_warp * K_EMBD_PER_INNER_LOOP / 4], N_EMBD_PADDED);

    float score_k = 0.0f;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += HEADS_PER_INNER_LOOP) {
        const int i_head_next = i_head_0 + HEADS_PER_INNER_LOOP;

        // we don't use accumulator for anything, fill it with zeros
        wmma::fragment<wmma::accumulator, HEADS_PER_INNER_LOOP, K_VECS_PER_BLOCK, K_EMBD_PER_INNER_LOOP, float> frag_acc;
        wmma::fill_fragment(frag_acc, 0.0f);

        // load Q fragment
        wmma::fragment<wmma::matrix_a, HEADS_PER_INNER_LOOP, K_VECS_PER_BLOCK, K_EMBD_PER_INNER_LOOP, half, wmma::row_major> frag_q;
        wmma::load_matrix_sync(frag_q, (half*) &q_shared_h[0][i_warp * K_EMBD_PER_INNER_LOOP / 4], N_EMBD_PADDED);

        // preload next Q tile to registers during matrix multiplication
        float4 q_next[N_Q_NEXT];

        if (i_head_next < N_HEAD) {
#pragma unroll
            for (int i_q = tid, i_q_next = 0; i_q < N_Q_TILE; i_q += THREADS_PER_BLOCK) {
                const int i_head = i_head_next + i_q / (N_EMBD / 4);
                const int i_embd =               i_q % (N_EMBD / 4);
                q_next[i_q_next++] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
            }
        }

        // perform matrix multiplication
        wmma::mma_sync(frag_acc, frag_q, frag_k, frag_acc);
        wmma::store_matrix_sync((float*) &qk_shared[i_warp][0][0], frag_acc, K_VECS_PER_BLOCK, wmma::mem_row_major);

        // make sure all threads finished using q_shared_h so we can store next tile
        __syncthreads();

        // write preloaded Q tile to shared memory
        if (i_head_next < N_HEAD) {
#pragma unroll
            for (int i_q = tid, i_q_next = 0; i_q < N_Q_TILE; i_q += THREADS_PER_BLOCK) {
                const int i_head = i_q / (N_EMBD / 4);
                const int i_embd = i_q % (N_EMBD / 4);
                half4 q_packed;
                q_packed.h2[0] = __float22half2_rn(make_float2(q_next[i_q_next].x, q_next[i_q_next].y));
                q_packed.h2[1] = __float22half2_rn(make_float2(q_next[i_q_next].z, q_next[i_q_next].w));
                q_shared_h[i_head][i_embd] = q_packed.i2;
                ++i_q_next;
            }
        }

        // accumulate QK multiplication results from all block warps
        // (there are 256 threads in block and 256 matmul outputs)
        // TODO it will break if WARP_SIZE is not 32
        const int h = tid / K_VECS_PER_BLOCK;
        const int k = tid % K_VECS_PER_BLOCK;
        const float w_val = w_shared[i_head_0 + h];

        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            sum += qk_shared[w][h][k];
        }

        // ReLU, weight
        sum = sum > 0.0f ? sum : 0.0f;
        sum *= w_val;

        // wait until qk_shared[0] is no longer used
        __syncthreads();

        // reuse qk_shared[0] for storing partial results
        qk_shared[0][h][k] = sum;

        // wait until all threads write their results
        __syncthreads();

        // accumulate result over heads
        if (tid < K_VECS_PER_BLOCK) {
#pragma unroll
            for (int i_head = 0; i_head < HEADS_PER_INNER_LOOP; ++i_head) {
                score_k += qk_shared[0][i_head][tid];
            }
        }

        // make sure all threads finished using qk_shared
        __syncthreads();
    }

    // phase 4 - store output to VRAM

    if (tid < K_VECS_PER_BLOCK) {
        const int i_kv = start_kv + tid;
        if (i_kv < n_kv) {
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_k + __half2float(m_base[i_kv]);
        }
    }
}

#else // defined(TURING_MMA_AVAILABLE)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_wmma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {
    GGML_UNUSED_VARS(Q, K, W, M, dst,
        n_stream, n_batch, n_kv,
        nb1, nb2, nb3,
        nbq1, nbq2, nbq3,
        nbk1, nbk2, nbk3,
        nbw1, nbw2, nbw3,
        nem3);
    NO_DEVICE_CODE;
}

#endif // defined(TURING_MMA_AVAILABLE)
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// ---------------------------------------------------------------------------------------------------------------------
// QSA_SELECT scoring on Volta tensor cores

// Ported from Strata-AC922 (https://github.com/eelgaev/Strata-AC922, MIT License, see licenses/LICENSE-strata):
// the scores_volta_kernel in src/kernels/cuda/qsa_select.cu. FP16 wmma m16n16k16 with both operands split into
// hi = fp16(x) and lo = fp16((x - hi)*2^11); Ah*Bh + Ah*Bl + Al*Bh keeps FP32-level accuracy. Volta's tensor cores
// truncate when accumulating, so Ah*Bh goes through a fresh fragment per 16-dim step and is added with FP32 adds.
// The Q8_0 keys are dequantized during the stage and split the same way. 16 tokens share each key read.
// Capability branch, not a fallback: only sm_70 runs this, other GPUs keep the SIMT tile kernel.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_TURING
#define LIGHTNING_INDEXER_VOLTA_MMA 1
#else
#define LIGHTNING_INDEXER_VOLTA_MMA 0
#endif

struct lightning_indexer_scores_volta_smem {
    half  qh[4][16][136]; // queries hi, [head][token][dim], 136 halves per row for the wmma loads
    half  ql[4][16][136]; // queries lo
    half  kh[4][16][24];  // per warp: the current 16-dim key slice hi, [warp][key][dim]
    half  kl[4][16][24];  // the same slice lo
    float ep[4][16][20];  // per warp: the epilogue tile [key][token]
};

static __device__ __forceinline__ void lightning_indexer_split16(const float x, half & hi, half & lo) {
    hi = __float2half_rn(x);
    lo = __float2half_rn((x - __half2float(hi))*2048.0f);
}

template <ggml_type TYPE_K>
static __device__ __forceinline__ void lightning_indexer_read8(const char * __restrict__ row, const int d0, float4 & v0, float4 & v1) {
    if constexpr (TYPE_K == GGML_TYPE_F32) {
        v0 = reinterpret_cast<const float4 *>(row)[d0/4];
        v1 = reinterpret_cast<const float4 *>(row)[d0/4 + 1];
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
        dequantize_k(row, &v0, d0);
        dequantize_k(row, &v1, d0 + 4);
    }
}

template <ggml_type TYPE_K, bool VISIBLE_ONLY = false>
static __global__ void __launch_bounds__(128) lightning_indexer_scores_volta_kernel(
        const float * __restrict__ Q, const char * __restrict__ K, const int32_t * __restrict__ cells, const float w,
        float * __restrict__ dst, const size_t nbq1, const size_t nbq2, const size_t nbk2, const size_t nb1,
        const int64_t n_batch, const int64_t n_kv,
        const int32_t * __restrict__ rng, const int64_t s_rng, const int n_top) {
#if LIGHTNING_INDEXER_VOLTA_MMA
    constexpr int   VQ       = 16;   // tokens per block (one m16 tile)
    constexpr int   VITER    = 4;    // 16-key tiles per warp
    constexpr int   VQS      = 136;  // halves per query row in the shared queries
    constexpr int   VKS      = 24;   // halves per key row of a warp's 16-dim slice
    constexpr float LO_SCALE = 2048.0f;

    extern __shared__ __align__(16) unsigned char smraw[];
    lightning_indexer_scores_volta_smem & S = *reinterpret_cast<lightning_indexer_scores_volta_smem *>(smraw);

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int64_t q0 = (int64_t) blockIdx.y*VQ;

    // Test all sixteen rows, including disjoint or nonmonotone sequence ranges.
    // The block covers 4 warps x VITER iterations x 16 keys. Only skip it if
    // no consumer reads any of its scores. Keep the original WMMA computation,
    // reduction order and output stride for every tile that may be read.
    if constexpr (VISIBLE_ONLY) {
        constexpr int tile_keys = 4*VITER*16;
        const int64_t first = (int64_t) blockIdx.x * tile_keys;
        int need = 0;
        if (t < VQ && q0 + t < n_batch) {
            const int32_t * limits = rng + (q0 + t)*s_rng;
            const int64_t lo = limits[0], hi = limits[1];
            need = hi - lo > n_top && lo < first + tile_keys && first < hi;
        }
        if (!__syncthreads_or(need)) {
            return;
        }
    }

    // stage the queries of every head, split into hi/lo halves
    for (int i = t; i < VQ*4*(128/4); i += 128) {
        const int row = i / (128/4);
        const int c   = i % (128/4);
        const int qr  = row / 4;
        const int h   = row % 4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (q0 + qr < n_batch) {
            v = *reinterpret_cast<const float4 *>((const char *) Q + (q0 + qr)*nbq2 + h*nbq1 + c*sizeof(float4));
        }
        const float x[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            lightning_indexer_split16(x[j], S.qh[h][qr][c*4 + j], S.ql[h][qr][c*4 + j]);
        }
    }

    __syncthreads();

    for (int it = 0; it < VITER; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.x*VITER + it)*4 + warp)*16;
        if (b0 >= n_kv) {
            break; // warp-uniform
        }

        // this lane's share of the key slice: key lane/2, 8 dims at (lane%2)*8; key b is row cells[b] of the table
        const int kr = lane >> 1;
        const int kc = (lane & 1)*8;
        const int64_t row = b0 + kr;
        const bool rv = row < n_kv;
        const char * kp = K + (rv ? (int64_t) cells[row] : 0)*nbk2;

        float4 n0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 n1 = n0;
        if (rv) {
            lightning_indexer_read8<TYPE_K>(kp, kc, n0, n1);
        }

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4], cor[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            wmma::fill_fragment(acc[h], 0.0f);
            wmma::fill_fragment(cor[h], 0.0f);
        }

#pragma unroll 1
        for (int kk = 0; kk < 128/16; ++kk) {
            const float x[8] = { n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w };
            __syncwarp();
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lightning_indexer_split16(x[j], S.kh[warp][kr][kc + j], S.kl[warp][kr][kc + j]);
            }
            __syncwarp();
            if (kk + 1 < 128/16 && rv) { // the next slice's loads behind this slice's products
                lightning_indexer_read8<TYPE_K>(kp, kc + (kk + 1)*16, n0, n1);
            }

            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> Ah, Al;
            wmma::load_matrix_sync(Ah, &S.kh[warp][0][0], VKS);
            wmma::load_matrix_sync(Al, &S.kl[warp][0][0], VKS);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> Bh, Bl;
                wmma::load_matrix_sync(Bh, &S.qh[h][0][kk*16], VQS);
                wmma::load_matrix_sync(Bl, &S.ql[h][0][kk*16], VQS);
                // hi*hi in a fresh fragment, added with FP32 adds (the tensor cores truncate when accumulating)
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> st;
                wmma::fill_fragment(st, 0.0f);
                wmma::mma_sync(st, Ah, Bh, st);
#pragma unroll
                for (int e = 0; e < st.num_elements; ++e) {
                    acc[h].x[e] += st.x[e];
                }
                wmma::mma_sync(cor[h], Ah, Bl, cor[h]);
                wmma::mma_sync(cor[h], Al, Bh, cor[h]);
            }
        }

        // relu per head, weighted by the head, added in order; this lane holds tokens/keys at (i/16, i%16)
        float s_out[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_out[j] = 0.0f;
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sc;
#pragma unroll
            for (int e = 0; e < sc.num_elements; ++e) {
                const float d = acc[h].x[e] + cor[h].x[e]*(1.0f/LO_SCALE);
                sc.x[e] = d > 0.0f ? d : 0.0f;
            }
            wmma::store_matrix_sync(&S.ep[warp][0][0], sc, 16 + 4, wmma::mem_row_major); // [key][token]
            __syncwarp();
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int i = lane + 32*j;
                s_out[j] += S.ep[warp][i % 16][i / 16]*w;
            }
            __syncwarp();
        }

        // masked write [token][key]
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i  = lane + 32*j;
            const int qr = i / 16;
            const int br = i % 16;
            const int64_t b = b0 + br;
            if (q0 + qr < n_batch && b < n_kv) {
                ((float *) ((char *) dst + (q0 + qr)*nb1))[b] = s_out[j];
            }
        }
    }
#endif // LIGHTNING_INDEXER_VOLTA_MMA
}

void swift_prefill14(
        const float * q_d, size_t nbq1, size_t nbq2, int64_t n_batch,
        const ggml_tensor * k, const int32_t * cells_d, int64_t n_pool, float head_scale,
        float * dst_d, size_t nb1, cudaStream_t stream,
        const int32_t * rng, int64_t s_rng, int n_top) {
    GGML_ASSERT(k->ne[0] == 128 && k->ne[1] == 1 && k->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(k->nb[0] == ggml_type_size(k->type) && nbq2 % sizeof(float) == 0);
    constexpr int VQ = 16;
    constexpr int KEYS_PER_BLOCK = 4*4*16;
    const dim3 grid((unsigned) ((n_pool + KEYS_PER_BLOCK - 1)/KEYS_PER_BLOCK),
                    (unsigned) ((n_batch + VQ - 1)/VQ), 1);
    lightning_indexer_scores_volta_kernel<GGML_TYPE_Q8_0, true>
            <<<grid, 128, sizeof(lightning_indexer_scores_volta_smem), stream>>>(
            q_d, (const char *) k->data, cells_d, head_scale, dst_d, nbq1, nbq2,
            k->nb[2], nb1, n_batch, n_pool, rng, s_rng, n_top);
}

#define LIGHTNING_INDEXER_SCORES_VOLTA_CASE(type_K)                                       \
    if (k->type == (type_K)) {                                                            \
        lightning_indexer_scores_volta_kernel<type_K><<<grid, block, smem, stream>>>(     \
            q_d, k_d, cells_d, head_scale, dst_d, nbq1, nbq2, k->nb[2], nb1, n_batch, n_pool, nullptr, 0, 0); \
    } else

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half  * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float       * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_shared[i_kv_local] + __half2float(m_base[i_kv]);
        }
    }
}

template <bool RANGE>
static __device__ __forceinline__ float nano_mask_value(const half * row, int col) {
    if constexpr (RANGE) {
        const int32_t * span = (const int32_t *) row;
        return col >= span[0] && col < span[1] ? 0.0f : -INFINITY;
    } else {
        return __half2float(row[col]);
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K,
          bool HAS_MASK = true, bool RANGE = false>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    // The four Nano queries fit in 2 KiB. Load them in one pass so that
    // all warps can consume every head without reusing shared storage.
    constexpr int N_HEAD_INNER = RANGE ? N_HEAD : N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            float m_val = 0.0f;
            if constexpr (HAS_MASK) {
                const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                m_val = nano_mask_value<RANGE>(m_base, i_kv);
            }
            dst_base[i_kv] = dst_shared[tid] + m_val;
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K, bool HAS_MASK = true, bool RANGE = false>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            float m_val = 0.0f;
            if constexpr (HAS_MASK) {
                const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                m_val = nano_mask_value<RANGE>(m_base, i_kv);
            }
            dst_base[i_kv] = score[j] + m_val;
        }
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Split the query once per prompt tile. Each packed row is shared across
// all 64-key blocks, including the zero-padded tail of the last tile.
static __global__ void nano_pack_index_queries(
        const float * __restrict__ q, half * __restrict__ packed, int n_batch, size_t nbq1, size_t nbq2) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int token = row / 4;
    const int offset = 4 * (threadIdx.x % 32);
    float4 value = make_float4(0, 0, 0, 0);
    if (token < n_batch) {
        const char * src = (const char *) q + token * nbq2 + (row % 4) * nbq1;
        value = ((const float4 *) src)[offset / 4];
    }
    const float v[4] = {value.x, value.y, value.z, value.w};
    const int dst = row * 256 + offset;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        lightning_indexer_split16(v[j], packed[dst+j], packed[dst+128+j]);
    }
}

// Stage at most 16K keys at a time (4 MiB) for reuse by multiple
// query tiles. Round once to the same F16 value used in the WMMA path.
// Grid X is a multiple of eight blocks so the 64-key tail is zeroed.
static __global__ void nano_pack_index_keys(
        const char * __restrict__ k, half * __restrict__ staged, int nk, size_t nbk2) {
    constexpr dequantize_V_t dequantize = get_dequantize_V<GGML_TYPE_Q8_0, float, 4>();
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int off = 4 * (threadIdx.x % 32);
    float4 key = make_float4(0, 0, 0, 0);
    if (row < nk) {
        dequantize(k + row * nbk2, &key, off);
    }
    half2 * dst = (half2 *) (staged + row * 128 + off);
    dst[0] = make_half2(key.x, key.y);
    dst[1] = make_half2(key.z, key.w);
}

// 16 queries x 4 heads share 64 keys. The SIMT tile already rounds the
// dequantized keys to F16. Keep the low bits of each F32 query as a second
// scaled half, and add each 16-wide tensor-core product in ordinary FP32.
template <bool RANGE, bool STAGED = false>
static __global__ void __launch_bounds__(256, 2) nano_index_wmma(
        const half * __restrict__ packed, const char * __restrict__ k, const float * __restrict__ w,
        const half * __restrict__ mask, float * __restrict__ dst, int n_batch, int n_kv,
        size_t nbk2, size_t nbw1, size_t nbm1, size_t nb1, int first) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    constexpr int stride = 72;
    constexpr int tile = 64;
    constexpr dequantize_V_t dequantize = get_dequantize_V<GGML_TYPE_Q8_0, float, 4>();
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int query0 = blockIdx.y * 16;
    const int key0 = first + blockIdx.x * tile;
    const int qr = (warp / 2) * 16, kr = (warp % 2) * 32;
    __shared__ __align__(32) unsigned char storage[3 * tile * stride * sizeof(half)];
    half * keys = (half *) storage;
    half * hi = keys + tile * stride;
    half * lo = hi + tile * stride;
    using accum = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
    accum main[2], residual[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        wmma::fill_fragment(main[j], 0.0f);
        wmma::fill_fragment(residual[j], 0.0f);
    }

#pragma unroll 1
    for (int d = 0; d < 128; d += tile) {
        if (d) {
            __syncthreads();
        }
        if constexpr (STAGED) {
            // Eight lanes cover a row in one 128-byte transaction. All
            // packed rows and the padded shared rows are uint4-aligned.
            const int c = 8 * (tid % 8);
#pragma unroll
            for (int r = tid / 8; r < tile; r += 32) {
                const int src = (blockIdx.x * tile + r) * 128 + d + c;
                const int pos = (query0 * 4 + r) * 256 + d + c;
                const int off = r * stride + c;
                *(uint4 *) (keys + off) = *(const uint4 *) ((const half *) k + src);
                *(uint4 *) (hi + off)   = *(const uint4 *) (packed + pos);
                *(uint4 *) (lo + off)   = *(const uint4 *) (packed + pos + 128);
            }
        } else {
            const int c = 4 * (tid % 16);
#pragma unroll
            for (int r = tid / 16; r < tile; r += 16) {
                float4 key = make_float4(0, 0, 0, 0);
                if (key0 + r < n_kv) {
                    dequantize(k + (key0 + r) * nbk2, &key, d + c);
                }
                const int off = r * stride + c;
                ((half2 *) (keys + off))[0] = make_half2(key.x, key.y);
                ((half2 *) (keys + off))[1] = make_half2(key.z, key.w);

                const int pos = (query0 * 4 + r) * 256 + d + c;
                *(uint2 *) (hi + off) = *(const uint2 *) (packed + pos);
                *(uint2 *) (lo + off) = *(const uint2 *) (packed + pos + 128);
            }
        }
        __syncthreads();
#pragma unroll
        for (int c0 = 0; c0 < tile; c0 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qh, ql;
            wmma::load_matrix_sync(qh, hi + qr * stride + c0, stride);
            wmma::load_matrix_sync(ql, lo + qr * stride + c0, stride);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> key;
                wmma::load_matrix_sync(key, keys + (kr + j * 16) * stride + c0, stride);
                accum term;
                wmma::fill_fragment(term, 0.0f);
                wmma::mma_sync(term, qh, key, term);
                wmma::mma_sync(residual[j], ql, key, residual[j]);
#pragma unroll
                for (int i = 0; i < term.num_elements; ++i) {
                    main[j].x[i] += term.x[i];
                }
            }
        }
    }

    __syncthreads();
    float * dots = (float *) storage;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < main[j].num_elements; ++i) {
            main[j].x[i] += residual[j].x[i] * (1.0f / 2048.0f);
        }
        wmma::store_matrix_sync(dots + qr * tile + kr + j * 16, main[j], tile, wmma::mem_row_major);
    }
    __syncthreads();
#pragma unroll
    for (int row = tid / tile; row < 16; row += 4) {
        const int token = query0 + row, col = key0 + tid % tile;
        if (token < n_batch && col < n_kv) {
            const float * weights = (const float *) ((const char *) w + token * nbw1);
            const half * m = (const half *) ((const char *) mask + token * nbm1);
            float score = 0;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                score += fmaxf(dots[(4 * row + h) * tile + tid % tile], 0.f) * weights[h];
            }
            ((float *) ((char *) dst + token * nb1))[col] = score + nano_mask_value<RANGE>(m, col);
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// Nano prefill. Each warp scores two queries against 128 keys. A thread owns
// four keys and all four heads, with the same serial F32 dot products as tile.
template <bool RANGE>
static __global__ void __launch_bounds__(256, 2) nano_index_tile(
        const float * __restrict__ q, const char * __restrict__ k, const float * __restrict__ w,
        const half * __restrict__ mask, float * __restrict__ dst, int n_batch, int n_kv,
        size_t nbq1, size_t nbq2, size_t nbk2, size_t nbw1, size_t nbm1, size_t nb1) {
    constexpr int KEYS = 128, TOKENS = 16, HEADS = 4;
    constexpr dequantize_V_t dequantize = get_dequantize_V<GGML_TYPE_Q8_0, float, 4>();
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = 32*warp + lane;
    const int kv0  = blockIdx.x*KEYS;
    const int q0   = blockIdx.y*TOKENS;
    // Stage 32 dimensions at a time. An odd pair stride keeps the keys of
    // consecutive lanes in distinct banks. Each query read is a broadcast.
    __shared__ float2 keys[KEYS][17];
    __shared__ float2 queries[TOKENS][HEADS][17];
    float dots[2][HEADS][4] = {};

#pragma unroll 1
    for (int d = 0; d < 128; d += 32) {
        if (d > 0) {
            __syncthreads();
        }
        const int c = tid % 8;
#pragma unroll
        for (int r = tid / 8; r < KEYS; r += 32) {
            float4 v = make_float4(0, 0, 0, 0);
            if (kv0 + r < n_kv) {
                dequantize(k + (kv0 + r)*nbk2, &v, d + 4*c);
            }
            // Preserve the F16 rounding of lightning_indexer_kernel_tile.
            keys[r][2*c + 0] = __half22float2(make_half2(v.x, v.y));
            keys[r][2*c + 1] = __half22float2(make_half2(v.z, v.w));
        }
#pragma unroll
        for (int r = tid / 8; r < TOKENS*HEADS; r += 32) {
            const int t = r / HEADS, h = r % HEADS;
            float4 v = make_float4(0, 0, 0, 0);
            if (q0 + t < n_batch) {
                const char * row = (const char *) q + (q0 + t)*nbq2 + h*nbq1;
                v = ((const float4 *) row)[d/4 + c];
            }
            queries[t][h][2*c + 0] = make_float2(v.x, v.y);
            queries[t][h][2*c + 1] = make_float2(v.z, v.w);
        }
        __syncthreads();

#pragma unroll 2
        for (int p = 0; p < 16; ++p) {
            float2 kv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                kv[j] = keys[lane + 32*j][p];
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    const float2 qv = queries[warp + 8*t][h][p];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dots[t][h][j] = fmaf(kv[j].x, qv.x, dots[t][h][j]);
                        dots[t][h][j] = fmaf(kv[j].y, qv.y, dots[t][h][j]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int token = q0 + warp + 8*t;
        if (token >= n_batch) {
            continue;
        }
        const float * weights = (const float *) ((const char *) w + token*nbw1);
        const half * m = (const half *) ((const char *) mask + token*nbm1);
        float * out = (float *) ((char *) dst + token*nb1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = kv0 + lane + 32*j;
            if (col < n_kv) {
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    score += fmaxf(dots[t][h][j], 0.0f)*weights[h];
                }
                out[col] = score + nano_mask_value<RANGE>(m, col);
            }
        }
    }
}

// Nano decode: eight lanes per key, with the original 32-lane reduction
// order. Each lane computes the four partial sums that previously lived at
// lanes l, l+8, l+16 and l+24. The verification rows share K.
template<int NT, bool PAIR = false>
static __global__ void __launch_bounds__(256, 3) nano_index_decode(
        const float * __restrict__ q, const char * __restrict__ k, const float * __restrict__ w,
        const half * __restrict__ mask, float * __restrict__ dst, int n_kv,
        size_t nbq1, size_t nbq2, size_t nbk2, size_t nbw1, size_t nbm1, size_t nb1) {
    constexpr dequantize_V_t dequantize = get_dequantize_V<GGML_TYPE_Q8_0, float, 4>();
    const int tid = threadIdx.x;
    const int lane = tid % 8;
    constexpr int NK = PAIR ? 2 : 1;
    const int first = blockIdx.x * (NK * 32);
    const int row0 = tid / 8;
    __shared__ float4 queries[NT * 4][32];
    __shared__ float weights[NT * 4];
    for (int i = tid; i < NT * 4 * 32; i += 256) {
        const int row = i / 32;
        const char * src = (const char *) q + (row / 4) * nbq2 + (row % 4) * nbq1;
        queries[row][tid % 32] = ((const float4 *) src)[tid % 32];
    }
    if (tid < NT * 4) {
        weights[tid] = ((const float *) ((const char *) w + (tid / 4) * nbw1))[tid % 4];
    }

    // Q8_0 keys occupy 17 aligned uint2 loads. Stage 64 consecutive
    // keys with a pitch of 40 words to separate the four groups of eight
    // lanes into distinct shared banks. Zero-pad only the last tile.
    static_assert(QK8_0 == 32 && 4*sizeof(block_q8_0) == 17*sizeof(uint2), "unexpected Q8_0 layout");
    __shared__ uint2 stage[PAIR ? 64 : 1][20];
    if constexpr (PAIR) {
        const uint2 * src = (const uint2 *) k + (size_t) first * 17;
#pragma unroll
        for (int i = tid; i < 64 * 17; i += 256) {
            stage[i / 17][i % 17] = first + i / 17 < n_kv ? src[i] : make_uint2(0, 0);
        }
        __syncthreads();
    }

    float4 keys[NK][4];
#pragma unroll
    for (int j = 0; j < NK; ++j) {
        const int row = row0 + 32*j;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if constexpr (PAIR) {
                dequantize(stage[row], &keys[j][b], 32*b + 4*lane);
            } else {
                keys[j][b] = make_float4(0, 0, 0, 0);
                if (first + row < n_kv) {
                    dequantize(k + (first + row) * nbk2, &keys[j][b], 32*b + 4*lane);
                }
            }
        }
    }
    if constexpr (!PAIR) {
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float score[NK] = {};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot[NK][4] = {};
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float4 v = queries[4*t + h][8*b + lane];
#pragma unroll
                for (int j = 0; j < NK; ++j) {
                    ggml_cuda_mad(dot[j][b], v.x, keys[j][b].x);
                    ggml_cuda_mad(dot[j][b], v.y, keys[j][b].y);
                    ggml_cuda_mad(dot[j][b], v.z, keys[j][b].z);
                    ggml_cuda_mad(dot[j][b], v.w, keys[j][b].w);
                }
            }
#pragma unroll
            for (int j = 0; j < NK; ++j) {
                const float both = __fadd_rn(__fadd_rn(dot[j][0], dot[j][2]), __fadd_rn(dot[j][1], dot[j][3]));
                const float sum = warp_reduce_sum<8>(both);
                score[j] += (sum > 0.0f ? sum : 0.0f) * weights[4*t + h];
            }
        }
#pragma unroll
        for (int j = 0; j < NK; ++j) {
            const int key = first + row0 + 32*j;
            if (lane == 0 && key < n_kv) {
                const half * m = (const half *) ((const char *) mask + t*nbm1);
                ((float *) ((char *) dst + t*nb1))[key] = score[j] + nano_mask_value<true>(m, key);
            }
        }
    }
}

// Adjacent Q8_0 keys fit 17 aligned uint4 loads. One group of eight
// lanes shares each pair and its query fragments. Full tiles only.
template<int NT, int THREADS>
static __global__ void __launch_bounds__(THREADS, 768 / THREADS) nano_index_pairs(
        const float * __restrict__ q, const uint4 * __restrict__ k, const float * __restrict__ w,
        const half * __restrict__ mask, float * __restrict__ dst,
        size_t nbq1, size_t nbq2, size_t nbw1, size_t nbm1, size_t nb1) {
    static_assert(QK8_0 == 32 && 8*sizeof(block_q8_0) == 17*sizeof(uint4), "unexpected Q8_0 pair size");
    constexpr int groups = THREADS/8;
    constexpr dequantize_V_t dequantize = get_dequantize_V<GGML_TYPE_Q8_0, float, 4>();
    const int tid = threadIdx.x;
    const int lane = tid % 8;
    const int group = tid / 8;
    const int first = blockIdx.x * groups;
    __shared__ float4 queries[NT * 4][32];
    __shared__ float weights[NT * 4];
    // 72 words per pair offset neighboring groups by eight shared banks.
    __shared__ uint4 stage[groups][18];
#pragma unroll
    for (int i = tid; i < groups * 17; i += THREADS) {
        stage[i / 17][i % 17] = k[(size_t) first*17 + i];
    }
#pragma unroll
    for (int i = tid; i < NT * 4 * 32; i += THREADS) {
        const int row = i / 32;
        const char * src = (const char *) q + (row / 4) * nbq2 + (row % 4) * nbq1;
        queries[row][i % 32] = ((const float4 *) src)[i % 32];
    }
    if (tid < NT * 4) {
        weights[tid] = ((const float *) ((const char *) w + (tid / 4) * nbw1))[tid % 4];
    }
    __syncthreads();

    float4 keys[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            dequantize(stage[group], &keys[j][b], 128*j + 32*b + 4*lane);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot[2][4] = {};
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float4 v = queries[4*t + h][8*b + lane];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    ggml_cuda_mad(dot[j][b], v.x, keys[j][b].x);
                    ggml_cuda_mad(dot[j][b], v.y, keys[j][b].y);
                    ggml_cuda_mad(dot[j][b], v.z, keys[j][b].z);
                    ggml_cuda_mad(dot[j][b], v.w, keys[j][b].w);
                }
            }
            float p[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                p[j] = __fadd_rn(__fadd_rn(dot[j][0], dot[j][2]), __fadd_rn(dot[j][1], dot[j][3]));
            }
            // In the XOR-4 step send the odd key up and the even key
            // down. Continue the same XOR-2 and XOR-1 tree independently.
            const float sent = lane < 4 ? p[1] : p[0];
            const float kept = lane < 4 ? p[0] : p[1];
            const float peer = ggml_cuda_shfl_xor(sent, 4, 8);
            const float sum = warp_reduce_sum<4>(__fadd_rn(kept, peer));
            score += (sum > 0.0f ? sum : 0.0f) * weights[4*t + h];
        }
        if (lane % 4 == 0) {
            const int key = 2*(first + group) + lane/4;
            const half * m = (const half *) ((const char *) mask + t*nbm1);
            float * out = (float *) ((char *) dst + t*nb1);
            out[key] = score + nano_mask_value<true>(m, key);
        }
    }
}
#endif

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3                                                                            \
        );                                                                                  \
    } else

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    const bool range = m->type == GGML_TYPE_I32 && m->ne[0] == 4;
    GGML_ASSERT(range || m->type == GGML_TYPE_F16);
    GGML_ASSERT(!range || (q->ne[0] == 128 && q->ne[1] == 4 && q->ne[2] > 0 &&
                           q->ne[3] == 1 && k->type == GGML_TYPE_Q8_0));

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const int mask_start = dst->op_params[0];
    GGML_ASSERT(mask_start >= 0 && mask_start + neq2 <= nem1);
    const half  *   m_d = (const half *) ((const char *) m->data + mask_start*nbm1);
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        static const int nano_tile = [] {
            const char * value = std::getenv("THUNDER_NEMO_INDEX_TILE");
            return value && value[0] >= '1' && value[0] <= '3' && !value[1] ? value[0] - '0' : 0;
        }();
        if (nano_tile && n_stream == 1 && n_batch >= 16 && n_kv >= 4096 && k->type == GGML_TYPE_Q8_0 &&
                (cc == GGML_CUDA_CC_VOLTA || cc == GGML_CUDA_CC_AMPERE_GA10X)) {
            if (nano_tile >= 2) {
                const dim3 grid((n_kv + 63)/64, (n_batch + 15)/16);
                constexpr int chunk = 16384;
                const bool stage = nano_tile == 3 && n_batch >= 64;
                const size_t query_size = (size_t) grid.y * 64 * 256;
                ggml_cuda_pool_alloc<half> packed(ctx.pool(), query_size + (stage ? 128 * chunk : 0));
                nano_pack_index_queries<<<grid.y * 8, 256, 0, ctx.stream()>>>(
                        q_d, packed.get(), n_batch, nbq1, nbq2);
                if (stage) {
                    half * keys = packed.get() + query_size;
                    for (int first = 0; first < n_kv; first += chunk) {
                        const int count = n_kv - first < chunk ? n_kv - first : chunk;
                        const dim3 blocks((count + 63)/64, grid.y);
                        nano_pack_index_keys<<<blocks.x * 8, 256, 0, ctx.stream()>>>(
                                k_d + first * nbk2, keys, count, nbk2);
                        if (range) {
                            nano_index_wmma<true, true><<<blocks, 256, 0, ctx.stream()>>>(
                                    packed.get(), (const char *) keys, w_d, m_d, dst_d, n_batch, n_kv,
                                    nbk2, nbw1, nbm1, nb1, first);
                        } else {
                            nano_index_wmma<false, true><<<blocks, 256, 0, ctx.stream()>>>(
                                    packed.get(), (const char *) keys, w_d, m_d, dst_d, n_batch, n_kv,
                                    nbk2, nbw1, nbm1, nb1, first);
                        }
                    }
                } else if (range) {
                    nano_index_wmma<true><<<grid, 256, 0, ctx.stream()>>>(
                            packed.get(), k_d, w_d, m_d, dst_d, n_batch, n_kv, nbk2, nbw1, nbm1, nb1, 0);
                } else {
                    nano_index_wmma<false><<<grid, 256, 0, ctx.stream()>>>(
                            packed.get(), k_d, w_d, m_d, dst_d, n_batch, n_kv, nbk2, nbw1, nbm1, nb1, 0);
                }
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            const dim3 grid((n_kv + 127)/128, (n_batch + 15)/16);
            if (range) {
                nano_index_tile<true><<<grid, dim3(32, 8), 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nbq1, nbq2, nbk2, nbw1, nbm1, nb1);
            } else {
                nano_index_tile<false><<<grid, dim3(32, 8), 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, dst_d, n_batch, n_kv, nbq1, nbq2, nbk2, nbw1, nbm1, nb1);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
#endif
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        if (range) {
            lightning_indexer_kernel_tile<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, 128, 4, GGML_TYPE_Q8_0, true, true>
                <<<grid, block, 0, ctx.stream()>>>(
                    q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv, nb1, nb2, nb3,
                    nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (range && n_batch >= 1 && n_batch <= 3 && n_stream == 1 &&
                n_kv >= 8192 && ggml_cuda_is_aligned(q, 16) &&
                (cc == GGML_CUDA_CC_VOLTA || cc == GGML_CUDA_CC_AMPERE_GA10X)) {
            static const bool enabled = [] {
                const char * value = std::getenv("THUNDER_NEMO_INDEX_DECODE");
                return value && std::strcmp(value, "1") == 0;
            }();
            static const bool pair = [] {
                const char * value = std::getenv("THUNDER_NEMO_INDEX_PAIR");
                return value && std::strcmp(value, "1") == 0;
            }();
            if (enabled && pair && k->type == GGML_TYPE_Q8_0 && nek0 == 128 && nek1 == 1 && nek3 == 1 &&
                    nbk2 == 4*sizeof(block_q8_0) && ggml_cuda_is_aligned(k, alignof(uint2))) {
                static const bool stride = [] {
                    const char * value = std::getenv("THUNDER_NEMO_INDEX_STRIDE");
                    return value && std::strcmp(value, "1") == 0;
                }();
                // Individual keys are 136 bytes. Only the pair must be uint4-aligned.
                if (stride && n_kv % 64 == 0 && (uintptr_t) k_d % alignof(uint4) == 0) {
                    const uint4 * pairs = (const uint4 *) k_d;
                    if (n_batch == 1) {
                        nano_index_pairs<1, 128><<<n_kv/32, 128, 0, ctx.stream()>>>(
                                q_d, pairs, w_d, m_d, dst_d, nbq1, nbq2, nbw1, nbm1, nb1);
                    } else if (n_batch == 2) {
                        nano_index_pairs<2, 128><<<n_kv/32, 128, 0, ctx.stream()>>>(
                                q_d, pairs, w_d, m_d, dst_d, nbq1, nbq2, nbw1, nbm1, nb1);
                    } else {
                        nano_index_pairs<3, 256><<<n_kv/64, 256, 0, ctx.stream()>>>(
                                q_d, pairs, w_d, m_d, dst_d, nbq1, nbq2, nbw1, nbm1, nb1);
                    }
                    CUDA_CHECK(cudaGetLastError());
                    static const bool logged = [] {
                        GGML_LOG_INFO("NemoChonk: paired Q8 index scoring with lane exchange\n");
                        return true;
                    }();
                    GGML_UNUSED(logged);
                    return;
                }
                const int blocks = (n_kv - 1)/64 + 1;
                if (n_batch == 1) {
                    nano_index_decode<1, true><<<blocks, 256, 0, ctx.stream()>>>(
                            q_d, k_d, w_d, m_d, dst_d, n_kv, nbq1, nbq2, nbk2, nbw1, nbm1, nb1);
                } else if (n_batch == 2) {
                    nano_index_decode<2, true><<<blocks, 256, 0, ctx.stream()>>>(
                            q_d, k_d, w_d, m_d, dst_d, n_kv, nbq1, nbq2, nbk2, nbw1, nbm1, nb1);
                } else {
                    nano_index_decode<3, true><<<blocks, 256, 0, ctx.stream()>>>(
                            q_d, k_d, w_d, m_d, dst_d, n_kv, nbq1, nbq2, nbk2, nbw1, nbm1, nb1);
                }
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            if (enabled && n_batch > 1) {
                const int blocks = (n_kv + 31)/32;
                if (n_batch == 2) {
                    nano_index_decode<2><<<blocks, 256, 0, ctx.stream()>>>(
                            q_d, k_d, w_d, m_d, dst_d, n_kv, nbq1, nbq2, nbk2, nbw1, nbm1, nb1);
                } else {
                    nano_index_decode<3><<<blocks, 256, 0, ctx.stream()>>>(
                            q_d, k_d, w_d, m_d, dst_d, n_kv, nbq1, nbq2, nbk2, nbw1, nbm1, nb1);
                }
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
#endif
        if (range) {
            lightning_indexer_kernel_vec<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, 128, 4, GGML_TYPE_Q8_0, true, true>
                <<<grid, block, 0, ctx.stream()>>>(
                    q_d, k_d, w_d, m_d, dst_d, n_stream, n_batch, n_kv, nb1, nb2, nb3,
                    nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// QSA_SELECT scoring of up to QSA_SV_TOKENS tokens in one pass over the keys (decode and MTP verify batches)
//
// A warp holds QSA_SV_KPW keys at a time, lane l the dims [4l, 4l + 4) of each, the layout of
// lightning_indexer_kernel_vec, and forms the same per-lane partial products (fma over x, y, z, w from 0). Per token the
// 16 (key, head) partials of a lane are reduce-scattered over the warp with warp_reduce_sum's pairing order (xor 16, 8,
// 4, 2) and the last pair (xor 1) is summed on both lanes: every sum is the same binary tree of the same partials that
// warp_reduce_sum builds on each lane, so the scores are bit for bit the vec kernel's (relu per head, weighted, heads
// in order, + 0 as its unmasked write). The keys are read once for all tokens, through cells, in their stored type: 16
// instead of 80 shuffles per token and 4 keys, no F32 copy of the table. 4 keys per warp rather than 8 halve the
// registers of the partials (on V100 52288 pools x 4 tokens: 48 us against 56 us).

#define QSA_SV_THREADS 256
#define QSA_SV_TOKENS  8
#define QSA_SV_KPW     4

// p[v] (v = 0..15) of every lane reduce-scattered over the warp: lanes 2v and 2v + 1 return the sum of p[v] over the
// lanes, the tree of warp_reduce_sum (xor 16, 8, 4, 2, 1), so it equals warp_reduce_sum(p[v]) bitwise
static __device__ __forceinline__ float qsa_reduce_scatter16(const float (&p)[16], const int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? p[i + 8] : p[i]) + __shfl_xor_sync(0xffffffff, hi ? p[i] : p[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffff, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffff, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool  hi = (lane & 2) != 0;
    const float r1 = (hi ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffff, hi ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffff, r1, 1);
}

template <ggml_type TYPE_K>
static __global__ void __launch_bounds__(QSA_SV_THREADS) qsa_scores_vec_kernel(
        const float * __restrict__ Q, const size_t nbq1, const size_t nbq2, const int n_batch,
        const char * __restrict__ K, const size_t nbk2, const int32_t * __restrict__ cells, const int64_t n_kv,
        const float w, float * __restrict__ dst, const size_t nb1) {
    constexpr int WARPS = QSA_SV_THREADS/WARP_SIZE;
    constexpr int KPW   = QSA_SV_KPW;

    __shared__ float4 sq[QSA_SV_TOKENS][4][WARP_SIZE]; // [token][head][lane]: each lane's 4 dims of the query

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    for (int i = threadIdx.x; i < n_batch*4*WARP_SIZE; i += QSA_SV_THREADS) {
        const int t = i / (4*WARP_SIZE);
        const int h = i / WARP_SIZE % 4;
        const int c = i % WARP_SIZE;
        sq[t][h][c] = *(const float4 *) ((const char *) Q + t*nbq2 + h*nbq1 + c*sizeof(float4));
    }

    __syncthreads();

    for (int64_t k0 = ((int64_t) blockIdx.x*WARPS + warp)*KPW; k0 < n_kv; k0 += (int64_t) gridDim.x*WARPS*KPW) {
        // the 4 dims of this lane of KPW keys, keys past n_kv are zero
        float4 kr[KPW];
#pragma unroll
        for (int k = 0; k < KPW; ++k) {
            kr[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (k0 + k < n_kv) {
                const char * row = K + (int64_t) cells[k0 + k]*nbk2;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    kr[k] = ((const float4 *) row)[lane];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(row, &kr[k], lane*4);
                }
            }
        }

        for (int t = 0; t < n_batch; ++t) {
            float p[KPW*4]; // [key][head]
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float4 q_vec = sq[t][h][lane];
#pragma unroll
                for (int k = 0; k < KPW; ++k) {
                    float qk = 0.0f;
                    ggml_cuda_mad(qk, q_vec.x, kr[k].x);
                    ggml_cuda_mad(qk, q_vec.y, kr[k].y);
                    ggml_cuda_mad(qk, q_vec.z, kr[k].z);
                    ggml_cuda_mad(qk, q_vec.w, kr[k].w);
                    p[k*4 + h] = qk;
                }
            }

            // lanes 2v, 2v + 1 hold the head v%4 sum of key v/4; lane 8k gathers the heads of key k
            const float s0 = qsa_reduce_scatter16(p, lane);
            const float s1 = __shfl_down_sync(0xffffffff, s0, 2);
            const float s2 = __shfl_down_sync(0xffffffff, s0, 4);
            const float s3 = __shfl_down_sync(0xffffffff, s0, 6);

            const int64_t b = k0 + lane/8;
            if (lane % 8 == 0 && b < n_kv) {
                const float sh[4] = { s0, s1, s2, s3 };
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float sum = sh[h];
                    // ReLU, weight
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score += sum * w;
                }
                ((float *) ((char *) dst + t*nb1))[b] = score + 0.0f;
            }
        }
    }
}

#define QSA_SCORES_VEC_CASE(type_K)                                                        \
    if (k->type == (type_K)) {                                                             \
        qsa_scores_vec_kernel<type_K><<<grid, QSA_SV_THREADS, 0, stream>>>(                \
            q_d + t0*(nbq2/sizeof(float)), nbq1, nbq2, (int) nt, k_d, k->nb[2], cells_d,   \
            n_pool, head_scale, (float *) ((char *) dst_d + t0*nb1), nb1);                 \
    } else

// The unmasked scores of n_batch query tokens against the n_pool pooled keys, for QSA_SELECT: q points at the first
// token of the tile, pool b is scored with row cells[b] of k ([128, 1, n_rows], rows k->nb[2] apart, read in place),
// every head weighted by head_scale; row t of dst (nb1 apart) gets the n_pool scores of token t.
void ggml_cuda_lightning_indexer_scores(
        const float * q_d, size_t nbq1, size_t nbq2, int64_t n_batch,
        const ggml_tensor * k, const int32_t * cells_d, int64_t n_pool, float head_scale,
        float * dst_d, size_t nb1, cudaStream_t stream) {
    GGML_ASSERT(k->ne[0] == 128 && k->ne[1] == 1);
    GGML_ASSERT(k->nb[0] == ggml_type_size(k->type));
    GGML_ASSERT(nbq2 % sizeof(float) == 0);

    const char * k_d = (const char *) k->data;
    const int    id  = ggml_cuda_get_device();

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // capability branch, not a fallback: the wmma scorer is written for Volta's m16n16k16 and pays off from a tile of
    // tokens on; other GPUs and the small batches run the vector scorer
    if (n_batch >= LIGHTNING_INDEXER_TILE_TOKENS && volta_mma_available(ggml_cuda_info().devices[id].cc)) {
        constexpr int VQ = 16;
        constexpr int KEYS_PER_BLOCK = 4*4*16;

        dim3 block(128);
        dim3 grid((unsigned) ((n_pool + KEYS_PER_BLOCK - 1)/KEYS_PER_BLOCK),
                  (unsigned) ((n_batch + VQ - 1)/VQ), 1);
        const int smem = (int) sizeof(lightning_indexer_scores_volta_smem);

        LIGHTNING_INDEXER_SCORES_VOLTA_CASE(GGML_TYPE_F16)
        LIGHTNING_INDEXER_SCORES_VOLTA_CASE(GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_SCORES_VOLTA_CASE(GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_SCORES_VOLTA_CASE(GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_SCORES_VOLTA_CASE(GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_SCORES_VOLTA_CASE(GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_SCORES_VOLTA_CASE(GGML_TYPE_BF16)
        LIGHTNING_INDEXER_SCORES_VOLTA_CASE(GGML_TYPE_F32)
        GGML_ABORT("fatal error");
        return;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    // the keys of a block are QSA_SV_KPW per warp, consecutive pools; a few blocks per SM so that the query staging is
    // shared (8 per SM: 52288 pools x 4 tokens 48 us, 2 per SM 58 us)
    const int64_t keys_per_block = QSA_SV_KPW*(QSA_SV_THREADS/WARP_SIZE);
    const int64_t n_groups = (n_pool + keys_per_block - 1)/keys_per_block;
    const dim3 grid((unsigned) std::max<int64_t>(1, std::min<int64_t>(n_groups, 8*(int64_t) ggml_cuda_info().devices[id].nsm)));

    for (int64_t t0 = 0; t0 < n_batch; t0 += QSA_SV_TOKENS) {
        const int64_t nt = std::min<int64_t>(QSA_SV_TOKENS, n_batch - t0);

        QSA_SCORES_VEC_CASE(GGML_TYPE_F16)
        QSA_SCORES_VEC_CASE(GGML_TYPE_Q4_0)
        QSA_SCORES_VEC_CASE(GGML_TYPE_Q4_1)
        QSA_SCORES_VEC_CASE(GGML_TYPE_Q5_0)
        QSA_SCORES_VEC_CASE(GGML_TYPE_Q5_1)
        QSA_SCORES_VEC_CASE(GGML_TYPE_Q8_0)
        QSA_SCORES_VEC_CASE(GGML_TYPE_BF16)
        QSA_SCORES_VEC_CASE(GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 4) {
        return false;
    }
    if (m->type != GGML_TYPE_F16 && !(m->type == GGML_TYPE_I32 && nem0 == 4 &&
            neq1 == 4 && neq2 > 0 && neq3 == 1 && k->type == GGML_TYPE_Q8_0)) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}
