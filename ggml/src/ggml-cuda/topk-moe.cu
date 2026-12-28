#include "ggml-cuda/common.cuh"
#include "ggml.h"
#include "swift-config.cuh"
#include "topk-moe.cuh"

#include <cmath>
#include <initializer_list>

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool use_sigmoid;
    bool use_sqrt_softplus;
    bool with_norm;
    bool delayed_softmax;
    int  n_groups;
    int  n_group_used;
};

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

// Set -inf for experts outside the top n_group_used groups. Group score is the sum of its top-2 experts (DeepSeek V3).
template <int n_experts, int experts_per_thread>
__device__ void group_mask_warp_inplace(float (&vals)[experts_per_thread], const int n_groups, const int n_group_used, const int lane) {
    const int n_per_group = n_experts / n_groups;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    float score = -INFINITY; // lane g holds the score of group g
    for (int g = 0; g < n_groups; g++) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if ((i * warp_size + lane) / n_per_group == g) {
                top2 = fmaxf(top2, fminf(top1, vals[i]));
                top1 = fmaxf(top1, vals[i]);
            }
        }
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            const float o1 = ggml_cuda_shfl_xor(top1, offset, warp_size);
            const float o2 = ggml_cuda_shfl_xor(top2, offset, warp_size);
            top2 = fmaxf(fminf(top1, o1), fmaxf(top2, o2));
            top1 = fmaxf(top1, o1);
        }
        if (lane == g) {
            score = top1 + top2;
        }
    }

    // rank of each group, lower index wins ties
    int rank = 0;
    for (int g = 0; g < n_groups; g++) {
        const float other = ggml_cuda_shfl(score, g, warp_size);
        rank += other > score || (other == score && g < lane);
    }
    const auto keep = ggml_cuda_ballot(lane < n_groups && rank < n_group_used);

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int g = (i * warp_size + lane) / n_per_group;
        if (g >= n_groups || !((keep >> g) & 1)) {
            vals[i] = -INFINITY;
        }
    }
}

static __device__ constexpr int calc_experts_per_thread(int n_experts, int warp_size)
{
    if(n_experts <= warp_size) {
        return 1;
    }
    if(n_experts % warp_size == 0) {
        return n_experts / warp_size;
    }
    return n_experts / warp_size + 1;
}




template <int n>
__device__ __forceinline__ void topk_moe_set(float (&v)[n], const int idx, const float x) {
#pragma unroll
    for (int i = 0; i < n; i++) {
        if (i == idx) {
            v[i] = x;
        }
    }
}




template <int n>
__device__ __forceinline__ void topk_moe_lane_argmax(const float (&wt)[n], float & max_val, int & max_expert) {
    static_assert((n & (n - 1)) == 0, "the tree pairs the entries");
    float v[n];
    int   e[n];
#pragma unroll
    for (int i = 0; i < n; i++) {
        v[i] = wt[i];
        e[i] = i;
    }
#pragma unroll
    for (int w = 1; w < n; w *= 2) {
#pragma unroll
        for (int i = 0; i < n; i += 2*w) {
            if (v[i + w] > v[i]) {
                v[i] = v[i + w];
                e[i] = e[i + w];
            }
        }
    }
    max_val    = v[0];
    max_expert = threadIdx.x + e[0] * WARP_SIZE;
}




static __device__ __forceinline__ void topk_moe_quantize_block(const ggml_cuda_topk_moe_quant & q, const int qb) {
    constexpr int per_block = TOPK_MOE_ROWS_PER_BLOCK*WARP_SIZE;
    const int64_t blocks_per_row = q.ne0 / per_block;
    const int64_t t  = qb / blocks_per_row;
    const int64_t i0 = (qb - t*blocks_per_row)*per_block + threadIdx.y*WARP_SIZE + threadIdx.x;

    const float xi   = i0 < q.ne00 ? q.x[t*q.s_row + i0] : 0.0f;
    float       amax = fabsf(xi);
    float       sum  = xi;

    amax = warp_reduce_max<QK8_1>(amax);
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700))
    sum  = warp_reduce_sum<QK8_1>(sum);
#endif

    const float  d  = amax / 127.0f;
    const int8_t qv = amax == 0.0f ? 0 : roundf(xi / d);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)

    sum  = warp_reduce_sum<QK8_1>((float) qv);
#endif

    const int64_t i_cont = t*q.ne0 + i0;
    block_q8_1 * y = (block_q8_1 *) q.x_q8 + i_cont / QK8_1;
    y->qs[i_cont % QK8_1] = qv;
    if (i_cont % QK8_1 == 0) {
        y->ds = make_half2(d, sum);
    }
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
template <int n_experts, bool has_bias, bool fixed8 = false>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1) __global__ void topk_moe_cuda(
    const float *                  logits,
    float *                        weights,
    int32_t *                      ids,
    float *                        bias,
    const int                      n_rows,
    const int                      input_k,
    const float                    clamp_val,
    const float                    scale_val,
    const topk_moe_config          config,
    const ggml_cuda_topk_moe_quant quant) {
    const int n_expert_used = fixed8 ? 8 : input_k;
    if (quant.n_blocks > 0 && (int) blockIdx.x >= (int) gridDim.x - quant.n_blocks) {
        topk_moe_quantize_block(quant, (int) blockIdx.x - ((int) gridDim.x - quant.n_blocks));
        return;
    }
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += warp_size) {
        const int expert  = i + threadIdx.x;
        wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert = i + threadIdx.x;
            selection_wt[i / warp_size] =
                (n_experts % warp_size == 0 || expert < n_experts) ? wt[i / warp_size] + bias[expert] : -INFINITY;
            if (__isnanf(selection_wt[i / warp_size])) {
                selection_wt[i / warp_size] = -FLT_MAX;
            }
        }
    }

    // without bias, masking wt is safe: the matcher ensures the kept groups hold all used experts
    if (config.n_groups > 0) {
        if constexpr (has_bias) {
            group_mask_warp_inplace<n_experts>(selection_wt, config.n_groups, config.n_group_used, threadIdx.x);
        } else {
            group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, threadIdx.x);
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    ggml_cuda_pdl_lc();
    for (int k = 0; k < n_expert_used; k++) {
        float max_val    = wt[0];
        int   max_expert = threadIdx.x;

        if constexpr (has_bias) {
            float max_val_s = selection_wt[0];

#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && selection_wt[i] > max_val_s) {
                    max_val    = wt[i];
                    max_val_s  = selection_wt[i];
                    max_expert = expert;
                }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                    max_val    = val;
                    max_val_s  = val_s;
                    max_expert = expert;
                }
            }

            if ((max_expert & (WARP_SIZE - 1)) == threadIdx.x) {
                topk_moe_set<experts_per_thread>(selection_wt, max_expert / WARP_SIZE, -INFINITY);
            }
        } else {
            if constexpr (n_experts % WARP_SIZE == 0 && experts_per_thread > 1 &&
                          (experts_per_thread & (experts_per_thread - 1)) == 0) {



                topk_moe_lane_argmax<experts_per_thread>(wt, max_val, max_expert);
            } else {
#pragma unroll
            for (int i = 1; i < experts_per_thread; i++) {
                const int expert = threadIdx.x + i * warp_size;
                if ((n_experts % warp_size == 0 || expert < n_experts) && wt[i] > max_val) {
                    max_val    = wt[i];
                    max_expert = expert;
                }
            }
            }

#pragma unroll
            for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                if (val > max_val || (val == max_val && expert < max_expert)) {
                    max_val    = val;
                    max_expert = expert;
                }
            }

            if ((max_expert & (WARP_SIZE - 1)) == threadIdx.x) {
                topk_moe_set<experts_per_thread>(wt, max_expert / WARP_SIZE, -INFINITY);
            }
        }

        if ((k & (WARP_SIZE - 1)) == threadIdx.x) {


            if (k < WARP_SIZE) {
                output_weights[0] = max_val;
            } else {
                topk_moe_set<experts_per_thread>(output_weights, k / WARP_SIZE, max_val);
            }
        }

        if ((max_expert & (warp_size - 1)) == threadIdx.x) {
            ids[k] = max_expert;
            if (config.with_norm) {
                wt_sum += max_val;
            }
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum              = max(wt_sum, clamp_val);
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + threadIdx.x;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
// Give each channel an independent sigmoid, then select in one warp
// per row. All logits are read before any potentially aliasing outputs.
template<int unroll_rank>
static __global__ void nemo_router(const float * logits, float * weights, int32_t * ids,
        const float * bias, int rows, float clamp_val, float scale_val) {
    __shared__ float probs[3][512], scores[3][512];
    const int row = threadIdx.y;
    const int lane = threadIdx.x;
    const int col = 32*row + lane;
    ggml_cuda_pdl_sync();
    const float b = bias[col];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (r < rows) {
            const float p = 1.f / (1.f + expf(-logits[512*r + col]));
            const float wt = __isnanf(p) ? -FLT_MAX : p;
            probs[r][col] = wt;
            scores[r][col] = __isnanf(wt + b) ? -FLT_MAX : wt + b;
        }
    }
    __syncthreads();
    if (row >= rows) {
        return;
    }
    float local[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        local[i] = scores[row][32*i + lane];
    }
    float selected = 0.0f, sum = 0.0f;
    ggml_cuda_pdl_lc();
#pragma unroll unroll_rank
    for (int rank = 0; rank < 10; ++rank) {
        float val;
        int id;
        topk_moe_lane_argmax<16>(local, val, id);
        const float best = warp_reduce_max<32>(val);
        const unsigned mask = (unsigned) ggml_cuda_ballot(val == best);
        if ((mask & (mask - 1)) == 0) {
            id = ggml_cuda_shfl(id, __ffs(mask)-1, 32);
        } else {
            // The original argmax breaks ties by lower expert ID.
            id = val == best ? id : 512;
#pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                id = min(id, ggml_cuda_shfl_xor(id, j, 32));
            }
        }
        const float value = probs[row][id];
        if (lane == rank) {
            ids[row*512 + rank] = id;
            selected = value;
        }
        // The original lane owns the sum, irrespective of selection rank.
        if (lane == (id & 31)) {
            sum += value;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (id == 32*i + lane) {
                local[i] = -INFINITY;
            }
        }
    }
    sum = warp_reduce_sum<32>(sum);
    const float inv = 1.f / max(sum, clamp_val);
    if (lane < 10) {
        weights[row*10 + lane] = (selected * inv) * scale_val;
    }
}
#endif

// The single CTA reads every row before writing any output. The ggml
// allocator is allowed to reuse logits storage for IDs or probabilities.
// Retain the original softmax, including the per-lane order of addition.
template <int mode>
static __device__ __forceinline__ void swift_router10_body(const float * logits,
                                                           float *       weights,
                                                           int32_t *     ids,
                                                           float         clamp_val,
                                                           float         scale_val) {
    const int row  = threadIdx.y;
    const int lane = threadIdx.x;
    float     wt[8];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        wt[i] = logits[256 * row + 32 * i + lane];
    }
    __syncthreads();
    softmax_warp_inplace<8, false>(wt, 256, lane);
    int order[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
        order[i] = lane + 32 * i;
    }
    if constexpr (mode == 2) {
        // Odd-even transposition only exchanges adjacent out-of-order pairs.
        // Equal values therefore remain in ascending expert-ID order.
#pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
#pragma unroll
            for (int p = pass & 1; p < 7; p += 2) {
                float a = wt[p], b = wt[p + 1];
                int   ia = order[p], ib = order[p + 1];
                bool  take   = b > a;
                wt[p]        = take ? b : a;
                wt[p + 1]    = take ? a : b;
                order[p]     = take ? ib : ia;
                order[p + 1] = take ? ia : ib;
            }
        }
    }

    ggml_cuda_pdl_lc();
    float selected = 0.f;
    float sum      = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float local  = wt[0];
        int   expert = order[0];
        if constexpr (mode != 2) {
            topk_moe_lane_argmax<8>(wt, local, expert);
        }
        // The common case needs only one float shuffle per reduction
        // level. Only tied maxima require an independent ID reduction.
        const float        best       = warp_reduce_max<32>(local);
        bool               take       = local == best;
        const unsigned int candidates = (unsigned int) ggml_cuda_ballot(take);
        if ((candidates & (candidates - 1)) != 0) {
            int id = take ? expert : 256;
#pragma unroll
            for (int bit = 16; bit > 0; bit >>= 1) {
                id = min(id, ggml_cuda_shfl_xor(id, bit, 32));
            }
            take = expert == id;
        }
        if (lane == k) {
            selected = best;
        }
        // The original lane, not the output rank, owns the running sum.
        if (take) {
            ids[row * 256 + k] = expert;
            sum += best;
        }
        if constexpr (mode == 2) {
#pragma unroll
            for (int p = 0; p < 7; ++p) {
                wt[p]    = take ? wt[p + 1] : wt[p];
                order[p] = take ? order[p + 1] : order[p];
            }
            if (take) {
                wt[7] = -INFINITY;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (take && i == (expert >> 5)) {
                    wt[i] = -INFINITY;
                }
            }
        }
    }
    sum             = warp_reduce_sum<32>(sum);
    sum             = max(sum, clamp_val);
    const float inv = 1.f / sum;
    if (lane < 8) {
        weights[row * 8 + lane] = (selected * inv) * scale_val;
    }
}

template <int mode>
static __global__ void swift_router9(const float * logits,
                                     float *       weights,
                                     int32_t *     ids,
                                     float         clamp_val,
                                     float         scale_val) {
    swift_router10_body<mode>(logits, weights, ids, clamp_val, scale_val);
}

// CTA 0 sees all four router rows, as before. Other CTAs consume the
// disjoint FFN activation, each writing four complete Q8_1 blocks. Keep
// quantize.cu's SM70 rounding and scale-times-integer-sum in ds.y.
static __global__ void swift_route10(const float * logits,
                                     float *       weights,
                                     int32_t *     ids,
                                     float         clamp_val,
                                     const float * x,
                                     block_q8_1 *  xq) {
    if (blockIdx.x == 0) {
        swift_router10_body<2>(logits, weights, ids, clamp_val, 1.f);
        return;
    }
    const int    block = 4 * (blockIdx.x - 1) + threadIdx.y;
    const int    lane  = threadIdx.x;
    const float  xi    = x[32 * block + lane];
    const float  amax  = warp_reduce_max<QK8_1>(fabsf(xi));
    const float  d     = amax / 127.f;
    const int8_t q     = amax == 0.f ? 0 : roundf(xi / d);
    const int    sum   = warp_reduce_sum<QK8_1>((int) q);
    xq[block].qs[lane] = q;
    if (lane == 0) {
        xq[block].ds = make_half2(d, d * sum);
    }
}

void swift_route10_launch(ggml_backend_cuda_context & ctx,
                          const float *               logits,
                          float *                     weights,
                          int32_t *                   ids,
                          float                       clamp_val,
                          const float *               x,
                          block_q8_1 *                xq);

void swift_route10_launch(ggml_backend_cuda_context & ctx,
                          const float *               logits,
                          float *                     weights,
                          int32_t *                   ids,
                          float                       clamp_val,
                          const float *               x,
                          block_q8_1 *                xq) {
    const ggml_cuda_kernel_launch_params lp(dim3(65), dim3(32, 4), 0, ctx.stream());
    ggml_cuda_kernel_launch(swift_route10, lp, logits, weights, ids, clamp_val, x, xq);
}

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config,
                                 const ggml_cuda_topk_moe_quant & quant) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block + quant.n_blocks, 1, 1);
    dim3         block_dims(warp_size, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if constexpr (has_bias) {
        static const bool nano = [] {
            const char * flag = std::getenv("THUNDER_NEMO_ROUTER");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (nano && (cc == GGML_CUDA_CC_VOLTA || cc == GGML_CUDA_CC_AMPERE_GA10X) && warp_size == 32 &&
                n_expert == 512 && n_expert_used == 10 && n_rows >= 1 && n_rows <= 3 && !quant.n_blocks &&
                config.use_sigmoid && config.with_norm && !config.delayed_softmax &&
                !config.use_sqrt_softplus && !config.n_groups) {
            const ggml_cuda_kernel_launch_params params(dim3(1), dim3(32, 16), 0, stream);
            // The single-warp selection shares the instruction cache
            // with the preceding projections in a full decode graph.
            static const bool compact = [] {
                const char * flag = std::getenv("THUNDER_NEMO_ROUTER_LOOP");
                return flag && std::strcmp(flag, "1") == 0;
            }();
            if (compact && cc == GGML_CUDA_CC_VOLTA) {
                ggml_cuda_kernel_launch(nemo_router<1>, params, logits, weights, ids, bias, n_rows, clamp_val, scale_val);
                static const bool notice = [] {
                    GGML_LOG_INFO("NemoChonk: compact router loop on SM70\n");
                    return true;
                }();
                GGML_UNUSED(notice);
            } else {
                ggml_cuda_kernel_launch(nemo_router<10>, params, logits, weights, ids, bias, n_rows, clamp_val, scale_val);
            }
            static const bool logged = [] {
                GGML_LOG_INFO("NemoChonk: parallel 512-expert sigmoid router\n");
                return true;
            }();
            GGML_UNUSED(logged);
            return;
        }
    }
#endif

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        case 256:
            if constexpr (!has_bias) {
                static const bool enabled = []() {
                    const char * f = swift_cuda_setting("THUNDER_SWIFT_TOP6", "1");
                    return f && !strcmp(f, "1");
                }();
                if (enabled && n_expert_used == 8 && n_rows <= 4 && quant.n_blocks == 0 && !config.n_groups &&
                    ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA) {
                    static const int mode9 = []() {
                        const char * f = swift_cuda_v2_setting("THUNDER_SWIFT_ROUTER9", "2");
                        return f && f[0] >= '1' && f[0] <= '2' && !f[1] ? int(f[0] - '0') : 0;
                    }();
                    if (mode9 && n_rows >= 1 && warp_size == 32 && !config.use_sigmoid && !config.use_sqrt_softplus &&
                        config.with_norm && !config.delayed_softmax) {
                        const ggml_cuda_kernel_launch_params lp(dim3(1), dim3(32, n_rows), 0, stream);
                        const auto                           kernel = mode9 == 2 ? swift_router9<2> : swift_router9<1>;
                        ggml_cuda_kernel_launch(kernel, lp, logits, weights, ids, clamp_val, scale_val);
                        static const bool notice9 = []() {
                            GGML_LOG_WARN("Swift router9: SM70 softmax 8/256 mode %d\n", mode9);
                            return true;
                        }();
                        GGML_UNUSED(notice9);
                        break;
                    }
                    ggml_cuda_kernel_launch(topk_moe_cuda<256, false, true>, launch_params, logits, weights, ids, bias,
                                            n_rows, n_expert_used, clamp_val, scale_val, config, quant);
                    static const bool once = []() {
                        GGML_LOG_WARN("Swift top6: 8/256\n");
                        return true;
                    }();
                    GGML_UNUSED(once);
                    break;
                }
            }
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config, quant);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             clamp,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args,
                           const ggml_cuda_topk_moe_quant * quant) {
    const ggml_cuda_topk_moe_quant no_quant = {};
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    const bool with_norm = clamp != nullptr;

    float clamp_val = -INFINITY;
    if (clamp) {
        clamp_val = ggml_get_op_params_f32(clamp, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config, quant != nullptr ? *quant : no_quant);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config, quant != nullptr ? *quant : no_quant);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}
