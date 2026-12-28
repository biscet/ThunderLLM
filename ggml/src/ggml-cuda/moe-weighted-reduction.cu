#include "moe-weighted-reduction.cuh"

#include "ggml-cuda-expert.cuh"






static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used,
                                                  const int32_t * __restrict__ ids,
                                                  const int     ids_stride,
                                                  const ggml_cuda_expert_lut lut) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;


    const bool first_local = ids == nullptr || ggml_cuda_expert_local(lut, ids[token*ids_stride]) >= 0;
    const float first_val  = first_local ? experts[first_row * n_embd + col] : 0.0f;
    float          sum         = (first_val * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const bool    local = ids == nullptr || ggml_cuda_expert_local(lut, ids[token*ids_stride + expert]) >= 0;
        const float   val   = local ? experts[row * n_embd + col] : 0.0f;
        sum += (val * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;
}

// One warp per 32 columns gives Nano 24 CTAs per token. Read all
// ten routes independently, then accumulate in the original FP32 order.
static __global__ void nemo_reduce10(const float * __restrict__ experts,
                                     const float * __restrict__ weights,
                                     float * __restrict__ dst) {
    const int token = blockIdx.y;
    const int col = 32*blockIdx.x + threadIdx.x;
    float x[10], w[10];
#pragma unroll
    for (int j = 0; j < 10; ++j) {
        const int row = 10*token + j;
        x[j] = experts[768*row + col];
        w[j] = weights[row];
    }
    // Pin the first rounded product before the unrolled multiply-adds.
    // The dynamic baseline loop contracts only routes 1 through 9.
    float sum = __fmul_rn(x[0], w[0]);
#pragma unroll
    for (int j = 1; j < 10; ++j) {
        sum = __fmaf_rn(x[j], w[j], sum);
    }
    dst[768*token + col] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          const int32_t * ids,
                                          int             ids_stride,
                                          const ggml_cuda_expert_lut & lut,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used, ids, ids_stride, lut);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst,
                                         const ggml_tensor *         mm_id) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();



    const int32_t * ids          = nullptr;
    int             ids_stride   = 0;
    ggml_cuda_expert_lut lut{};
    if (mm_id != nullptr && ggml_mul_mat_id_is_expert_parallel(mm_id)) {
        const ggml_tensor * ids_t = mm_id->src[2];
        GGML_ASSERT(experts->ne[3] == 1 && ids_t->ne[3] == 1 && "the ids are indexed by the token of the batch");
        ids        = (const int32_t *) ids_t->data;
        ids_stride = ids_t->nb[1] / (int64_t) sizeof(int32_t);
        lut        = ggml_cuda_mul_mat_id_lut(ctx, mm_id);
    }

    static const bool nano = [] {
        const char * flag = std::getenv("THUNDER_NEMO_REDUCE");
        return flag && flag[0] == '1' && !flag[1];
    }();
    if (nano && n_embd == 768 && n_expert_used == 10 && n_tokens >= 1 && n_tokens <= 3 && !ids && !expert_scale) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        const auto disjoint = [dst](const ggml_tensor * src) {
            return uintptr_t(dst->data) + ggml_nbytes(dst) <= uintptr_t(src->data) ||
                   uintptr_t(src->data) + ggml_nbytes(src) <= uintptr_t(dst->data);
        };
        if ((cc == GGML_CUDA_CC_VOLTA || cc == GGML_CUDA_CC_AMPERE_GA10X) && disjoint(experts) && disjoint(weights)) {
            nemo_reduce10<<<dim3(24, n_tokens), 32, 0, stream>>>(
                    (const float *) experts->data, (const float *) weights->data, (float *) dst->data);
            CUDA_CHECK(cudaGetLastError());
            static const bool logged = [] {
                GGML_LOG_INFO("NemoChonk: ten-expert weighted reduction at width 768\n");
                return true;
            }();
            GGML_UNUSED(logged);
            return;
        }
    }

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used,
                                  ids, ids_stride, lut, stream);
    CUDA_CHECK(cudaGetLastError());
}
