#pragma once

// One lane owns one channel in every column. Read the three retained
// columns before modifying the in-place history, including on rollback.
template<int tokens>
static __global__ void nemo_replay_conv(
        float * history, const int32_t * keep, const float * q, const float * k, const float * v,
        const float4 * filter, float * out) {
    constexpr int width = 16896;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 w = filter[c];
    float x[3 + tokens];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        x[j] = history[keep[j]*width + c];
    }
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
        x[t + 3] = c < 3072 ? q[t*3072 + c] :
                   c < 12288 ? k[t*9216 + c - 3072] : v[t*4608 + c - 12288];
    }
#pragma unroll
    for (int j = 0; j < 3 + tokens; ++j) {
        history[j*width + c] = x[j];
    }
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
        float sum = 0.0f;
        sum += x[t]   * w.x;
        sum += x[t+1] * w.y;
        sum += x[t+2] * w.z;
        sum += x[t+3] * w.w;
        out[t*width + c] = ggml_cuda_op_silu_single(sum + 0.0f);
    }
}

// Match the single-slot replay graph in build_conv_state_replay. Nodes 6
// and 7 only describe the external history destination. The copy and the
// mixed activations are the two observable writes.
static bool ggml_cuda_try_nemo_conv(ggml_backend_cuda_context & ctx, ggml_cgraph * g, int i) {
    static const bool enabled = [] {
        const char * flag = std::getenv("THUNDER_NEMO_CONV");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    constexpr int width = 16896;
    auto ** n = g->nodes + i;
    const auto cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!enabled || n[0]->ne[0] != width || n[0]->ne[1] != 3 ||
            (cc != GGML_CUDA_CC_VOLTA && cc != GGML_CUDA_CC_AMPERE_GA10X) ||
            !ggml_can_fuse_subgraph(g, i, { GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_CONCAT, GGML_OP_RESHAPE,
                GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
                GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY }, { i+6, i+7, i+8, i+12 }) ||
            !ggml_check_edges(g, i, { {2,0,1}, {3,0,2}, {4,0,0}, {4,1,3}, {5,0,4}, {7,0,6}, {8,0,5},
                {8,1,7}, {9,0,4}, {10,0,9}, {11,0,10}, {12,0,11} })) {
        return false;
    }

    auto * history = n[0]->src[0];
    const auto * keep = n[0]->src[1];
    const auto * q = n[1]->src[0], * k = n[1]->src[1], * v = n[2]->src[1];
    const auto * w = n[11]->src[1];
    const int64_t t = n[2]->ne[1];
    if ((t != 2 && t != 3) || ggml_get_op_params_i32(n[1], 0) != 0 ||
            ggml_get_op_params_i32(n[2], 0) != 0 || ggml_get_op_params_i32(n[4], 0) != 1 ||
            ggml_get_unary_op(n[12]) != GGML_UNARY_OP_SILU || n[11]->src[2] ||
            !keep || !keep->data || keep->type != GGML_TYPE_I32 || !ggml_is_vector(keep) ||
            keep->ne[0] != 3 || keep->nb[0] != sizeof(int32_t) || uintptr_t(keep->data) % alignof(int32_t)) {
        return false;
    }
    const auto dense = [](const ggml_tensor * a, int64_t cols, int64_t rows) {
        return a && a->type == GGML_TYPE_F32 && a->data && !((uintptr_t) a->data % alignof(float)) &&
               a->ne[0] == cols && a->ne[1] == rows && ggml_is_matrix(a) && ggml_is_contiguous(a);
    };
    if (!dense(history, width, 6) || !dense(n[0], width, 3) || !dense(q, 3072, t) ||
            !dense(k, 9216, t) || !dense(v, 4608, t) || !dense(n[1], 12288, t) ||
            !dense(n[2], width, t) || !dense(n[3], width, t) || n[3]->data != n[2]->data ||
            !dense(n[4], width, 3+t) || !dense(n[5], width, 3+t) || n[5]->data != n[4]->data ||
            !n[6]->src[0] || !ggml_cuda_tensor_ready_before(g, n[6]->src[0], i) ||
            !dense(n[6], width, 6) || n[6]->data != history->data || !dense(n[7], width, 3+t) ||
            n[7]->data != history->data || !dense(n[8], width, 3+t) || n[8]->data != history->data ||
            n[9]->data != n[4]->data || n[9]->nb[0] != width*sizeof(float) || n[9]->nb[1] != sizeof(float) ||
            !dense(n[10], 3+t, width) || !dense(w, 4, width) || uintptr_t(w->data) % alignof(float4) ||
            !dense(n[11], width, t) || !dense(n[12], width, t) || ggml_cuda_cpy_ranges_overlap(n[12], history)) {
        return false;
    }
    for (const auto * src : { q, k, v, w, keep }) {
        if (!ggml_cuda_tensor_ready_before(g, src, i) || ggml_cuda_cpy_ranges_overlap(history, src) ||
                ggml_cuda_cpy_ranges_overlap(n[12], src)) {
            return false;
        }
    }

    const auto launch = [&](auto kernel) {
        kernel<<<width/128, 128, 0, ctx.stream()>>>((float *) history->data, (const int32_t *) keep->data,
                (const float *) q->data, (const float *) k->data, (const float *) v->data,
                (const float4 *) w->data, (float *) n[12]->data);
    };
    if (t == 3) {
        launch(nemo_replay_conv<3>);
    } else {
        launch(nemo_replay_conv<2>);
    }
    CUDA_CHECK(cudaGetLastError());
    static const bool logged = [] {
        GGML_LOG_INFO("NemoChonk: combined replay history, QKV and convolution with SiLU\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return true;
}
