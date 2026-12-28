#pragma once

// Each lane reads four triples using three contiguous 16-byte loads.
// The 24 warp sums are reduced in the same order as rms_norm_f32, with
// zero contributions from lanes 24..31 in the final warp reduction.
static __global__ void nemo_read_norm(const float * streams, const float * read,
                                      const float * weight, float * dst, half * packed, float eps) {
    constexpr int width = 3072;
    constexpr int threads = width / 4;
    __shared__ float sums[threads / 32];
    const int idx = threads * blockIdx.x + threadIdx.x;
    const auto * triple = (const float4 *) streams + 3*idx;
    const float4 a = triple[0];
    const float4 b = triple[1];
    const float4 c = triple[2];
    const float v[12] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w };
    const float4 w = ((const float4 *) weight)[threadIdx.x];
    float x[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            x[j] += read[k] * v[3*j + k];
        }
    }
    const float sq = x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3];
    const float sum = block_reduce<block_reduce_method::SUM, threads>(sq, sums);
    const float scale = rsqrtf(sum / width + eps);
    const float4 y = make_float4((scale*x[0])*w.x, (scale*x[1])*w.y, (scale*x[2])*w.z, (scale*x[3])*w.w);
    ((float4 *) dst)[idx] = y;
    if (packed) {
        ((half2 *) packed)[2*idx]     = __floats2half2_rn(y.x, y.y);
        ((half2 *) packed)[2*idx + 1] = __floats2half2_rn(y.z, y.w);
    }
}

// One warp per head, one block per (head, token). Read only the live half
// of the last GDN update. The 64-element norm uses 16 active float4 lanes.
static __global__ void nemo_gate_norm(const float * value, const float * gate,
                                      const float * weight, float * dst, half * packed, float eps,
                                      int64_t head_stride, int64_t token_stride) {
    const int col = threadIdx.x * 4;
    const int i = blockIdx.x * 64 + col;
    const int row = blockIdx.y * 1536 + i;
    const int64_t off = blockIdx.x * head_stride + blockIdx.y * token_stride + col;
    float x[4] = {};
    if (col < 64) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = ggml_cuda_op_silu_single(gate[row + j]) * value[off + j];
        }
    }
    const float sq = x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3];
    const float sum = block_reduce<block_reduce_method::SUM, 32>(sq, (float *) nullptr);
    if (col < 64) {
        const float scale = rsqrtf(sum / 64 + eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float y = (scale * x[j]) * weight[i + j];
            dst[row + j] = y;
            if (packed) {
                packed[row + j] = __float2half_rn(y);
            }
        }
    }
}

// Each GDP token has 24 query heads followed by three sets of 24 keys.
// Keep the float4 products, one-warp reduction and two multiplications
// of rms_norm_f32<float, 32, 1, true, false, false, true>.
static __device__ __forceinline__ float4 nemo_qk_row(float4 v, float eps, float factor) {
    float tmp = 0.0f;
    tmp += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    tmp = block_reduce<block_reduce_method::SUM, 32>(tmp, (float *) nullptr);
    const float scale = rsqrtf(tmp / 128.f + eps);
    float4 r = make_float4(scale*v.x, scale*v.y, scale*v.z, scale*v.w);
    r.x *= factor;
    r.y *= factor;
    r.z *= factor;
    r.w *= factor;
    return r;
}

static __global__ void nemo_qk_norm(const float4 * x, float4 * q, float4 * k, float eps, float factor) {
    const int row = blockIdx.x;
    const int token = blockIdx.y;
    const int lane = threadIdx.x;
    const float4 v = x[token*(16896/4) + row*32 + lane];
    const float4 r = nemo_qk_row(v, eps, factor);
    if (row < 24) {
        q[(token*24 + row)*32 + lane] = r;
    } else {
        k[(token*72 + row - 24)*32 + lane] = r;
    }
}

// The first 96 warps normalize Q/K and pack V in parallel. Three
// additional warps write sigmoid(beta) and the padded decay, one warp
// per update. Each destination element has a single writer.
struct nemo_qk_pack_args {
    const float * beta, * alpha, * dt, * a;
    float * beta_out, * g;
    float4 * v;
};

static __global__ void nemo_qk_pack(const float4 * x, float4 * q, float4 * k, float eps, float factor,
                                    nemo_qk_pack_args p) {
    const int row = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    if (row >= 96) {
        if (lane < 24) {
            const int pos = 72*t + 24*(row-96) + lane;
            p.beta_out[pos] = ggml_cuda_op_sigmoid_single(p.beta[pos]);
            float gate = 0.0f;
            if (row == 96) {
                const float z = p.alpha[24*t + lane] + p.dt[lane];
                gate = (z > 20.0f ? z : log1pf(expf(z))) * p.a[lane];
            }
            p.g[pos] = gate;
        }
        return;
    }

    const float4 * src = x + t*(16896/4);
    const float4 r = nemo_qk_row(src[row*32 + lane], eps, factor);
    const int out = (t*72 + row)*32 + lane;
    if (row < 24) {
        q[out + 48*32] = r;
    } else {
        k[out - 24*32] = r;
    }
    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    if (row < 48) {
        q[out] = zero;
    }
    if (row < 72) {
        p.v[out] = lane < 16 ? src[12288/4 + row*16 + lane] : zero;
    }
}

// After a verified Q/K pair, require Nano's exact decay, reshape,
// sigmoid and three pads. Clamped decay uses the ordinary kernels.
static bool nemo_try_qk_pack(ggml_backend_cuda_context & ctx, ggml_cgraph * g, int i, int j,
                              const ggml_tensor * x, float eps, float factor) {
    static const bool enabled = [] {
        const char * flag = std::getenv("THUNDER_NEMO_QK_PACK");
        const char * pad = std::getenv("THUNDER_NEMO_PAD");
        return flag && !std::strcmp(flag, "1") && pad && !std::strcmp(pad, "1");
    }();
    const int start = j + 2;
    if (!enabled || ggml_node_get_use_count(g, i+1) != 1 || (g->nodes[i+1]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_can_fuse_subgraph(g, start, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE,
                    GGML_OP_UNARY, GGML_OP_PAD, GGML_OP_PAD, GGML_OP_PAD },
                    { start+4, start+5, start+6, start+7 })) {
        return false;
    }
    auto ** n = g->nodes + start;
    ggml_cuda_gdn_gating_match m;
    if (!ggml_cuda_match_gdn_gating(g, start, m) || m.gate_out != n[2] || m.beta_out != n[4] ||
            n[3]->src[0] != n[2] || n[3]->data != n[2]->data || n[5]->src[0] != n[3] ||
            n[6]->src[0] != g->nodes[i+1]) {
        return false;
    }
    const int t = int(x->ne[1]);
    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    const auto valid = [buft](const ggml_tensor * a) {
        return a && a->type == GGML_TYPE_F32 && a->buffer && a->buffer->buft == buft &&
               a->data && uintptr_t(a->data)%sizeof(float) == 0;
    };
    const auto dense = [&](const ggml_tensor * a, int c, int r, int z = 1, int w = 1) {
        return valid(a) && a->ne[0] == c && a->ne[1] == r && a->ne[2] == z && a->ne[3] == w && ggml_is_contiguous(a);
    };
    const auto pad = [](const ggml_tensor * a, int pos, int amount) {
        for (int p = 0; p < 9; ++p) {
            if (ggml_get_op_params_i32(a, p) != (p == pos ? amount : 0)) return false;
        }
        return true;
    };
    const auto * v = n[7]->src[0];
    if (!dense(m.alpha_in, 24, t) || !dense(m.beta_in, 72, t) || !dense(m.dt, 24, 1) || !dense(m.a, 24, 1) ||
            !dense(n[2], 24, t) || !dense(n[3], 24, 1, t) || !dense(n[4], 72, t) || !dense(n[5], 24, 3, t) ||
            !dense(n[6], 128, 24, 3, t) || !dense(n[7], 128, 24, 3, t) ||
            !ggml_cuda_is_aligned(n[6], 16) || !ggml_cuda_is_aligned(n[7], 16) ||
            !pad(n[5], 3, 2) || !pad(n[6], 4, 2) || !pad(n[7], 1, 64) ||
            !valid(v) || v->op != GGML_OP_VIEW || v->src[0] != x || v->data != (const float *) x->data + 12288 ||
            v->ne[0] != 64 || v->ne[1] != 24 || v->ne[2] != 3 || v->ne[3] != t ||
            !ggml_is_contiguous_to_3(v) || v->nb[3] != 16896*sizeof(float)) {
        return false;
    }
    // The sigmoid may overwrite its own input at exactly the same index.
    const ggml_tensor * out[] = { g->nodes[j+1], n[4], n[5], n[6], n[7] };
    for (const auto * dst : out) {
        for (const auto * src : { x, m.alpha_in, m.beta_in, m.dt, m.a }) {
            if (dst == m.beta_out && src == m.beta_in && dst->data == src->data) continue;
            if (ggml_cuda_cpy_ranges_overlap(dst, src)) return false;
        }
        for (const auto * other : out) {
            if (other != dst && ggml_cuda_cpy_ranges_overlap(dst, other)) return false;
        }
    }

    const nemo_qk_pack_args args{ (const float *) m.beta_in->data, (const float *) m.alpha_in->data,
        (const float *) m.dt->data, (const float *) m.a->data, (float *) n[4]->data, (float *) n[5]->data,
        (float4 *) n[7]->data };
    nemo_qk_pack<<<dim3(99, t), 32, 0, ctx.stream()>>>(
            (const float4 *) x->data, (float4 *) n[6]->data, (float4 *) g->nodes[j+1]->data, eps, factor, args);
    CUDA_CHECK(cudaGetLastError());
    static const bool logged = [] {
        GGML_LOG_INFO("NemoChonk: combined GDP Q/K normalization, gates and padding\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return true;
}

// The first RMS_NORM + SCALE already passed the ordinary CUDA matcher.
// Allow only the key view between it and the second pair.
static int ggml_cuda_try_nemo_qk(ggml_backend_cuda_context & ctx, ggml_cgraph * g, int i) {
    static const bool enabled = [] {
        const char * flag = std::getenv("THUNDER_NEMO_QKNORM");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    const auto * rq = g->nodes[i];
    if (!enabled || rq->ne[0] != 128 || rq->ne[1] != 24 || rq->ne[2] != 1 ||
            rq->ne[3] < 1 || rq->ne[3] > 3 || i + 3 >= g->n_nodes ||
            !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int j = i + 2 + (g->nodes[i + 2]->op == GGML_OP_VIEW);
    if ((cc != GGML_CUDA_CC_VOLTA && cc != GGML_CUDA_CC_AMPERE_GA10X) || j + 1 >= g->n_nodes ||
            g->nodes[j]->op != GGML_OP_RMS_NORM || g->nodes[j + 1]->op != GGML_OP_SCALE) {
        return 0;
    }
    const auto * rk = g->nodes[j];
    const auto * q = g->nodes[i + 1], * k = g->nodes[j + 1];
    const auto * vq = rq->src[0], * vk = rk->src[0];
    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    const auto valid = [buft](const ggml_tensor * a) {
        return a && a->type == GGML_TYPE_F32 && a->buffer && a->buffer->buft == buft &&
               a->data && ggml_cuda_is_aligned(a, 16);
    };
    if (!valid(vq) || !valid(vk) || vq->op != GGML_OP_VIEW || vk->op != GGML_OP_VIEW ||
            (j != i + 2 && g->nodes[i + 2] != vk) || q->src[0] != rq || k->src[0] != rk ||
            !valid(rq) || !valid(rk) || !ggml_cuda_can_fuse(g, j, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        return 0;
    }
    const auto * x = vq->src[0];
    const int t = int(rq->ne[3]);
    if (!valid(x) || !ggml_is_matrix(x) || !ggml_is_contiguous(x) || x->ne[0] != 16896 || x->ne[1] != t ||
            vk->src[0] != x || vq->data != x->data || vk->data != (const float *) x->data + 3072) {
        return 0;
    }
    for (const auto * v : { vq, vk }) {
        const auto * dst = v == vq ? q : k;
        if (v->ne[0] != 128 || v->ne[1] != 24 || v->ne[2] != (v == vq ? 1 : 3) || v->ne[3] != t ||
                v->nb[0] != sizeof(float) || v->nb[1] != 128*sizeof(float) || v->nb[2] != 3072*sizeof(float) ||
                v->nb[3] != 16896*sizeof(float) || !valid(dst) || !ggml_are_same_shape(v, dst) ||
                !ggml_is_contiguous(dst) || ggml_cuda_cpy_ranges_overlap(dst, x)) {
            return 0;
        }
    }
    const float eps = ggml_get_op_params_f32(rq, 0);
    const float factor = ggml_get_op_params_f32(q, 0);
    if (!(eps > 0) || eps != ggml_get_op_params_f32(rk, 0) || !(factor > 0) ||
            factor != ggml_get_op_params_f32(k, 0) || ggml_cuda_cpy_ranges_overlap(q, k)) {
        return 0;
    }

    if (nemo_try_qk_pack(ctx, g, i, j, x, eps, factor)) {
        return j + 9 - i;
    }
    nemo_qk_norm<<<dim3(96, t), 32, 0, ctx.stream()>>>(
            (const float4 *) x->data, (float4 *) q->data, (float4 *) k->data, eps, factor);
    CUDA_CHECK(cudaGetLastError());
    static const bool logged = [] {
        GGML_LOG_INFO("NemoChonk: combined GDP query and key normalization\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return j + 1 - i;
}

// A matched Q8 projection normally converts its input to half in a
// separate kernel. Write that copy alongside F32 for the other consumers.
template<class Emit>
static int nemo_with_projection(ggml_backend_cuda_context & ctx, ggml_cgraph * g, int out, Emit emit) {
    const ggml_tensor * weights[4];
    ggml_tensor * dst[4];
    int j = -1;
    auto * x = g->nodes[out];
    const int count = ggml_cuda_match_hc_pre_mm(g, out, weights, dst, j);
    const int outputs[] = { j, j+1, j+2, j+3 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
    if (count < 1 || j != out + 1 || !ggml_can_fuse_subgraph(g, j, count, ops, outputs, count)) {
        emit(nullptr);
        return 0;
    }
    ggml_cuda_pool_alloc<half> packed(ctx.pool(), ggml_nelements(x));
    emit(packed.get());
    const bool ok = count == 1
        ? ggml_cuda_q8_skinny_mul_mat(ctx, weights[0], x, dst[0], packed.get())
        : ggml_cuda_q8_skinny_mul_mat_multi(ctx, weights, dst, count, x, packed.get());
    GGML_ASSERT(ok);
    static const bool logged = [] {
        GGML_LOG_INFO("NemoChonk: direct FP16 input for Q8 projection\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return count;
}

static int ggml_cuda_try_nemo_norm(ggml_backend_cuda_context & ctx, ggml_cgraph * g, int i) {
    auto ** n = g->nodes + i;
    const bool read = n[0]->op == GGML_OP_MUL_MAT && n[0]->src[0]->ne[0] == 3 && n[0]->ne[0] == 1;
    const bool gate = n[0]->op == GGML_OP_CONT && n[0]->ne[0] == 1536;
    if (!read && !gate) {
        return 0;
    }
    static const bool enabled = [] {
        const char * flag = std::getenv("THUNDER_NEMO_NORM");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    if (!enabled || !ctx.stream_context().concurrent_events.empty() ||
            (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VOLTA &&
             ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_AMPERE_GA10X)) {
        return 0;
    }
    auto dense = [](const ggml_tensor * t, int cols, int rows) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == cols && t->ne[1] == rows &&
                ggml_is_matrix(t) && ggml_is_contiguous(t);
    };
    if (read) {
        const int out = i + 3;
        if (!ggml_can_fuse_subgraph(g, i, { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL }, { out }) ||
                !ggml_check_edges(g, i, { {1, 0, 0}, {2, 0, 1}, {3, 0, 2} }) ||
                !ggml_cuda_tensor_ready_before(g, n[3]->src[1], i) ||
                !ggml_cuda_check_fusion_memory_ranges(g, i, 4, &out, 1)) {
            return 0;
        }
        const int64_t t = n[3]->ne[1];
        if (t < 1 || t > 3 || !dense(n[0]->src[0], 3, 1) || !dense(n[0]->src[1], 3, 3072*t) ||
                !dense(n[1], 3072, t) || !dense(n[3]->src[1], 3072, 1) || !dense(n[3], 3072, t) ||
                // A 12-byte triple need not be aligned individually. Four consecutive triples span 48 bytes.
                uintptr_t(n[0]->src[1]->data) % alignof(float4) || !ggml_cuda_is_aligned(n[3]->src[1], 16) ||
                !ggml_cuda_is_aligned(n[3], 16)) {
            return 0;
        }
        float eps;
        memcpy(&eps, n[2]->op_params, sizeof(eps));
        const int extra = nemo_with_projection(ctx, g, out, [&](half * packed) {
            nemo_read_norm<<<t, 3072/4, 0, ctx.stream()>>>((const float *) n[0]->src[1]->data,
                (const float *) n[0]->src[0]->data, (const float *) n[3]->src[1]->data,
                (float *) n[3]->data, packed, eps);
            CUDA_CHECK(cudaGetLastError());
        });
        static const bool logged = [] {
            GGML_LOG_INFO("NemoChonk: combined residual read and normalization\n");
            return true;
        }();
        GGML_UNUSED(logged);
        return 3 + extra;
    }

    const int out = i + 6;
    if (!ggml_can_fuse_subgraph(g, i, { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE,
            GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL }, { out }) ||
            ggml_get_unary_op(n[1]) != GGML_UNARY_OP_SILU ||
            !ggml_check_edges(g, i, { {2, 0, 0}, {2, 1, 1}, {3, 0, 2}, {4, 0, 3}, {5, 0, 4}, {6, 0, 5} }) ||
            !ggml_cuda_tensor_ready_before(g, n[1]->src[0], i) ||
            !ggml_cuda_tensor_ready_before(g, n[6]->src[1], i) ||
            !ggml_cuda_check_fusion_memory_ranges(g, i, 7, &out, 1)) {
        return 0;
    }
    const auto * v = n[0]->src[0];
    const int64_t t = n[0]->ne[1];
    if (t < 1 || t > 3 || v->type != GGML_TYPE_F32 || v->ne[0] != 64 || v->ne[1] != 24 ||
            v->ne[2] != t || v->ne[3] != 1 || v->nb[0] != sizeof(float) ||
            v->nb[1] % sizeof(float) || v->nb[2] % sizeof(float) ||
            !dense(n[0], 1536, t) || !dense(n[1]->src[0], 1536, t) ||
            n[3]->ne[0] != 64 || !ggml_is_contiguous(n[3]) || !ggml_cuda_is_aligned(n[3], 16) ||
            !ggml_cuda_is_aligned(n[4], 16) || !dense(n[5], 1536, t) ||
            !dense(n[6]->src[1], 1536, 1) || !dense(n[6], 1536, t)) {
        return 0;
    }
    float eps;
    memcpy(&eps, n[4]->op_params, sizeof(eps));
    const int extra = nemo_with_projection(ctx, g, out, [&](half * packed) {
        nemo_gate_norm<<<dim3(24, t), 32, 0, ctx.stream()>>>((const float *) v->data,
            (const float *) n[1]->src[0]->data, (const float *) n[6]->src[1]->data,
            (float *) n[6]->data, packed, eps, v->nb[1]/sizeof(float), v->nb[2]/sizeof(float));
        CUDA_CHECK(cudaGetLastError());
    });
    static const bool logged = [] {
        GGML_LOG_INFO("NemoChonk: combined GDN gate and normalization\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return 6 + extra;
}

#ifdef GGML_SWIFT_CUDA
// One row per block. Preserve the four-warp Q8_0 MMVQ reduction,
// including the order of the three contributions in each thread.
template<int tokens>
static __device__ __forceinline__ void nemo_q8_row(const block_q8_0 * w, const block_q8_1 * x,
                                                    float * dst, int row, int rows) {
    constexpr int blocks = 3072/QK8_0;
    static_assert(blocks == 96 && VDR_Q8_0_Q8_1_MMVQ == 2, "unexpected Q8 layout");
    const int tid = threadIdx.x;
    float sum[tokens] = {};
#pragma unroll
    for (int b = 0; b < 3; ++b) {
        const int col = tid/4 + b*32;
#pragma unroll
        for (int t = 0; t < tokens; ++t) {
            sum[t] += vec_dot_q8_0_q8_1(w, x + t*blocks + col, row*blocks + col, 2*(tid%4));
        }
    }
    __shared__ float partial[tokens][96];
    if (tid >= 32) {
#pragma unroll
        for (int t = 0; t < tokens; ++t) {
            partial[t][tid-32] = sum[t];
        }
    }
    __syncthreads();
    if (tid < 32) {
#pragma unroll
        for (int t = 0; t < tokens; ++t) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                sum[t] += partial[t][j*32 + tid];
            }
            const float val = warp_reduce_sum<32>(sum[t]);
            if (tid == 0) {
                dst[t*rows + row] = val;
            }
        }
    }
}

template<int tokens>
static __global__ void nemo_gate_pair(const block_q8_0 * beta, const block_q8_0 * alpha,
                                     const block_q8_1 * x, float * dst_beta, float * dst_alpha) {
    const bool first = blockIdx.x < 72;
    nemo_q8_row<tokens>(first ? beta : alpha, x, first ? dst_beta : dst_alpha,
                        first ? blockIdx.x : blockIdx.x - 72, first ? 72 : 24);
}

struct nemo_q8_group_args {
    const block_q8_0 * w[4];
    float * dst[4];
};

static __global__ void nemo_group4(nemo_q8_group_args p, const block_q8_1 * x) {
    const int r = blockIdx.x;
    const int j = r < 3072 ? 0 : r < 12288 ? 1 : r < 16896 ? 2 : 3;
    const int first = j == 0 ? 0 : j == 1 ? 3072 : j == 2 ? 12288 : 16896;
    const int rows = j == 0 ? 3072 : j == 1 ? 9216 : j == 2 ? 4608 : 1536;
    // Dynamic indexing here makes nvcc copy both pointer arrays to each thread's stack.
    const auto * w = j == 0 ? p.w[0] : j == 1 ? p.w[1] : j == 2 ? p.w[2] : p.w[3];
    float * dst = j == 0 ? p.dst[0] : j == 1 ? p.dst[1] : j == 2 ? p.dst[2] : p.dst[3];
    nemo_q8_row<3>(w, x, dst, r - first, rows);
}

static bool ggml_cuda_try_nemo_gates(ggml_backend_cuda_context & ctx, ggml_cgraph * g, int i) {
    static const bool enabled = [] {
        const char * flag = std::getenv("THUNDER_NEMO_GATES");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!enabled || g->nodes[i]->ne[0] != 72 ||
            (cc != GGML_CUDA_CC_VOLTA && cc != GGML_CUDA_CC_AMPERE_GA10X) ||
            !ctx.stream_context().concurrent_events.empty() ||
            !ggml_can_fuse_subgraph(g, i, { GGML_OP_MUL_MAT, GGML_OP_VIEW, GGML_OP_MUL_MAT }, { i, i+1, i+2 })) {
        return false;
    }
    const auto * view = g->nodes[i+1];
    if (!view->src[0] || !ggml_cuda_tensor_ready_before(g, view->src[0], i) ||
            view->ne[0] != 64 || view->ne[1] != 24 || view->ne[2] != 3 || view->ne[3] != g->nodes[i]->ne[1]) {
        return false;
    }
    ggml_tensor * n[] = { g->nodes[i], g->nodes[i+2] };
    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    const auto dense = [buft](const ggml_tensor * a, ggml_type type, int64_t cols, int64_t rows) {
        return a && a->type == type && a->ne[0] == cols && a->ne[1] == rows && ggml_is_matrix(a) &&
               ggml_is_contiguous(a) && a->buffer && a->buffer->buft == buft && a->data && uintptr_t(a->data)%4 == 0;
    };
    const auto * x = n[0]->src[1];
    const int64_t t = n[0]->ne[1];
    if (t < 2 || t > 3 || !dense(x, GGML_TYPE_F32, 3072, t) || !ggml_cuda_should_use_mmvq(GGML_TYPE_Q8_0, cc, t)) {
        return false;
    }
    constexpr int rows[] = { 72, 24 };
    for (int j = 0; j < 2; ++j) {
        const auto * w = n[j]->src[0];
        if (n[j]->src[1] != x || n[j]->src[2] || !dense(n[j], GGML_TYPE_F32, rows[j], t) ||
                !dense(w, GGML_TYPE_Q8_0, 3072, rows[j]) || w->view_src || w->op != GGML_OP_NONE ||
                ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                ggml_cuda_q8_skinny_is_repacked(w) || ggml_cuda_should_use_mmq_few(w, x, nullptr, cc) ||
                ggml_cuda_cpy_ranges_overlap(n[j], x) || ggml_cuda_cpy_ranges_overlap(n[j], view)) {
            return false;
        }
    }
    for (int j = 0; j < 2; ++j) {
        for (int k = 0; k < 2; ++k) {
            if (ggml_cuda_cpy_ranges_overlap(n[j], n[k]->src[0]) || (j < k && ggml_cuda_cpy_ranges_overlap(n[j], n[k]))) {
                return false;
            }
        }
    }

    static_assert(3072 % MATRIX_ROW_PADDING == 0, "unexpected MMVQ padding");
    ggml_cuda_pool_alloc<block_q8_1> packed(ctx.pool(), t*3072/QK8_1);
    quantize_row_q8_1_cuda((const float *) x->data, packed.get(), 3072, 3072, 3072*t, 3072*t, 3072, t, 1, 1, ctx.stream());
    auto kernel = t == 2 ? nemo_gate_pair<2> : nemo_gate_pair<3>;
    kernel<<<96, 128, 0, ctx.stream()>>>((const block_q8_0 *) n[0]->src[0]->data,
            (const block_q8_0 *) n[1]->src[0]->data, packed.get(), (float *) n[0]->data, (float *) n[1]->data);
    CUDA_CHECK(cudaGetLastError());
    static const bool logged = [] {
        GGML_LOG_INFO("NemoChonk: combined beta and alpha Q8 projections\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return true;
}

// The four adjacent GDP projections on SM86 all run ordinary MMVQ.
// Keep their launches in graph order, sharing only the Q8_1 conversion.
static bool ggml_cuda_try_nemo_group_q8(ggml_backend_cuda_context & ctx, ggml_cgraph * g, int i) {
    static const bool enabled = [] {
        const char * flag = std::getenv("THUNDER_NEMO_GROUP_Q8");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    constexpr int cc = GGML_CUDA_CC_AMPERE_GA10X;
    auto ** n = g->nodes + i;
    if (!enabled || n[0]->ne[0] != 3072 || ggml_cuda_info().devices[ctx.device].cc != cc ||
            !ctx.stream_context().concurrent_events.empty() ||
            !ggml_can_fuse_subgraph(g, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT },
                    { i, i+1, i+2, i+3 })) {
        return false;
    }

    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    const auto dense = [buft](const ggml_tensor * a, ggml_type type, int64_t cols, int64_t rows) {
        return a && a->type == type && a->ne[0] == cols && a->ne[1] == rows && ggml_is_matrix(a) &&
               ggml_is_contiguous(a) && a->buffer && a->buffer->buft == buft && a->data && uintptr_t(a->data)%4 == 0;
    };
    const auto * x = n[0]->src[1];
    const int64_t t = n[0]->ne[1];
    if (t < 1 || t > 3 || !dense(x, GGML_TYPE_F32, 3072, t) || !ggml_cuda_should_use_mmvq(GGML_TYPE_Q8_0, cc, t)) {
        return false;
    }
    constexpr int rows[] = { 3072, 9216, 4608, 1536 };
    for (int j = 0; j < 4; ++j) {
        const auto * w = n[j]->src[0];
        if (n[j]->src[1] != x || n[j]->src[2] || !dense(n[j], GGML_TYPE_F32, rows[j], t) ||
                !dense(w, GGML_TYPE_Q8_0, 3072, rows[j]) || w->view_src || w->op != GGML_OP_NONE ||
                ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                ggml_cuda_q8_skinny_is_repacked(w) || ggml_cuda_should_use_mmq_few(w, x, nullptr, cc) ||
                ggml_cuda_cpy_ranges_overlap(n[j], x)) {
            return false;
        }
    }
    for (int j = 0; j < 4; ++j) {
        for (int k = 0; k < 4; ++k) {
            if (ggml_cuda_cpy_ranges_overlap(n[j], n[k]->src[0]) || (j < k && ggml_cuda_cpy_ranges_overlap(n[j], n[k]))) {
                return false;
            }
        }
    }

    static_assert(3072 % MATRIX_ROW_PADDING == 0, "unexpected MMVQ padding");
    ggml_cuda_pool_alloc<block_q8_1> packed(ctx.pool(), t*3072/QK8_1);
    quantize_row_q8_1_cuda((const float *) x->data, packed.get(), 3072, 3072, 3072*t, 3072*t, 3072, t, 1, 1, ctx.stream());
    static const bool group = [] {
        const char * flag = std::getenv("THUNDER_NEMO_MV_GROUP");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    if (t == 3 && group) {
        nemo_q8_group_args args;
        for (int j = 0; j < 4; ++j) {
            args.w[j] = (const block_q8_0 *) n[j]->src[0]->data;
            args.dst[j] = (float *) n[j]->data;
        }
        nemo_group4<<<18432, 128, 0, ctx.stream()>>>(args, packed.get());
        static const bool notice = [] {
            GGML_LOG_INFO("NemoChonk: single launch for four Q8 GDP projections on SM86\n");
            return true;
        }();
        GGML_UNUSED(notice);
    } else {
        for (int j = 0; j < 4; ++j) {
            swift_gate10_launch(ctx, n[j], nullptr, packed.get());
        }
    }
    CUDA_CHECK(cudaGetLastError());
    static const bool logged = [] {
        GGML_LOG_INFO("NemoChonk: shared Q8_1 input for four GDP projections on SM86\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return true;
}
#endif

// Both the routed and shared FFNs use squared ReLU after soft capping.
static __global__ void nemo_activation(const float * x, float * dst, half * packed, const int n, float scale, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float r = fmaxf(tanhf(scale * x[i]) * cap, 0.0f);
        dst[i] = r * r;
        if (packed) {
            packed[i] = __float2half_rn(r * r);
        }
    }
}

#if defined(GGML_SWIFT_CUDA) && !defined(GGML_USE_HGGC)
// One warp owns a complete Q8_1 block. Keep the FP32 activation and the
// divide, roundf and half conversions in quantize_q8_1's order.
static __global__ void nemo_activation_q8(const float * x, block_q8_1 * y, float scale, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float r = fmaxf(tanhf(scale * x[i]) * cap, 0.0f);
    const float xi = r * r;
    const float amax = warp_reduce_max<QK8_1>(fabsf(xi));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    const int sum = warp_reduce_sum<QK8_1>((int) q);

    y[i/QK8_1].qs[i%QK8_1] = q;
    if (i%QK8_1 == 0) {
        y[i/QK8_1].ds = make_half2(d, d * sum);
    }
}

// The caller has checked SCALE -> TANH -> SCALE -> RELU -> SQR. The
// activation can disappear only when its sole consumer is the local MMVQ.
static bool nemo_try_activation_q8(ggml_backend_cuda_context & ctx, ggml_cgraph * g, int i, float scale, float cap) {
    static const bool enabled = [] {
        const char * flag = std::getenv("THUNDER_NEMO_ACT_Q8");
        const char * iq3  = std::getenv("GGML_CUDA_NANO_IQ3");
        return flag && std::strcmp(flag, "1") == 0 && iq3 && iq3[0] >= '1' && iq3[0] <= '6' && !iq3[1];
    }();
    static const bool mtp2 = [] {
        const char * flag = std::getenv("THUNDER_NEMO_MTP2");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    const int out = i + 5;
    if (!enabled || out >= g->n_nodes || g->nodes[out]->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    auto ** n = g->nodes + i;
    auto * down = n[5];
    const auto * src = n[0]->src[0];
    const auto * bank = down->src[0];
    const auto * ids = down->src[2];
    const int64_t t = src->ne[2];
    if ((dev.cc != GGML_CUDA_CC_VOLTA && dev.cc != GGML_CUDA_CC_AMPERE_GA10X) || dev.warp_size != QK8_1 ||
            (t != 2 && !(mtp2 && t == 3)) || down->src[1] != n[4] || !bank || !ids ||
            (bank->type != GGML_TYPE_IQ3_XXS && bank->type != GGML_TYPE_IQ3_S) ||
            ggml_mul_mat_id_get_epilogue(down) != GGML_MUL_MAT_ID_EPILOGUE_NONE ||
            ggml_mul_mat_id_is_expert_parallel(down) || !ggml_cuda_mul_mat_id_takes_mmvq(down, dev.cc) ||
            !ggml_can_fuse_subgraph(g, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY,
                    GGML_OP_SQR, GGML_OP_MUL_MAT_ID }, { out })) {
        return false;
    }
    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    const auto local = [buft](const ggml_tensor * a) {
        return a->buffer && a->buffer->buft == buft && a->data && uintptr_t(a->data) % 4 == 0;
    };
    const auto dense = [&](const ggml_tensor * a, int cols) {
        return local(a) && a->type == GGML_TYPE_F32 && a->ne[0] == cols && a->ne[1] == 10 &&
               a->ne[2] == t && a->ne[3] == 1 && ggml_is_contiguous(a);
    };
    // Top-k views have the full router row pitch. Compact IDs are valid too.
    if (!local(bank) || bank->ne[0] != 4096 || bank->ne[1] != 768 || bank->ne[2] != 512 || bank->ne[3] != 1 ||
            !ggml_is_contiguous(bank) || ggml_cuda_expert_is_store(bank) ||
            ggml_backend_buffer_get_usage(bank->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            !local(ids) || ids->type != GGML_TYPE_I32 || ids->ne[0] != 10 || ids->ne[1] != t || !ggml_is_matrix(ids) ||
            ids->nb[0] != sizeof(int32_t) || (ids->nb[1] != 10*sizeof(int32_t) && ids->nb[1] != 512*sizeof(int32_t)) ||
            !dense(src, 4096) || !dense(down, 768) || ggml_cuda_cpy_ranges_overlap(down, bank) ||
            ggml_cuda_cpy_ranges_overlap(down, ids) || ggml_cuda_cpy_ranges_overlap(down, n[4]) ||
            ggml_cuda_cpy_ranges_overlap(down, src)) {
        return false;
    }
    for (int j = 0; j < 5; ++j) {
        if (!dense(n[j], 4096) || ggml_cuda_cpy_ranges_overlap(n[j], ids) ||
                ggml_cuda_cpy_ranges_overlap(n[j], bank)) {
            return false;
        }
    }

    // Same single pool allocation as the normal MMVQ quantizer. In-place
    // packing into the SQR buffer could race when that buffer aliases x.
    static_assert(4096 % MATRIX_ROW_PADDING == 0 && 4096 % CUDA_QUANTIZE_BLOCK_SIZE == 0, "unexpected padding");
    const int count = 4096*10*int(t);
    ggml_cuda_pool_alloc<block_q8_1> packed(ctx.pool(), count/QK8_1);
    nemo_activation_q8<<<count/CUDA_QUANTIZE_BLOCK_SIZE, CUDA_QUANTIZE_BLOCK_SIZE, 0, ctx.stream()>>>(
            (const float *) src->data, packed.get(), scale, cap);
    CUDA_CHECK(cudaGetLastError());
    const char * const * ptrs = ggml_cuda_mul_mat_id_mmvq_prologue(ctx, down);
    swift_gate10_launch(ctx, down, ptrs, packed.get());
    CUDA_CHECK(cudaGetLastError());
    static const bool logged = [] {
        GGML_LOG_INFO("NemoChonk: combined routed activation and Q8_1 packing for IQ3 down\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return true;
}
#endif

static int ggml_cuda_try_nemo_activation(ggml_backend_cuda_context & ctx, ggml_cgraph * g, int i) {
    static const bool enabled = [] {
        const char * flag = std::getenv("THUNDER_NEMO_ACT");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    if (!enabled || !ggml_can_fuse_subgraph(g, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE,
            GGML_OP_UNARY, GGML_OP_SQR }, { i + 4 }) ||
            !ggml_check_edges(g, i, { {1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3} })) {
        return 0;
    }
    auto ** n = g->nodes + i;
    const auto * src = n[0]->src[0];
    const int64_t count = ggml_nelements(src);
    if (ggml_get_unary_op(n[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(n[3]) != GGML_UNARY_OP_RELU ||
            count == 0 || count > 4096*10*3 || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) ||
            !ggml_is_contiguous(n[4]) || !ggml_cuda_fused_output_ranges_ok(n[4], { src })) {
        return 0;
    }
    float pre[2], post[2];
    memcpy(pre, n[0]->op_params, sizeof(pre));
    memcpy(post, n[2]->op_params, sizeof(post));
    if (pre[1] != 0.0f || post[1] != 0.0f) {
        return 0;
    }
#if defined(GGML_SWIFT_CUDA) && !defined(GGML_USE_HGGC)
    if (nemo_try_activation_q8(ctx, g, i, pre[0], post[0])) {
        return 5;
    }
#endif
    const int extra = nemo_with_projection(ctx, g, i + 4, [&](half * packed) {
        nemo_activation<<<(count+255)/256, 256, 0, ctx.stream()>>>(
                (const float *) src->data, (float *) n[4]->data, packed, count, pre[0], post[0]);
        CUDA_CHECK(cudaGetLastError());
    });
    return 4 + extra;
}

// GDN replay must snapshot pending K, V and gate/beta before overwriting
// any of them. One contiguous grid covers the three independent gathers.
static __global__ void nemo_pending_rows(
        const int32_t * row, const uint4 * k, const uint4 * v, const uint4 * gb,
        uint4 * pk, uint4 * pv, uint4 * pgb, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int index = *row;
    if (i < width) {
        pk[i] = k[index*width + i];
    } else if (i < 2*width) {
        pv[i - width] = v[index*width + i - width];
    } else if (i < 2*width + width/64) {
        pgb[i - 2*width] = gb[index*(width/64) + i - 2*width];
    }
}

static int ggml_cuda_try_nemo_rows(ggml_backend_cuda_context & ctx, const ggml_cgraph * g, int i) {
    static const bool enabled = [] {
        const char * flag = std::getenv("THUNDER_NEMO_ROWS");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    const int64_t cols = g->nodes[i]->ne[0];
    // 24 heads, 128 columns and three updates per token, 1..3 proposals.
    if (!enabled || (cols != 2*9216 && cols != 3*9216 && cols != 4*9216)) {
        return 0;
    }
    const auto * id = g->nodes[i]->src[1];
    if (!id || id->type != GGML_TYPE_I32 || !id->data || !ggml_is_scalar(id) ||
            id->nb[0] != sizeof(int32_t) || uintptr_t(id->data) % alignof(int32_t) ||
            !ggml_cuda_tensor_ready_before(g, id, i)) {
        return 0;
    }

    // Only metadata and empty transfers may be skipped. In particular a
    // nonempty state reset must execute before gathering the next plane.
    const int j = ggml_cuda_next_real_node(g, i);
    const int l = j < 0 ? -1 : ggml_cuda_next_real_node(g, j);
    const int ids[] = { i, j, l };
    const ggml_op ops[] = { GGML_OP_GET_ROWS, GGML_OP_GET_ROWS, GGML_OP_GET_ROWS };
    if (l < 0 || !ggml_can_fuse_subgraph_ext(g, ids, 3, ops, ids, 3)) {
        return 0;
    }

    const ggml_tensor * src[3], * dst[3];
    for (int p = 0; p < 3; ++p) {
        dst[p] = g->nodes[ids[p]];
        src[p] = dst[p]->src[0];
        const int64_t n = p == 2 ? cols/64 : cols;
        if (!src[p] || dst[p]->src[1] != id || !ggml_cuda_tensor_ready_before(g, src[p], i)) {
            return 0;
        }
        for (const auto * t : { src[p], dst[p] }) {
            if (!t->data || uintptr_t(t->data) % 16 || t->type != GGML_TYPE_F32 || !ggml_is_vector(t) ||
                    t->ne[0] != n || t->nb[0] != sizeof(float) || t->nb[1] != size_t(n)*sizeof(float)) {
                return 0;
            }
        }
    }
    for (int p = 0; p < 3; ++p) {
        if (ggml_cuda_cpy_ranges_overlap(dst[p], id)) {
            return 0;
        }
        for (int q = 0; q < 3; ++q) {
            if (ggml_cuda_cpy_ranges_overlap(dst[p], src[q]) ||
                    (p < q && ggml_cuda_cpy_ranges_overlap(dst[p], dst[q]))) {
                return 0;
            }
        }
    }

    const int width = int(cols/4);
    const int blocks = (2*width + width/64 + 127)/128;
    nemo_pending_rows<<<blocks, 128, 0, ctx.stream()>>>(
            (const int32_t *) id->data, (const uint4 *) src[0]->data, (const uint4 *) src[1]->data,
            (const uint4 *) src[2]->data, (uint4 *) dst[0]->data, (uint4 *) dst[1]->data,
            (uint4 *) dst[2]->data, width);
    CUDA_CHECK(cudaGetLastError());
    static const bool logged = [] {
        GGML_LOG_INFO("NemoChonk: combined GDN pending K, V and gate/beta gathers\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return l - i;
}
