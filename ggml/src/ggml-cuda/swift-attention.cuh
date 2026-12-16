#pragma once

// Pool each consecutive group of four Q8 ring rows in FP32. Every
// converted product must round before the additions, as in GET_ROWS.
// Preserve the 32-thread, four-floats-per-lane RMS reduction.
static __global__ void swift_index11(const block_q8_0 * ring,
                                     const int32_t *    ids,
                                     const float4 *     weight,
                                     float4 *           out,
                                     float              eps) {
    const int    lane = threadIdx.x, row = blockIdx.x;
    const float4 w = weight[lane];
    float        vals[4][4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
        const block_q8_0 * b = ring + 4 * ids[row * 4 + t] + lane / 8;
        const float        d = __half2float(b->d);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            vals[t][j] = __fmul_rn(d, float(b->qs[4 * (lane & 7) + j]));
        }
    }
    float p[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float sum = vals[0][j];
#pragma unroll
        for (int t = 1; t < 4; t++) {
            sum = __fadd_rn(sum, vals[t][j]);
        }
        p[j] = sum * .25f + 0.f;
    }
    const float4     v = make_float4(p[0], p[1], p[2], p[3]);
    __shared__ float sm[32];
    float            tmp = 0.f;
    tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    tmp                  = block_reduce<block_reduce_method::SUM, 32>(tmp, sm);
    const float f        = rsqrtf(tmp / 128.f + eps);
    out[row * 32 + lane] = make_float4(f * v.x * w.x, f * v.y * w.y, f * v.z * w.z, f * v.w * w.w);
}

static bool swift_index11_try(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int pos) {
    static const bool enabled = []() {
        const char * v = swift_cuda_v2_setting("THUNDER_SWIFT_INDEX11", "1");
        return v && !strcmp(v, "1");
    }();
    if (!enabled || pos + 12 >= g->n_nodes || !ctx->stream_context().concurrent_events.empty() ||
        ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    auto ** n = g->nodes + pos;
    if (n[0]->ne[0] != 128 || n[0]->ne[1] < 4 || n[0]->ne[1] > 8 || n[0]->ne[1] % 4 || !ggml_is_matrix(n[0])) {
        return false;
    }
    const int   rows = int(n[0]->ne[1] / 4);
    const auto *r = n[0]->src[0], *ids = n[0]->src[1], *w = n[12]->src[1];
    const auto  buft  = ggml_backend_cuda_buffer_type(ctx->device);
    auto        valid = [&](const ggml_tensor * t, ggml_type type) {
        return t && t->buffer && t->buffer->buft == buft && t->type == type && t->data;
    };
    if (!valid(r, GGML_TYPE_Q8_0) || !valid(ids, GGML_TYPE_I32) || !valid(w, GGML_TYPE_F32) || !ggml_is_matrix(r) ||
        !ggml_is_contiguous(r) || r->ne[0] != 128 || !ggml_is_contiguous(ids) || ggml_nelements(ids) != 4 * rows ||
        !ggml_is_contiguous(w) || w->ne[0] != 128 || ggml_nelements(w) != 128 || uintptr_t(w->data) % 16 ||
        uintptr_t(n[12]->data) % 16) {
        return false;
    }
    const ggml_op ops[] = { GGML_OP_GET_ROWS, GGML_OP_RESHAPE,  GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_VIEW,
                            GGML_OP_ADD,      GGML_OP_VIEW,     GGML_OP_ADD,  GGML_OP_VIEW, GGML_OP_ADD,
                            GGML_OP_SCALE,    GGML_OP_RMS_NORM, GGML_OP_MUL };
    for (int j = 0; j <= 12; j++) {
        auto * t = n[j];
        if (!valid(t, GGML_TYPE_F32) || t->op != ops[j] || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
        if (j != 12 &&
            ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(g, pos + j) != (j == 1 ? 4 : 1))) {
            return false;
        }
        if (j >= 2 && (t->ne[0] != 128 || t->ne[1] != rows || !ggml_is_matrix(t))) {
            return false;
        }
        if (ops[j] != GGML_OP_VIEW && !ggml_is_contiguous(t)) {
            return false;
        }
    }
    if (n[1]->src[0] != n[0] || n[1]->data != n[0]->data || n[1]->ne[0] != 128 || n[1]->ne[1] != 4 ||
        n[1]->ne[2] != rows || n[1]->ne[3] != 1 || n[3]->src[0] != n[2]) {
        return false;
    }
    for (int j = 0; j < 4; j++) {
        auto * v = n[2 + 2 * j];
        if (v->src[0] != n[1] || v->data != (const float *) n[0]->data + 128 * j || v->nb[0] != 4 || v->nb[1] != 2048) {
            return false;
        }
        if (j && (n[3 + 2 * j]->src[0] != n[1 + 2 * j] || n[3 + 2 * j]->src[1] != v)) {
            return false;
        }
    }
    if (n[10]->src[0] != n[9] || n[11]->src[0] != n[10] || n[12]->src[0] != n[11] ||
        ggml_get_op_params_f32(n[10], 0) != .25f || ggml_get_op_params_f32(n[10], 1) != 0.f) {
        return false;
    }
    for (const auto * p : { r, ids, w }) {
        if (ggml_cuda_cpy_ranges_overlap(n[12], p)) {
            return false;
        }
    }
    swift_index11<<<rows, 32, 0, ctx->stream()>>>((const block_q8_0 *) r->data, (const int32_t *) ids->data,
                                                  (const float4 *) w->data, (float4 *) n[12]->data,
                                                  ggml_get_op_params_f32(n[11], 0));
    CUDA_CHECK(cudaGetLastError());
    static const bool logged = []() {
        GGML_LOG_WARN("Swift index11: four-row Q8 pool + RMS active\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return true;
}

// Fixed 4-token attention tiles on Volta. Same lane and butterfly
// order as fwht_cuda, then consume the registers without a round trip.
template <int N> static __device__ __forceinline__ void swift_attn11_rot(const float * x, float (&v)[N / 32]) {
    const int lane = threadIdx.x;
#pragma unroll
    for (int j = 0; j < N / 32; j++) {
        v[j] = __fmul_rn(x[32 * j + lane], N == 256 ? .0625f : .125f);
    }
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < N / 32; j++) {
            float a = v[j], b = ggml_cuda_shfl_xor(a, h, 32);
            v[j] = (lane & h) ? b - a : a + b;
        }
    }
#pragma unroll
    for (int h = 1; h < N / 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < N / 32; j += 2 * h) {
#pragma unroll
            for (int k = 0; k < h; k++) {
                float a = v[j + k], b = v[j + k + h];
                v[j + k]     = a + b;
                v[j + k + h] = a - b;
            }
        }
    }
}

static __device__ __forceinline__ void swift_attn11_store(float a, block_q8_0 * y) {
    float d   = warp_reduce_max<32>(fmaxf(0.f, fabsf(a))) / 127.f;
    float inv = d ? 1.f / d : 0.f;
    if (!threadIdx.x) {
        y->d = d;
    }
    y->qs[threadIdx.x] = roundf(a * inv);
}

static __global__ void swift_attn11_kv(const float *   k,
                                       const float *   v,
                                       const int64_t * ik,
                                       const int64_t * iv,
                                       block_q8_0 *    ck,
                                       block_q8_0 *    cv) {
    int r = blockIdx.x * 4 + threadIdx.y;
    if (r < 8) {
        float a[8];
        swift_attn11_rot<256>(k + 256 * r, a);
        block_q8_0 * y = ck + 16 * ik[r / 2] + 8 * (r & 1);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            swift_attn11_store(a[j], y + j);
        }
    } else {
        r -= 8;
        swift_attn11_store(v[32 * r + threadIdx.x], cv + 16 * iv[r / 16] + (r & 15));
    }
}

static __global__ void swift_attn11_out(const float * x, const float * gate, float * out) {
    const int r = blockIdx.x * 4 + threadIdx.y;
    float     a[2];
    swift_attn11_rot<64>(x + 64 * r, a);
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int i = 64 * r + 32 * j + threadIdx.x;
        out[i]      = a[j] * ggml_cuda_op_sigmoid_single(gate[(i / 256) * 512 + (i % 256)]);
    }
}

static bool swift_attn11_try(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int pos) {
    static const int mode = []() {
        const char * v = swift_cuda_v2_setting("THUNDER_SWIFT_ATTN11", "3");
        return v ? atoi(v) : 0;
    }();
    if (!mode || pos + 5 >= g->n_nodes || !ctx->stream_context().concurrent_events.empty() ||
        ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    auto ** n = g->nodes + pos;
    if (n[1]->op != GGML_OP_RESHAPE || n[2]->op != GGML_OP_VIEW || !ggml_cuda_op_mul_mat_use_fwht(n[0])) {
        return false;
    }
    const auto buft  = ggml_backend_cuda_buffer_type(ctx->device);
    auto       valid = [&](const ggml_tensor * t, ggml_type type) {
        return t && t->buffer && t->buffer->buft == buft && t->type == type && t->data;
    };
    auto once = [&](int i) {
        return !(n[i]->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(g, pos + i) == 1;
    };
    auto * x = n[0]->src[1];
    if (!valid(x, GGML_TYPE_F32) || !ggml_is_matrix(x) || !once(0) || !once(1) || n[1]->src[0] != n[0] ||
        n[1]->data != n[0]->data) {
        return false;
    }
    for (int i = 0; i < 6; i++) {
        if (!(n[i]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
    }
    if ((mode & 1) && x->ne[0] == 256 && x->ne[1] == 8 && n[3]->op == GGML_OP_SET_ROWS && n[4]->op == GGML_OP_VIEW &&
        n[5]->op == GGML_OP_SET_ROWS && n[2]->src[0] == n[1] && n[2]->data == n[0]->data && once(2) && once(4)) {
        for (int j : { 3, 5 }) {
            auto *t = n[j], *a = n[j - 1], *id = t->src[1];
            if (t->src[0] != a || !valid(t, GGML_TYPE_Q8_0) || !valid(a, GGML_TYPE_F32) || !valid(id, GGML_TYPE_I64) ||
                !ggml_is_matrix(t) || !ggml_is_matrix(a) || t->ne[0] != 512 || a->ne[0] != 512 || a->ne[1] != 4 ||
                ggml_nelements(id) != 4 || !ggml_is_contiguous(id) || !ggml_is_contiguous(a) ||
                !ggml_is_contiguous(t)) {
                return false;
            }
            for (auto * p : { x, n[4], n[3]->src[1], n[5]->src[1] }) {
                if (!p || ggml_cuda_cpy_ranges_overlap(t, p)) {
                    return false;
                }
            }
        }
        if (ggml_cuda_cpy_ranges_overlap(n[3], n[5])) {
            return false;
        }
        swift_attn11_kv<<<18, dim3(32, 4), 0, ctx->stream()>>>(
            (const float *) x->data, (const float *) n[4]->data, (const int64_t *) n[3]->src[1]->data,
            (const int64_t *) n[5]->src[1]->data, (block_q8_0 *) n[3]->data, (block_q8_0 *) n[5]->data);
        CUDA_CHECK(cudaGetLastError());
        static const bool logged = []() {
            GGML_LOG_WARN("Swift attn11: K rotation + KV scatter active\n");
            return true;
        }();
        GGML_UNUSED(logged);
        return true;
    }
    if ((mode & 2) && x->ne[0] == 64 && x->ne[1] == 256 && n[3]->op == GGML_OP_CONT && n[4]->op == GGML_OP_UNARY &&
        ggml_get_unary_op(n[4]) == GGML_UNARY_OP_SIGMOID && n[5]->op == GGML_OP_MUL && n[3]->src[0] == n[2] &&
        n[4]->src[0] == n[3] && n[5]->src[0] == n[1] && n[5]->src[1] == n[4] && once(2) && once(3) && once(4)) {
        auto * a = n[2];
        if (!valid(a, GGML_TYPE_F32) || a->ne[0] != 256 || a->ne[1] != 16 || a->ne[2] != 4 || a->ne[3] != 1 ||
            a->nb[0] != 4 || a->nb[1] != 2048 || a->nb[2] != 32768) {
            return false;
        }
        for (int j : { 1, 3, 4, 5 }) {
            if (!valid(n[j], GGML_TYPE_F32) || !ggml_is_matrix(n[j]) || n[j]->ne[0] != 4096 || n[j]->ne[1] != 4 ||
                !ggml_is_contiguous(n[j])) {
                return false;
            }
        }
        if (ggml_cuda_cpy_ranges_overlap(a, n[5]) || (x->data != n[5]->data && ggml_cuda_cpy_ranges_overlap(x, n[5]))) {
            return false;
        }
        swift_attn11_out<<<64, dim3(32, 4), 0, ctx->stream()>>>((const float *) x->data, (const float *) a->data,
                                                                (float *) n[5]->data);
        CUDA_CHECK(cudaGetLastError());
        static const bool logged = []() {
            GGML_LOG_WARN("Swift attn11: output rotation + gate active\n");
            return true;
        }();
        GGML_UNUSED(logged);
        return true;
    }
    return false;
}
