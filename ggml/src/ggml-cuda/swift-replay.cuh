#pragma once

// The replay buffer is already [8192, 7]. Read it directly, keeping the
// existing channel order, FP32 tap accumulation and SiLU. Cache updates
// precede this group and are left intact.
static __global__ void swift_conv8(const float * __restrict__ cols,
                                   const float4 * __restrict__ weight,
                                   float * __restrict__ out) {
    ggml_cuda_pdl_lc();
    const int c = int(blockIdx.x * blockDim.x + threadIdx.x);
    ggml_cuda_pdl_sync();
    const float4 kernel = weight[c];
    const float  w[4]   = { kernel.x, kernel.y, kernel.z, kernel.w };
    float        x[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) {
        x[j] = cols[j * 8192 + c];
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        float sumf = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumf += x[t + j] * w[j];
        }
        sumf += 0.f;
        out[t * 8192 + c] = ggml_cuda_op_silu_single(sumf);
    }
}

static bool swift_conv8_try(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i) {
    static const int mode = [] {
        const char * s = swift_cuda_v2_setting("THUNDER_SWIFT_CONV8", "3");
        return s && s[0] >= '1' && s[0] <= '3' && !s[1] ? int(s[0] - '0') : 0;
    }();
    if (!mode || i + 2 >= g->n_nodes || ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA ||
        !ctx->stream_context().concurrent_events.empty() ||
        !ggml_can_fuse_subgraph(g, i, { GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY }, { i + 2 })) {
        return false;
    }
    const auto *cont = g->nodes[i], *conv = g->nodes[i + 1], *y = g->nodes[i + 2];
    const auto *tr = cont->src[0], *w = conv->src[1];
    if (!tr || tr->op != GGML_OP_TRANSPOSE || tr->ne[0] != 7 || tr->ne[1] != 8192 || tr->type != GGML_TYPE_F32 ||
        tr->nb[0] != 8192 * sizeof(float) || tr->nb[1] != sizeof(float) || !ggml_are_same_shape(tr, cont) ||
        ggml_get_unary_op(y) != GGML_UNARY_OP_SILU || conv->src[0] != cont || y->src[0] != conv) {
        return false;
    }
    const auto * x      = tr->src[0];
    const auto   buft   = ggml_backend_cuda_buffer_type(ctx->device);
    auto         matrix = [buft](const ggml_tensor * t, int n0, int n1) {
        return t && t->buffer && t->buffer->buft == buft && t->data && t->type == GGML_TYPE_F32 && t->ne[0] == n0 &&
               t->ne[1] == n1 && t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
    };
    // Some layers reuse an older part of the input allocation for output.
    // Always fall back on any overlap, even a single 8,192-channel plane.
    const int end = i + 2;
    if (!matrix(x, 8192, 7) || tr->data != x->data || !matrix(w, 4, 8192) || !matrix(cont, 7, 8192) ||
        !matrix(conv, 8192, 4) || !matrix(y, 8192, 4) || uintptr_t(w->data) % alignof(float4) ||
        ggml_cuda_cpy_ranges_overlap(y, x) || ggml_cuda_cpy_ranges_overlap(y, w) ||
        !ggml_cuda_check_fusion_memory_ranges(g, i, 3, &end, 1)) {
        return false;
    }
    const int threads = 32 << (mode - 1);
    swift_conv8<<<8192 / threads, threads, 0, ctx->stream()>>>((const float *) x->data, (const float4 *) w->data,
                                                               (float *) y->data);
    CUDA_CHECK(cudaGetLastError());
    static const bool logged = [] {
        GGML_LOG_WARN("THUNDER_SWIFT_CONV8: SM70 transpose + SSM convolution + SiLU active\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return true;
}

// Each 128-component Q/K head is reduced by the same 32 lanes and in the
// same float4 order as rms_norm_f32<float,32,1,true,false,false,true>.
// Keep both SCALE outputs and leave the V planes of the replay buffer alone.
static bool swift_gate10_match(ggml_backend_cuda_context *  ctx,
                               ggml_cgraph *                g,
                               int                          i,
                               swift_mm5_state &            st,
                               ggml_cuda_gdn_gating_match & match) {
    if (st.pending != i || i + 6 >= g->n_nodes || !st.tmp.get() || !ctx->stream_context().concurrent_events.empty()) {
        return false;
    }
    auto ** ns = g->nodes + i;
    auto *  mm = ns[0];
    if (ns[1]->op != GGML_OP_VIEW || ns[2]->op != GGML_OP_VIEW || ns[1]->src[0] != mm || ns[2]->src[0] != mm ||
        ggml_node_get_use_count(g, i) != 2 || ggml_node_get_use_count(g, i + 1) != 1 ||
        ggml_node_get_use_count(g, i + 2) != 1 ||
        ((mm->flags | ns[1]->flags | ns[2]->flags) & GGML_TENSOR_FLAG_OUTPUT) || ns[1]->data != mm->data ||
        ns[2]->data != (float *) mm->data + 32) {
        return false;
    }
    if (!ggml_cuda_match_gdn_gating(g, i + 3, match) || !match.packed6 || match.last != i + 6 ||
        match.beta_in != ns[1] || match.alpha_in != ns[2]) {
        return false;
    }
    return mm->op == GGML_OP_MUL_MAT;
}

// Four extra warps consume the staged projection. Only used when
// both writes are disjoint from Q/K and all inputs are still live.
template <bool PackedGate>
static __global__ void swift_qknorm8(const float4 * __restrict__ x,
                                     float4 * __restrict__ q,
                                     float4 * __restrict__ k,
                                     float         eps_q,
                                     float         eps_k,
                                     float         scale_q,
                                     float         scale_k,
                                     const float * ab,
                                     const float * dt,
                                     const float * a,
                                     float *       bout,
                                     float *       gout) {
    if constexpr (PackedGate) {
        if (blockIdx.x >= 128) {
            const int   h = threadIdx.x, n = blockIdx.x - 128, pos = n * 64 + h;
            const float b    = ggml_cuda_op_sigmoid_single(ab[pos]);
            const float z    = ab[pos + 32] + dt[h];
            const float gate = (z > 20.f ? z : log1pf(expf(z))) * a[h];
            bout[n * 32 + h] = b;
            gout[n * 32 + h] = gate;
            return;
        }
    }
    ggml_cuda_pdl_lc();
    const int  row = blockIdx.x & 63;
    const bool key = blockIdx.x >= 64;
    const int  tid = threadIdx.x;
    const int  ix  = (row / 16) * 2048 + (key ? 512 : 0) + (row & 15) * 32 + tid;
    ggml_cuda_pdl_sync();
    const float4     v = x[ix];
    __shared__ float sm[32];
    float            tmp = 0.0f;
    tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    tmp               = block_reduce<block_reduce_method::SUM, 32>(tmp, sm);
    const float scale = rsqrtf(tmp / 128.f + (key ? eps_k : eps_q));
    const float out   = key ? scale_k : scale_q;
    float4      r     = make_float4(scale * v.x, scale * v.y, scale * v.z, scale * v.w);
    r.x *= out;
    r.y *= out;
    r.z *= out;
    r.w *= out;
    (key ? k : q)[row * 32 + tid] = r;
}

// One CTA owns all four time steps of one 128-channel head. The four
// Q/K rows use the exact same float4 order and warp tree as qknorm8.
// A tail of independent warps consumes the staged beta/alpha product.
struct swift_window13_src {
    const ggml_tensor *hist, *ids, *mm, *weight;
};

static int swift_window13_mode() {
    static const int mode = []() {
        const char * s = swift_cuda_v21_setting("THUNDER_SWIFT_WINDOW13", "1");
        return s && s[0] >= '1' && s[0] <= '3' && !s[1] ? int(*s - '0') : 0;
    }();
    return mode;
}

struct swift_window13_args {
    float *        hist;
    const int *    ids;
    const float *  fresh;
    const float4 * weight;
    float *        dst;
    float4 *       q, *k;
    float          eps_q, eps_k, scale_q, scale_k;
    const float *  ab, *dt, *a;
    float *        bout, *gout;
};

template <int NT> static __global__ void swift_window13(swift_window13_args p) {
    constexpr int n     = 128 / NT;
    const int     group = blockIdx.x, tid = threadIdx.x;
    const int     lane = tid & 31;
    if (group >= 64) {
        const int   row         = (group - 64) * (NT / 32) + tid / 32;
        const int   pos         = row * 64 + lane;
        const float b           = ggml_cuda_op_sigmoid_single(p.ab[pos]);
        const float z           = p.ab[pos + 32] + p.dt[lane];
        const float gate        = (z > 20.f ? z : log1pf(expf(z))) * p.a[lane];
        p.bout[row * 32 + lane] = b;
        p.gout[row * 32 + lane] = gate;
        return;
    }
    __shared__ __align__(16) float vals[4][128];
#pragma unroll
    for (int u = 0; u < n; ++u) {
        const int cc = tid + NT * u, c = group * 128 + cc;
        float     v[7];
#pragma unroll
        for (int r = 0; r < 3; r++) {
            v[r] = p.hist[p.ids[r] * 8192 + c];
        }
#pragma unroll
        for (int r = 0; r < 4; r++) {
            v[r + 3] = p.fresh[r * 12288 + c];
        }
        const float4 h    = p.weight[c];
        const float  w[4] = { h.x, h.y, h.z, h.w };
#pragma unroll
        for (int r = 0; r < 7; r++) {
            p.hist[r * 8192 + c] = v[r];
        }
#pragma unroll
        for (int t = 0; t < 4; t++) {
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                s += v[t + j] * w[j];
            }
            s += 0.f;
            const float y       = ggml_cuda_op_silu_single(s);
            p.dst[t * 8192 + c] = y;
            vals[t][cc]         = y;
        }
    }
    if (group >= 32) {
        return;
    }
    const bool key = group >= 16;
    __syncthreads();
#pragma unroll
    for (int u = 0; u < n; ++u) {
        const int    t   = tid / 32 + (NT / 32) * u;
        const int    row = t * 16 + (group & 15);
        const float4 v   = reinterpret_cast<const float4 *>(vals[t])[lane];
        float        tmp = 0.f;
        tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        tmp               = warp_reduce_sum<32>(tmp);
        const float scale = rsqrtf(tmp / 128.f + (key ? p.eps_k : p.eps_q));
        const float out   = key ? p.scale_k : p.scale_q;
        float4      r     = make_float4(scale * v.x, scale * v.y, scale * v.z, scale * v.w);
        r.x *= out;
        r.y *= out;
        r.z *= out;
        r.w *= out;
        (key ? p.k : p.q)[row * 32 + lane] = r;
    }
}

static bool swift_qknorm8_try(ggml_backend_cuda_context * ctx,
                              ggml_cgraph *               g,
                              int                         i,
                              swift_mm5_state *           st  = nullptr,
                              const swift_window13_src *  win = nullptr) {
    static const bool enabled = [] {
        const char * s = swift_cuda_v2_setting("THUNDER_SWIFT_QKNORM8", "1");
        return s && s[0] == '1' && !s[1];
    }();
    if (!enabled || i + 4 >= g->n_nodes || g->nodes[i + 1]->op != GGML_OP_SCALE ||
        g->nodes[i + 2]->op != GGML_OP_VIEW || g->nodes[i + 3]->op != GGML_OP_RMS_NORM ||
        g->nodes[i + 4]->op != GGML_OP_SCALE || ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA ||
        !ctx->stream_context().concurrent_events.empty() ||
        !ggml_cuda_can_fuse(g, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {}) ||
        !ggml_cuda_can_fuse(g, i + 3, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        return false;
    }
    const auto * rnq = g->nodes[i], *q = g->nodes[i + 1], *vk = g->nodes[i + 2];
    const auto * rnk = g->nodes[i + 3], *k = g->nodes[i + 4], *vq = rnq->src[0];
    const auto * x     = vk->src[0];
    const auto   buft  = ggml_backend_cuda_buffer_type(ctx->device);
    auto         valid = [buft](const ggml_tensor * t) {
        return t && t->buffer && t->buffer->buft == buft && t->data && t->type == GGML_TYPE_F32 &&
               !(uintptr_t(t->data) % alignof(float4));
    };
    if (!valid(x) || !ggml_is_contiguous(x) || x->ne[0] != 8192 || x->ne[1] != 4 || x->ne[2] != 1 || x->ne[3] != 1 ||
        !valid(vq) || !valid(vk) || vq->op != GGML_OP_VIEW || vq->src[0] != x || vq->data != x->data ||
        vk->data != (const float *) x->data + 2048 || rnk->src[0] != vk || q->src[0] != rnq || k->src[0] != rnk) {
        return false;
    }
    for (const auto * t : { vq, vk, q, k }) {
        if (!valid(t) || t->ne[0] != 128 || t->ne[1] != 16 || t->ne[2] != 4 || t->ne[3] != 1 ||
            t->nb[0] != sizeof(float) || t->nb[1] != 128 * sizeof(float) ||
            t->nb[2] != (t == vq || t == vk ? 8192 : 2048) * sizeof(float)) {
            return false;
        }
    }
    if (ggml_cuda_cpy_ranges_overlap(q, x) || ggml_cuda_cpy_ranges_overlap(k, x) ||
        ggml_cuda_cpy_ranges_overlap(q, k)) {
        return false;
    }
    if (st) {
        static const bool enabled10 = []() {
            const char * s = swift_cuda_v2_setting("THUNDER_SWIFT_GATE10", "1");
            return s && *s == '1' && !s[1];
        }();
        ggml_cuda_gdn_gating_match m;
        if (!enabled10 || !swift_gate10_match(ctx, g, i + 5, *st, m)) {
            return false;
        }
        for (const auto * p : { m.dt, m.a }) {
            if (!valid(p) || !swift_mm5_apart(p, q) || !swift_mm5_apart(p, k) || !swift_mm5_apart(p, m.beta_out) ||
                !swift_mm5_apart(p, m.gate_out)) {
                return false;
            }
        }
        for (const auto * p : { m.beta_out, m.gate_out }) {
            if (!valid(p) || !swift_mm5_apart(p, x) || !swift_mm5_apart(p, q) || !swift_mm5_apart(p, k)) {
                return false;
            }
        }
        if (!swift_mm5_apart(m.beta_out, m.gate_out)) {
            return false;
        }
        if (win) {
            for (const auto * p : { m.dt, m.a }) {
                if (!swift_mm5_apart(win->hist, p) || !swift_mm5_apart(x, p)) {
                    return false;
                }
            }
            const ggml_tensor * writes[] = { q, k, m.beta_out, m.gate_out };
            for (const auto * p : writes) {
                for (const auto * src : { win->hist, win->ids, win->mm, win->weight }) {
                    if (!swift_mm5_apart(p, src)) {
                        return false;
                    }
                }
            }
            swift_window13_args args{ (float *) win->hist->data,
                                      (const int *) win->ids->data,
                                      (const float *) win->mm->data,
                                      (const float4 *) win->weight->data,
                                      (float *) x->data,
                                      (float4 *) q->data,
                                      (float4 *) k->data,
                                      ggml_get_op_params_f32(rnq, 0),
                                      ggml_get_op_params_f32(rnk, 0),
                                      ggml_get_op_params_f32(q, 0),
                                      ggml_get_op_params_f32(k, 0),
                                      st->tmp.get(),
                                      (const float *) m.dt->data,
                                      (const float *) m.a->data,
                                      (float *) m.beta_out->data,
                                      (float *) m.gate_out->data };
            switch (swift_window13_mode()) {
                case 1:
                    swift_window13<128><<<65, 128, 0, ctx->stream()>>>(args);
                    break;
                case 2:
                    swift_window13<64><<<66, 64, 0, ctx->stream()>>>(args);
                    break;
                case 3:
                    swift_window13<32><<<68, 32, 0, ctx->stream()>>>(args);
                    break;
                default:
                    return false;
            }
            static const bool notice = []() {
                GGML_LOG_WARN("Swift window13: convolution + Q/K norm + gate active\n");
                return true;
            }();
            GGML_UNUSED(notice);
        } else {
            swift_qknorm8<true><<<132, 32, 0, ctx->stream()>>>(
                (const float4 *) x->data, (float4 *) q->data, (float4 *) k->data, ggml_get_op_params_f32(rnq, 0),
                ggml_get_op_params_f32(rnk, 0), ggml_get_op_params_f32(q, 0), ggml_get_op_params_f32(k, 0),
                st->tmp.get(), (const float *) m.dt->data, (const float *) m.a->data, (float *) m.beta_out->data,
                (float *) m.gate_out->data);
        }
        st->pending            = -1;
        static const bool info = []() {
            GGML_LOG_WARN("Swift gate10: packed QK and gating active\n");
            return true;
        }();
        GGML_UNUSED(info);
    } else {
        swift_qknorm8<false><<<128, 32, 0, ctx->stream()>>>(
            (const float4 *) x->data, (float4 *) q->data, (float4 *) k->data, ggml_get_op_params_f32(rnq, 0),
            ggml_get_op_params_f32(rnk, 0), ggml_get_op_params_f32(q, 0), ggml_get_op_params_f32(k, 0), nullptr,
            nullptr, nullptr, nullptr, nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
    static const bool logged = [] {
        GGML_LOG_WARN("THUNDER_SWIFT_QKNORM8: SM70 paired Q/K normalization active\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return true;
}

// Commit only after every CTA has finished reading the previous pending
// K, V and gate/beta planes. Current V has a stride of 8192 in Swift.

// GDN replay has finished. Commit K/V/g/b and normalize its output.
// Each output element sharing storage with a V cell reads that exact
// cell in the same thread before the store. Strided V = dst + 4096.
static __global__ void swift_commit_norm10(const float4 * k,
                                           const float *  v,
                                           const float4 * g,
                                           const float4 * b,
                                           float4 *       pk,
                                           float *        pv,
                                           float4 *       pg,
                                           float4 *       pb,
                                           const float *  x,
                                           const float *  w,
                                           const float *  z,
                                           float *        dst,
                                           float          eps) {
    const int row = blockIdx.x, t = threadIdx.x;
    if (row >= 128) {
        const int i = (row - 128) * 128 + t;
        if (i < 2048) {
            pk[i] = k[i];
        } else if (i < 2080) {
            pg[i - 2048] = g[i - 2048];
        } else if (i < 2112) {
            pb[i - 2080] = b[i - 2080];
        }
        return;
    }
    const int   tok = row >> 5, h = row & 31, idx = row * 128 + t;
    const int   src = (tok & 1) ? tok / 2 : 2 + tok / 2;
    const float a = x[idx], bias = w[t];
    const float gain             = ggml_cuda_op_sigmoid_single(z[tok * 12288 + h * 128 + t]);
    pv[src * 4096 + h * 128 + t] = v[src * 8192 + h * 128 + t];
    // The old 256-thread block had four trailing zero warps.
    __shared__ float sm[32];
    float            sum = 0.f;
    sum += a * a;
    sum               = block_reduce<block_reduce_method::SUM, 128>(sum, sm);
    const float scale = rsqrtf(sum / 128.f + eps);
    dst[idx]          = scale * a * bias * gain;
}

static __global__ void swift_commit8(const float4 * k,
                                     const float4 * v,
                                     const float4 * g,
                                     const float4 * b,
                                     float4 *       pk,
                                     float4 *       pv,
                                     float4 *       pg,
                                     float4 *       pb,
                                     int            v_stride) {
    const unsigned i = blockIdx.x * 64 + threadIdx.x;
    if (i < 4096) {
        pv[i] = v[(i >> 10) * v_stride + (i & 1023)];
    } else if (i < 6144) {
        pk[i - 4096] = k[i - 4096];
    } else if (i < 6176) {
        pg[i - 6144] = g[i - 6144];
    } else {
        pb[i - 6176] = b[i - 6176];
    }
}

// Fixed Swift verifier pattern. Reuse the stock GDN kernel and change only
// the state destination. Each lane owns its column shard for the entire
// operation. A separate kernel stores pending rows after the replay.
static int swift_replay8_try(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i) {
    static const bool enabled = [] {
        const char * f = swift_cuda_v2_setting("THUNDER_SWIFT_REPLAY8", "1");
        return f && !strcmp(f, "1");
    }();
    if (!enabled || i + 19 >= graph->n_nodes || !ctx->stream_context().concurrent_events.empty() ||
        ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA) {
        return 0;
    }
    auto **    ns    = graph->nodes + i;
    auto *     op    = ns[0];
    const auto buft  = ggml_backend_cuda_buffer_type(ctx->device);
    auto       valid = [buft](const ggml_tensor * t) {
        return t && t->buffer && t->buffer->buft == buft && t->data && !(uintptr_t(t->data) % 16) &&
               t->type == GGML_TYPE_F32;
    };
    if (!valid(op) || op->op != GGML_OP_GATED_DELTA_NET || !op->src[6] || !(op->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        (op->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_get_op_params_i32(op, 0) != 1 ||
        ggml_get_op_params_i32(op, 1) != 4 || ggml_get_op_params_i32(op, 2) != 1 || !ggml_is_contiguous(op) ||
        ggml_nelements(op) != 540672 || ggml_node_get_use_count(graph, i) != 2) {
        return 0;
    }
    const auto * out = ns[19];
    if (out->op != GGML_OP_VIEW || out->src[0] != op || out->data != op->data || !ggml_is_contiguous(out) ||
        ggml_nelements(out) != 16384) {
        return 0;
    }
    const int copies[] = { 3, 7, 11, 15, 18 };
    const int sizes[]  = { 524288, 8192, 16384, 128, 128 };
    auto **   s        = op->src;
    if (!valid(s[0]) || !valid(s[1]) || !valid(s[2]) || !valid(s[3]) || !valid(s[4]) || !valid(s[5]) || !valid(s[6]) ||
        !valid(s[7]) || !valid(s[8]) || !s[9] || !s[9]->data || s[9]->type != GGML_TYPE_I32 || s[2]->ne[0] != 128 ||
        s[2]->ne[1] != 32 || s[2]->ne[2] != 4 || s[2]->ne[3] != 1 || s[2]->nb[0] != 4 || s[2]->nb[1] != 512 ||
        (s[2]->nb[2] != 32768 && s[2]->nb[2] != 16384) || s[1]->ne[0] != 128 || s[1]->ne[1] != 16 || s[3]->ne[0] != 1 ||
        ggml_nelements(s[5]) != 524288 || !ggml_is_contiguous(s[5])) {
        return 0;
    }
    for (int j = 1, c = 0; j <= 18; ++j) {
        if (j == copies[c]) {
            ++c;
        } else if (ns[j]->op != GGML_OP_VIEW && ns[j]->op != GGML_OP_RESHAPE) {
            return 0;
        }
    }
    const ggml_tensor * d[5];
    for (int j = 0; j < 5; j++) {
        const auto * cp = ns[copies[j]];
        const auto * a  = cp->src[0];
        d[j]            = cp->src[1];
        if (cp->op != GGML_OP_CPY || !(cp->flags & GGML_TENSOR_FLAG_COMPUTE) || !valid(cp) || !valid(a) ||
            !valid(d[j]) || cp->data != d[j]->data || !ggml_is_contiguous(d[j]) || ggml_nelements(a) != sizes[j] ||
            ggml_nelements(d[j]) != sizes[j] || a->op != GGML_OP_VIEW || (j != 2 && !ggml_is_contiguous(a))) {
            return 0;
        }
        if (j == 0) {
            if (a != ns[1] || a->src[0] != op || a->data != (float *) op->data + 16384 ||
                (a->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(graph, i + 1) != 1) {
                return 0;
            }
        } else if (a->src[0] != s[j] || a->data != s[j]->data || !ggml_are_same_shape(a, s[j]) ||
                   !ggml_are_same_stride(a, s[j])) {
            return 0;
        }
        if (ggml_cuda_cpy_ranges_overlap(d[j], op)) {
            return 0;
        }
        for (int k = 0; k < j; k++) {
            if (ggml_cuda_cpy_ranges_overlap(d[j], d[k])) {
                return 0;
            }
        }
        for (int k = 0; k < 10; k++) {
            if (j == 0 && k == 5 && s[k]->data == d[j]->data) {
                continue;
            }
            if (j && k >= 6 && k <= 8) {
                continue;  // consumed before the commit kernel
            }
            if (ggml_cuda_cpy_ranges_overlap(d[j], s[k])) {
                return 0;
            }
        }
    }
    ggml_cuda_gated_delta_net_fused_cache cache{};
    cache.data        = (float *) d[0]->data;
    cache.slot_stride = 0;
    ggml_cuda_op_gated_delta_net_fused_cache(*ctx, op, cache);
    static const bool norm10 = []() {
        const char * f = swift_cuda_v2_setting("THUNDER_SWIFT_COMMIT10", "1");
        return f && !strcmp(f, "1");
    }();
    const auto commit_norm = [&]() {
        ggml_cuda_rms_norm_gated_match m;
        if (!norm10 || i + 25 >= graph->n_nodes || s[2]->nb[2] != 32768 ||
            !ggml_cuda_match_rms_norm_mul_silu_mul(graph, i + 20, m) || m.last != i + 25 ||
            ggml_get_unary_op(m.silu) != GGML_UNARY_OP_SIGMOID || m.rms_norm->src[0] != out ||
            m.mul->src[0] != m.rms_norm || m.mul2->src[0] != m.mul || m.mul2->src[1] != m.silu) {
            return false;
        }
        const auto *z = m.silu->src[0], *w = m.mul->src[1], *y = m.mul2;
        if (!valid(z) || !valid(w) || !valid(y) || !valid(out) || !ggml_is_contiguous(y) || !ggml_is_contiguous(w) ||
            ggml_nelements(w) != 128 || !ggml_are_same_shape(out, z) || !ggml_are_same_shape(out, y) ||
            z->ne[0] != 128 || z->ne[1] != 32 || z->ne[2] != 4 || z->ne[3] != 1 || z->nb[1] != 512 ||
            z->nb[2] != 49152 || w->ne[0] != 128) {
            return false;
        }
        for (const auto * p : { z, w, out }) {
            if (!swift_mm5_apart(y, p)) {
                return false;
            }
            for (int j = 0; j < 5; ++j) {
                if (!swift_mm5_apart(d[j], p)) {
                    return false;
                }
            }
        }
        for (int j = 0; j < 5; ++j) {
            if (!swift_mm5_apart(d[j], y)) {
                return false;
            }
        }
        for (int j = 1; j <= 4; ++j) {
            if (!swift_mm5_apart(s[j], y) && !(j == 2 && (float *) y->data + 4096 == s[2]->data)) {
                return false;
            }
        }
        swift_commit_norm10<<<145, 128, 0, ctx->stream()>>>(
            (const float4 *) s[1]->data, (const float *) s[2]->data, (const float4 *) s[3]->data,
            (const float4 *) s[4]->data, (float4 *) d[1]->data, (float *) d[2]->data, (float4 *) d[3]->data,
            (float4 *) d[4]->data, (const float *) out->data, (const float *) w->data, (const float *) z->data,
            (float *) y->data, ggml_get_op_params_f32(m.rms_norm, 0));
        CUDA_CHECK(cudaGetLastError());
        static const bool log = []() {
            GGML_LOG_WARN("Swift commit10: GDN pending rows + RMS gate active\n");
            return true;
        }();
        GGML_UNUSED(log);
        return true;
    };
    if (commit_norm()) {
        return 25;
    }
    swift_commit8<<<97, 64, 0, ctx->stream()>>>((const float4 *) s[1]->data, (const float4 *) s[2]->data,
                                                (const float4 *) s[3]->data, (const float4 *) s[4]->data,
                                                (float4 *) d[1]->data, (float4 *) d[2]->data, (float4 *) d[3]->data,
                                                (float4 *) d[4]->data, int(s[2]->nb[2] / 16));
    CUDA_CHECK(cudaGetLastError());
    static const bool once = [] {
        GGML_LOG_WARN("Swift replay8: direct state and grouped pending writes active\n");
        return true;
    }();
    GGML_UNUSED(once);
    return 18;
}

// The seven columns consist of three accepted history rows and four
// verification rows. One thread owns a channel across *all* rows, so the
// in-place update cannot overwrite values consumed by another thread.
template <bool Gather>
static __global__ void swift_window9(float *        hist,
                                     const int *    ids,
                                     const float *  fresh,
                                     const float4 * weight,
                                     float *        dst) {
    const int c = int(blockIdx.x * blockDim.x + threadIdx.x);
    float     v[7];
#pragma unroll
    for (int r = 0; r < 3; r++) {
        const int row = Gather ? ids[r] : r;
        v[r]          = hist[row * 8192 + c];
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
        v[r + 3] = fresh[r * 12288 + c];
    }
    const float4 h    = weight[c];
    const float  w[4] = { h.x, h.y, h.z, h.w };
#pragma unroll
    for (int r = 0; r < 7; r++) {
        hist[r * 8192 + c] = v[r];
    }
#pragma unroll
    for (int t = 0; t < 4; t++) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            s += v[t + j] * w[j];
        }
        s += 0.f;
        dst[t * 8192 + c] = ggml_cuda_op_silu_single(s);
    }
}

static int swift_window9_mode() {
    static const int mode = []() {
        const char * s = swift_cuda_v2_setting("THUNDER_SWIFT_WINDOW9", "2");
        return s && s[0] >= '1' && s[0] <= '3' && !s[1] ? int(*s - '0') : 0;
    }();
    return mode;
}

// Read the staged 64x4 projection directly when the original matrix
// has no consumers other than the two views that feed packed gating.
static bool swift_gate9_try(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int & i, swift_mm5_state & st) {
    ggml_cuda_gdn_gating_match match;
    if (!swift_gate10_match(ctx, g, i, st, match)) {
        return false;
    }
    swift_gdn6<<<1, 128, 0, ctx->stream()>>>(st.tmp.get(), st.tmp.get() + 32, (const float *) match.dt->data,
                                             (const float *) match.a->data, (float *) match.beta_out->data,
                                             (float *) match.gate_out->data);
    CUDA_CHECK(cudaGetLastError());
    st.pending               = -1;
    i                        = match.last;
    static const bool notice = []() {
        GGML_LOG_WARN("Swift gate9: direct staged gating active\n");
        return true;
    }();
    GGML_UNUSED(notice);
    return true;
}

static bool swift_window9_try(ggml_backend_cuda_context * ctx,
                              ggml_cgraph *               g,
                              int &                       i,
                              swift_mm5_state &           st,
                              int                         mode) {
    auto ** ns = g->nodes + i;
    if (i + 10 >= g->n_nodes || st.pending != -1 || mode != 1 || ns[0]->ne[0] != 8192 || ns[0]->ne[1] != 3 ||
        ns[1]->op != GGML_OP_MUL_MAT || ns[2]->op != GGML_OP_VIEW || ns[3]->op != GGML_OP_CONCAT ||
        ggml_get_op_params_i32(ns[3], 0) != 1 || ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA ||
        !ctx->stream_context().concurrent_events.empty() || ggml_cuda_fusion_disabled()) {
        return false;
    }
    auto *     rows = ns[0], *mm = ns[1], *fresh = ns[2], *cat = ns[3];
    auto *     hist = rows->src[0], *ids = rows->src[1];
    const auto buft  = ggml_backend_cuda_buffer_type(ctx->device);
    auto       valid = [buft](const ggml_tensor * t) {
        return t && t->data && t->buffer && t->buffer->buft == buft && uintptr_t(t->data) % 4 == 0;
    };
    auto mat = [&](const ggml_tensor * t, int x, int y) {
        return valid(t) && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == x && t->ne[1] == y &&
               ggml_is_matrix(t);
    };
    if (!mat(hist, 8192, 7) || !valid(ids) || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) ||
        ggml_nelements(ids) != 3 || !mat(rows, 8192, 3) || !mat(mm, 12288, 4) || !valid(fresh) ||
        fresh->type != GGML_TYPE_F32 || fresh->src[0] != mm || fresh->data != mm->data || !ggml_is_matrix(fresh) ||
        fresh->ne[0] != 8192 || fresh->ne[1] != 4 || fresh->nb[0] != 4 || fresh->nb[1] != 49152 ||
        cat->src[0] != rows || cat->src[1] != fresh || !mat(cat, 8192, 7) || ggml_node_get_use_count(g, i) != 1 ||
        ggml_node_get_use_count(g, i + 3) != 2) {
        return false;
    }
    int cp = ggml_cuda_next_real_node(g, i + 3);
    if (cp < 0 || cp > i + 9 || g->nodes[cp]->op != GGML_OP_CPY) {
        return false;
    }
    auto *copy = g->nodes[cp], *view = copy->src[0];
    if (!mat(copy, 8192, 7) || !mat(copy->src[1], 8192, 7) || !mat(view, 8192, 7) || view->op != GGML_OP_VIEW ||
        view->src[0] != cat || view->data != cat->data || copy->data != hist->data ||
        copy->src[1]->data != hist->data || ns[4] != view || ggml_node_get_use_count(g, i + 4) != 1 ||
        (view->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    const int ci = ggml_cuda_next_real_node(g, cp);
    if (ci <= cp + 1 || ci > cp + 14 || ci + 2 >= g->n_nodes ||
        !ggml_can_fuse_subgraph(g, ci, { GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY }, { ci + 2 })) {
        return false;
    }
    auto * tr = g->nodes[ci - 1], *cont = g->nodes[ci], *conv = g->nodes[ci + 1], *y = g->nodes[ci + 2];
    auto * w = conv->src[1];
    if (tr->op != GGML_OP_TRANSPOSE || tr->src[0] != cat || tr->data != cat->data ||
        (tr->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(g, ci - 1) != 1 || cont->src[0] != tr ||
        conv->src[0] != cont || y->src[0] != conv || ggml_get_unary_op(y) != GGML_UNARY_OP_SILU ||
        !mat(cont, 7, 8192) || !mat(conv, 8192, 4) || !mat(y, 8192, 4) || !mat(w, 4, 8192) || uintptr_t(w->data) % 16 ||
        !ggml_are_same_shape(tr, cont)) {
        return false;
    }
    for (auto * t : { rows, cat, copy, cont, conv, y }) {
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
        if (t != y && t != copy && (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
    }
    for (auto * t : { mm, ids, w }) {
        if (!swift_mm5_apart(hist, t) || !swift_mm5_apart(y, t)) {
            return false;
        }
    }
    if (!swift_mm5_apart(hist, y) || !swift_mm5_apart(ids, mm) || !swift_mm5_apart(w, mm)) {
        return false;
    }
    int mi = i + 1;
    if (!swift_mm5_try(ctx, g, mi, st, mode)) {
        return false;
    }
    GGML_ASSERT(mi == i + 1 && st.pending > ci + 2);
    if (swift_window13_mode() && ci + 15 < g->n_nodes && st.pending == ci + 9 && g->nodes[ci + 3]->op == GGML_OP_VIEW &&
        g->nodes[ci + 3]->src[0] == y && g->nodes[ci + 4]->op == GGML_OP_RMS_NORM &&
        g->nodes[ci + 4]->src[0] == g->nodes[ci + 3] && (g->nodes[ci + 4]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        const swift_window13_src win{ hist, ids, mm, w };
        if (swift_qknorm8_try(ctx, g, ci + 4, &st, &win)) {
            i = ci + 15;
            return true;
        }
    }

    const int threads = 32 << (swift_window9_mode() - 1);
    swift_window9<true><<<8192 / threads, threads, 0, ctx->stream()>>>((float *) hist->data, (const int *) ids->data,
                                                                       (const float *) fresh->data,
                                                                       (const float4 *) w->data, (float *) y->data);
    CUDA_CHECK(cudaGetLastError());
    i                        = ci + 2;
    static const bool notice = []() {
        GGML_LOG_WARN("Swift window9: gathered in-place convolution active\n");
        return true;
    }();
    GGML_UNUSED(notice);
    return true;
}

// Four tap, dilation-three Swift PLE convolution. Merge the layout
// conversions only for the exact shape with four tokens. Keep every
// original FP32 multiply and add separate, including the first product.
static __global__ void swift_ple9(const float * __restrict__ cols,
                                  const half * __restrict__ w,
                                  float * __restrict__ y) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    float     weight[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        weight[j] = __half2float(w[c * 4 + j]);
    }
    float x[13];
#pragma unroll
    for (int i = 0; i < 13; i++) {
        x[i] = cols[8192 * i + c];
    }
#pragma unroll
    for (int t = 0; t < 4; t++) {
        float p = __fmul_rn(x[t], weight[0]);
#pragma unroll
        for (int j = 1; j < 4; j++) {
            p = __fadd_rn(p, __fmul_rn(x[t + 3 * j], weight[j]));
        }
        y[t * 8192 + c] = ggml_cuda_op_silu_single(p);
    }
}

static bool swift_ple9_try(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int pos) {
    static const bool enabled = []() {
        const char * s = swift_cuda_v2_setting("THUNDER_SWIFT_PLE9", "1");
        return s && !strcmp(s, "1");
    }();
    if (!enabled || pos + 37 >= g->n_nodes || ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA ||
        !ctx->stream_context().concurrent_events.empty()) {
        return false;
    }
    auto **    ns   = g->nodes + pos;
    auto *     cont = ns[0], *tr = cont->src[0];
    const auto buft = ggml_backend_cuda_buffer_type(ctx->device);
    auto       mat  = [buft](const ggml_tensor * t, int x, int y, ggml_type type = GGML_TYPE_F32) {
        return t && t->buffer && t->buffer->buft == buft && t->data && t->type == type && t->ne[0] == x &&
               t->ne[1] == y && ggml_is_matrix(t) && ggml_is_contiguous(t);
    };
    if (!mat(cont, 13, 8192) || !tr || tr->op != GGML_OP_TRANSPOSE || !mat(tr->src[0], 8192, 13) ||
        tr->data != tr->src[0]->data || tr->nb[0] != 32768 || tr->nb[1] != 4 || ggml_node_get_use_count(g, pos) != 4) {
        return false;
    }
    auto *x = tr->src[0], *y = ns[37], *w = ns[4]->src[0];
    if (!mat(w, 4, 8192, GGML_TYPE_F16) || w->op != GGML_OP_NONE || !mat(y, 8192, 4) || !swift_mm5_apart(x, y) ||
        !swift_mm5_apart(w, y) || !swift_mm5_apart(x, w) ||
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    for (int j = 0; j <= 37; j++) {
        if (!(ns[j]->flags & GGML_TENSOR_FLAG_COMPUTE) || (j < 37 && (ns[j]->flags & GGML_TENSOR_FLAG_OUTPUT)) ||
            (j > 0 && j < 37 && ggml_node_get_use_count(g, pos + j) != (ns[j]->op == GGML_OP_CPY ? 2 : 1))) {
            return false;
        }
    }
    int           k   = 1;
    ggml_tensor * acc = nullptr;
    for (int j = 0; j < 4; j++) {
        auto ** p = ns + k;
        if (p[0]->op != GGML_OP_VIEW || p[0]->src[0] != cont || p[0]->nb[0] != 4 || p[0]->nb[1] != 52 ||
            p[0]->data != (float *) cont->data + 3 * j || p[1]->op != GGML_OP_TRANSPOSE || p[1]->src[0] != p[0] ||
            p[2]->op != GGML_OP_CONT || p[2]->src[0] != p[1] || !mat(p[2], 8192, 4) || p[3]->op != GGML_OP_VIEW ||
            p[3]->src[0] != w || p[3]->data != (half *) w->data + j || p[3]->nb[0] != 2 || p[3]->nb[1] != 8 ||
            p[4]->op != GGML_OP_CONT || p[4]->src[0] != p[3] || !mat(p[4], 1, 8192, GGML_TYPE_F16) ||
            p[5]->op != GGML_OP_RESHAPE || p[5]->src[0] != p[4] || !mat(p[5], 8192, 1, GGML_TYPE_F16) ||
            p[6]->op != GGML_OP_CPY || p[6]->src[0] != p[5] || p[6]->src[1] != p[6] || p[6]->view_src ||
            !mat(p[6], 8192, 1) || p[7]->op != GGML_OP_MUL || p[7]->src[0] != p[2] || p[7]->src[1] != p[6] ||
            !mat(p[7], 8192, 4)) {
            return false;
        }
        k += 8;
        if (j > 0) {
            if (ns[k]->op != GGML_OP_ADD || ns[k]->src[0] != acc || ns[k]->src[1] != p[7] || !mat(ns[k], 8192, 4)) {
                return false;
            }
            k++;
        }
        acc = ns[k - 1];
    }
    if (ns[36]->op != GGML_OP_UNARY || ggml_get_unary_op(ns[36]) != GGML_UNARY_OP_SILU || ns[36]->src[0] != acc ||
        !mat(ns[36], 8192, 4) || y->op != GGML_OP_CONT || y->src[0] != ns[36]) {
        return false;
    }
    swift_ple9<<<128, 64, 0, ctx->stream()>>>((const float *) x->data, (const half *) w->data, (float *) y->data);
    CUDA_CHECK(cudaGetLastError());
    static const bool once = []() {
        GGML_LOG_WARN("Swift PLE9: direct four-tap convolution active\n");
        return true;
    }();
    GGML_UNUSED(once);
    return true;
}
