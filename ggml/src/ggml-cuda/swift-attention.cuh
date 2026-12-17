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

// As in rope.cu, including YaRN arithmetic and position mapping.
struct swift_corr12 {
    float v[2];
};

struct swift_section12 {
    int v[4];
};

static __device__ float swift_yarn12_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
template <bool forward>
static __device__ void swift_yarn12(const float        theta_extrap,
                                    const float        freq_scale,
                                    const swift_corr12 corr_dims,
                                    const int64_t      i0,
                                    const float        ext_factor,
                                    float              mscale,
                                    float &            cos_theta,
                                    float &            sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta        = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = swift_yarn12_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta          = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

static __device__ __forceinline__ int swift_sector12(const int             iw,
                                                     const int             channel,
                                                     const int             nchannels,
                                                     const swift_section12 sections,
                                                     const bool            is_imrope) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (iw / 2) % sect_dims;

    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
            return channel + nchannels * 1;
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
            return channel + nchannels * 2;
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
            return channel;
        } else {
            return channel + nchannels * 3;
        }
    } else {
        if (sector < sections.v[0]) {
            return channel;
        } else if (sector < sec_w) {
            return channel + nchannels * 1;
        } else if (sector < sec_w + sections.v[2]) {
            return channel + nchannels * 2;
        } else {
            return channel + nchannels * 3;
        }
    }
}

// One CTA per Q or K head, and one warp per 64-element V row.
// Match norm.cu's 128-thread float4 reduction and rope.cu's IMRoPE
// including its offset, section selection and optional YaRN interpolation.
struct swift_rope12_params {
    int             dims, offset;
    float           freq_scale, ext, attn, theta;
    swift_corr12    corr;
    swift_section12 sections;
    bool            interleaved;
};

template <int Tokens>
static __device__ __forceinline__ void swift_rope12(float *                     s,
                                                    const int32_t *             pos,
                                                    const swift_rope12_params & p,
                                                    int                         token,
                                                    int                         tid) {
    if (tid >= p.dims / 2) {
        return;
    }
    const int   iw         = 2 * tid;
    const int   pi         = swift_sector12(iw, token, Tokens, p.sections, p.interleaved);
    const float theta_base = pos[pi] * powf(p.theta, iw / 2.0f);
    float       c, sn;
    swift_yarn12<true>(theta_base, p.freq_scale, p.corr, iw, p.ext, p.attn, c, sn);
    const int   i = p.offset + tid;
    const float a = s[i], b = s[i + p.dims / 2];
    s[i]              = a * c - b * sn;
    s[i + p.dims / 2] = a * sn + b * c;
}

template <int Tokens>
static __global__ void swift_preattn12(const float *       q,
                                       const float *       k,
                                       const float *       v,
                                       const float4 *      gq,
                                       const float4 *      gk,
                                       const int32_t *     pos,
                                       const int64_t *     ik,
                                       const int64_t *     iv,
                                       float *             out,
                                       block_q8_0 *        ck,
                                       block_q8_0 *        cv,
                                       float               epsq,
                                       float               epsk,
                                       swift_rope12_params p) {
    const int id   = blockIdx.x;
    const int lane = threadIdx.x, warp = threadIdx.y, tid = 32 * warp + lane;
    static_assert(Tokens == 1 || Tokens == 4);
    constexpr int qrows = 16 * Tokens, qkrows = 18 * Tokens;
    if (id >= qkrows) {
        const int row = (id - qkrows) * 4 + warp;
        float     z[2];
        swift_attn11_rot<64>(v + row * 64, z);
        auto * dst = cv + 16 * iv[row / 8] + 2 * (row & 7);
        swift_attn11_store(z[0], dst);
        swift_attn11_store(z[1], dst + 1);
        return;
    }
    const bool       key   = id >= qrows;
    const int        row   = key ? id - qrows : id;
    const int        token = key ? row / 2 : row / 16;
    const float4 *   x     = (const float4 *) (key ? k + row * 256 : q + row * 512);
    const float4 *   g     = key ? gk : gq;
    __shared__ float sums[4];
    __shared__ __align__(16) float s[256];
    float                          sum = 0.f;
    float4                         a = {}, gm = {};
    if (tid < 64) {
        a  = x[tid];
        gm = g[tid];
        sum += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    sum = warp_reduce_sum<32>(sum);
    if (!lane) {
        sums[warp] = sum;
    }
    __syncthreads();
    sum = warp_reduce_sum<32>(lane < 4 ? sums[lane] : 0.f);
    if (tid < 64) {
        const float f       = rsqrtf(sum / 256.f + (key ? epsk : epsq));
        ((float4 *) s)[tid] = make_float4(f * a.x * gm.x, f * a.y * gm.y, f * a.z * gm.z, f * a.w * gm.w);
    }
    __syncthreads();
    swift_rope12<Tokens>(s, pos, p, token, tid);
    __syncthreads();
    if (warp) {
        return;
    }
    float z[8];
    swift_attn11_rot<256>(s, z);
    if (key) {
        auto * dst = ck + 16 * ik[token] + 8 * (row & 1);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            swift_attn11_store(z[j], dst + j);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            out[row * 256 + j * 32 + lane] = z[j];
        }
    }
}

void swift_eh13_mul(ggml_backend_cuda_context &, const ggml_tensor *, const half *, ggml_tensor *);

static __global__ void swift_eh13(const float4 * em,
                                  const float4 * eh,
                                  const int *    ids,
                                  const float4 * eg,
                                  const float4 * hg,
                                  half2 *        dst,
                                  float          eps1,
                                  float          eps2) {
    const int        tid = threadIdx.x, t = blockIdx.x / 8, r = blockIdx.x / 2 % 4;
    const bool       h = blockIdx.x & 1;
    const float4     v = h ? eh[(ids[t] * 4 + r) * 512 + tid] : em[t * 512 + tid];
    const float4     g = h ? hg[r * 512 + tid] : eg[tid];
    __shared__ float sm[32];
    float            sum = 0.f;
    sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    sum           = block_reduce<block_reduce_method::SUM, 512>(sum, sm);
    const float f = rsqrtf(sum / 2048.f + (h ? eps2 : eps1));
    half2 *     o = dst + (blockIdx.x * 512 + tid) * 2;
    o[0]          = __floats2half2_rn(f * v.x * g.x, f * v.y * g.y);
    o[1]          = __floats2half2_rn(f * v.z * g.z, f * v.w * g.w);
}

static bool swift_eh13_try(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int pos) {
    static const bool enabled = []() {
        const char *f = swift_cuda_v21_setting("THUNDER_SWIFT_EH13", "1"),
                   *d = swift_cuda_v21_setting("THUNDER_SWIFT_Q512", "2");
        return f && !strcmp(f, "1") && d && !strcmp(d, "2");
    }();
    if (!enabled || pos + 10 >= g->n_nodes || ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA ||
        !ctx->stream_context().concurrent_events.empty()) {
        return false;
    }
    auto ** n = g->nodes + pos;
    if (n[3]->op != GGML_OP_REPEAT || n[8]->op != GGML_OP_CONCAT) {
        return false;
    }
    const ggml_op ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL,     GGML_OP_RESHAPE,  GGML_OP_REPEAT,
                            GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL,
                            GGML_OP_CONCAT,   GGML_OP_RESHAPE, GGML_OP_MUL_MAT };
    for (int j = 0; j <= 10; j++) {
        if (n[j]->op != ops[j] || !(n[j]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
        if (j != 10 && ((n[j]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(g, pos + j) != 1)) {
            return false;
        }
        if (j != 0 && j != 4 && n[j]->src[j == 8 || j == 10] != n[j - 1]) {
            return false;
        }
        if (ops[j] == GGML_OP_RESHAPE && n[j]->data != n[j - 1]->data) {
            return false;
        }
    }
    const auto buft  = ggml_backend_cuda_buffer_type(ctx->device);
    auto       valid = [&](const ggml_tensor * t, ggml_type type) {
        return t && t->buffer && t->buffer->buft == buft && t->type == type && t->data && ggml_is_contiguous(t) &&
               !(uintptr_t(t->data) % 16);
    };
    auto f32 = [&](const ggml_tensor * t, int d, int h = 1, int b = 1) {
        return valid(t, GGML_TYPE_F32) && t->ne[0] == d && t->ne[1] == h && t->ne[2] == b && t->ne[3] == 1;
    };
    const int m = n[0]->ne[1];
    if ((m != 1 && m != 4) || n[8]->src[0] != n[3] || ggml_get_op_params_i32(n[8], 0) != 0) {
        return false;
    }
    auto *x = n[0]->src[0], *h = n[4]->src[0], *ids = n[4]->src[1], *e = n[1]->src[1], *y = n[7]->src[1],
         *w = n[10]->src[0];
    if (!f32(x, 2048, m) || !f32(e, 2048) || !f32(y, 2048, 4) || !valid(h, GGML_TYPE_F32) || h->ne[0] != 8192 ||
        h->ne[2] != 1 || h->ne[3] != 1 || !valid(ids, GGML_TYPE_I32) || ggml_nelements(ids) != m ||
        !valid(w, GGML_TYPE_Q5_K) || w->ne[0] != 4096 || w->ne[1] != 2048 || ggml_nrows(w) != 2048 ||
        !ggml_cuda_q4k_skinny_is_repacked(w)) {
        return false;
    }
    if (!f32(n[0], 2048, m) || !f32(n[1], 2048, m) || !f32(n[2], 2048, 1, m) || !f32(n[3], 2048, 4, m) ||
        !f32(n[4], 8192, m) || !f32(n[5], 2048, 4, m) || !f32(n[6], 2048, 4, m) || !f32(n[7], 2048, 4, m) ||
        !f32(n[8], 4096, 4, m) || !f32(n[9], 4096, 4 * m) || !f32(n[10], 2048, 4 * m)) {
        return false;
    }
    ggml_cuda_pool_alloc<half> packed(ctx->pool(), 4096 * 4 * m);
    swift_eh13<<<8 * m, 512, 0, ctx->stream()>>>((const float4 *) x->data, (const float4 *) h->data,
                                                 (const int *) ids->data, (const float4 *) e->data,
                                                 (const float4 *) y->data, (half2 *) packed.get(),
                                                 ggml_get_op_params_f32(n[0], 0), ggml_get_op_params_f32(n[6], 0));
    swift_eh13_mul(*ctx, w, packed.get(), n[10]);
    CUDA_CHECK(cudaGetLastError());
    if (m == 1) {
        static bool first = []() {
            GGML_LOG_WARN("Swift eh13: single-row MTP input active\n");
            return true;
        }();
        GGML_UNUSED(first);
    } else {
        static bool first = []() {
            GGML_LOG_WARN("Swift eh13: four-row MTP input active\n");
            return true;
        }();
        GGML_UNUSED(first);
    }
    return true;
}

static bool swift_preattn12_try(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int pos) {
    static const bool enabled = []() {
        const char * f = swift_cuda_v21_setting("THUNDER_SWIFT_PREATTN12", "1");
        return f && !strcmp(f, "1");
    }();
    if (!enabled || pos + 20 >= g->n_nodes || ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA ||
        !ctx->stream_context().concurrent_events.empty()) {
        return false;
    }
    auto ** n = g->nodes + pos;
    if (n[1]->op != GGML_OP_MUL || n[2]->op != GGML_OP_ROPE) {
        return false;
    }
    const ggml_op ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL,      GGML_OP_ROPE,    GGML_OP_RESHAPE,  GGML_OP_MUL_MAT,
                            GGML_OP_RESHAPE,  GGML_OP_RESHAPE,  GGML_OP_RESHAPE, GGML_OP_MUL_MAT,  GGML_OP_RESHAPE,
                            GGML_OP_RESHAPE,  GGML_OP_RMS_NORM, GGML_OP_MUL,     GGML_OP_ROPE,     GGML_OP_RESHAPE,
                            GGML_OP_MUL_MAT,  GGML_OP_RESHAPE,  GGML_OP_VIEW,    GGML_OP_SET_ROWS, GGML_OP_VIEW,
                            GGML_OP_SET_ROWS };
    const auto    buft  = ggml_backend_cuda_buffer_type(ctx->device);
    auto          valid = [&](const ggml_tensor * t, ggml_type type) {
        return t && t->buffer && t->buffer->buft == buft && t->type == type && t->data;
    };
    auto f32 = [&](const ggml_tensor * t, int d, int h = 1, int b = 1) {
        return valid(t, GGML_TYPE_F32) && t->ne[0] == d && t->ne[1] == h && t->ne[2] == b && t->ne[3] == 1 &&
               ggml_is_contiguous(t) && !(uintptr_t(t->data) % 16);
    };
    for (int j = 0; j <= 20; ++j) {
        if (n[j]->op != ops[j] || !(n[j]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
        if (j != 4 && j != 5 && j != 18 && j != 20 &&
            ((n[j]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(g, pos + j) != 1)) {
            return false;
        }
        if (j == 0 || j == 6 || j == 10) {
            continue;
        }
        auto * src = j == 19 ? n[9] : n[j - 1];
        if (n[j]->src[ops[j] == GGML_OP_MUL_MAT ? 1 : 0] != src) {
            return false;
        }
        if ((ops[j] == GGML_OP_RESHAPE || ops[j] == GGML_OP_VIEW) && n[j]->data != src->data) {
            return false;
        }
    }
    auto *q = n[0]->src[0], *k = n[10], *v = n[6], *gq = n[1]->src[1], *gk = n[12]->src[1], *positions = n[2]->src[1];
    static const bool mtp13 = []() {
        const char * f = swift_cuda_v21_setting("THUNDER_SWIFT_PREMTP13", "1");
        return f && !strcmp(f, "1");
    }();
    if (!valid(q, GGML_TYPE_F32) || (q->ne[2] != 4 && !(mtp13 && q->ne[2] == 1))) {
        return false;
    }
    const int nt = int(q->ne[2]);
    if (q->ne[0] != 256 || q->ne[1] != 16 || q->ne[3] != 1 || q->nb[0] != 4 || q->nb[1] != 2048 || q->nb[2] != 32768 ||
        uintptr_t(q->data) % 16 || !f32(k, 256, 2, nt) || !f32(v, 256, 2, nt) || !f32(gq, 256) || !f32(gk, 256) ||
        !valid(positions, GGML_TYPE_I32) || ggml_nelements(positions) != 4 * nt || !ggml_is_contiguous(positions) ||
        n[13]->src[1] != positions || n[2]->src[2] || n[13]->src[2] ||
        memcmp(n[2]->op_params, n[13]->op_params, 16 * sizeof(int32_t))) {
        return false;
    }
    if (!f32(n[1], 256, 16, nt) || !f32(n[2], 256, 16, nt) || !f32(n[3], 256, 16 * nt) || !f32(n[4], 256, 16 * nt) ||
        !f32(n[5], 256, 16, nt) || !f32(n[7], 64, 8 * nt) || !f32(n[8], 64, 8 * nt) || !f32(n[9], 256, 2, nt) ||
        !f32(n[12], 256, 2, nt) || !f32(n[13], 256, 2, nt) || !f32(n[14], 256, 2 * nt) || !f32(n[15], 256, 2 * nt) ||
        !f32(n[16], 256, 2, nt) || !f32(n[17], 512, nt) || !f32(n[19], 512, nt)) {
        return false;
    }
    for (int j : { 4, 8, 15 }) {
        if (!ggml_cuda_op_mul_mat_use_fwht(n[j])) {
            return false;
        }
    }
    for (int j : { 18, 20 }) {
        auto *t = n[j], *ids = t->src[1];
        if (!valid(t, GGML_TYPE_Q8_0) || !ggml_is_matrix(t) || t->ne[0] != 512 || !ggml_is_contiguous(t) ||
            !valid(ids, GGML_TYPE_I64) || ggml_nelements(ids) != nt || !ggml_is_contiguous(ids)) {
            return false;
        }
    }
    auto *out = n[4], *ck = n[18], *cv = n[20], *ik = ck->src[1], *iv = cv->src[1];
    for (auto * dst : { out, ck, cv }) {
        for (auto * src : { q, k, v, gq, gk, positions, ik, iv }) {
            if (ggml_cuda_cpy_ranges_overlap(dst, src)) {
                return false;
            }
        }
    }
    if (ggml_cuda_cpy_ranges_overlap(out, ck) || ggml_cuda_cpy_ranges_overlap(out, cv) ||
        ggml_cuda_cpy_ranges_overlap(ck, cv)) {
        return false;
    }
    const auto *        r    = n[2];
    const int           mode = ggml_get_op_params_i32(r, 2);
    swift_rope12_params p    = {};
    p.dims                   = ggml_get_op_params_i32(r, 1);
    p.offset                 = ggml_get_op_params_i32(r, 15);
    if ((mode != GGML_ROPE_TYPE_IMROPE && mode != GGML_ROPE_TYPE_MROPE) || p.dims <= 0 || p.dims > 256 ||
        p.offset < 0 || p.offset > 256 - p.dims || ((p.offset | p.dims) & 1)) {
        return false;
    }
    p.interleaved = mode == GGML_ROPE_TYPE_IMROPE;
    memcpy(p.sections.v, r->op_params + 11, 4 * sizeof(int32_t));
    if (p.sections.v[0] + p.sections.v[1] + p.sections.v[2] + p.sections.v[3] <= 0) {
        return false;
    }
    const float freq_base = ggml_get_op_params_f32(r, 5);
    p.freq_scale          = ggml_get_op_params_f32(r, 6);
    p.ext                 = ggml_get_op_params_f32(r, 7);
    p.attn                = ggml_get_op_params_f32(r, 8);
    p.theta               = powf(freq_base, -2.0f / p.dims);
    ggml_rope_yarn_corr_dims(p.dims, ggml_get_op_params_i32(r, 4), freq_base, ggml_get_op_params_f32(r, 9),
                             ggml_get_op_params_f32(r, 10), ggml_rope_get_truncate(r), p.corr.v);
    if (nt == 1) {
        swift_preattn12<1><<<20, dim3(32, 4), 0, ctx->stream()>>>(
            (const float *) q->data, (const float *) k->data, (const float *) v->data, (const float4 *) gq->data,
            (const float4 *) gk->data, (const int32_t *) positions->data, (const int64_t *) ik->data,
            (const int64_t *) iv->data, (float *) out->data, (block_q8_0 *) ck->data, (block_q8_0 *) cv->data,
            ggml_get_op_params_f32(n[0], 0), ggml_get_op_params_f32(n[11], 0), p);
        static const bool notice13 = []() {
            GGML_LOG_WARN("Swift premtp13: one-token Q/K norm, rotary and KV scatter active\n");
            return true;
        }();
        GGML_UNUSED(notice13);
    } else {
        swift_preattn12<4><<<80, dim3(32, 4), 0, ctx->stream()>>>(
            (const float *) q->data, (const float *) k->data, (const float *) v->data, (const float4 *) gq->data,
            (const float4 *) gk->data, (const int32_t *) positions->data, (const int64_t *) ik->data,
            (const int64_t *) iv->data, (float *) out->data, (block_q8_0 *) ck->data, (block_q8_0 *) cv->data,
            ggml_get_op_params_f32(n[0], 0), ggml_get_op_params_f32(n[11], 0), p);
    }
    CUDA_CHECK(cudaGetLastError());
    static const bool notice = []() {
        GGML_LOG_WARN("THUNDER_SWIFT_PREATTN12=1: Q/K norm, M-RoPE, three rotations and KV scatter active\n");
        return true;
    }();
    GGML_UNUSED(notice);
    return true;
}

bool swift_attn13_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const float * gate, float * out, int mode);

static bool swift_attn13_try(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int pos) {
    static const int mode = []() {
        const char *s = swift_cuda_v21_setting("THUNDER_SWIFT_ATTN13", "1"),
                   *t = swift_cuda_v2_setting("THUNDER_SWIFT_ATTN11", "3");
        return s && s[0] >= '1' && s[0] <= '2' && !s[1] && t && (atoi(t) & 2) ? int(*s - '0') : 0;
    }();
    if (!mode || pos + 8 >= g->n_nodes || !ctx->stream_context().concurrent_events.empty() ||
        ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA) {
        return false;
    }
    auto **    n     = g->nodes + pos;
    const auto buft  = ggml_backend_cuda_buffer_type(ctx->device);
    auto       valid = [&](const ggml_tensor * t, ggml_type type) {
        return t && t->buffer && t->buffer->buft == buft && t->type == type && t->data;
    };
    for (int j = 0; j <= 8; j++) {
        if (!valid(n[j], GGML_TYPE_F32) || !(n[j]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
        if (j != 8 && ((n[j]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(g, pos + j) != 1)) {
            return false;
        }
    }
    const auto * a = n[5];
    if (n[1]->op != GGML_OP_RESHAPE || n[2]->op != GGML_OP_RESHAPE || n[3]->op != GGML_OP_MUL_MAT ||
        n[4]->op != GGML_OP_RESHAPE || n[5]->op != GGML_OP_VIEW || n[6]->op != GGML_OP_CONT ||
        n[7]->op != GGML_OP_UNARY || ggml_get_unary_op(n[7]) != GGML_UNARY_OP_SIGMOID || n[8]->op != GGML_OP_MUL ||
        !ggml_cuda_op_mul_mat_use_fwht(n[3]) || n[1]->src[0] != n[0] || n[2]->src[0] != n[1] || n[3]->src[1] != n[2] ||
        n[4]->src[0] != n[3] || n[6]->src[0] != a || n[7]->src[0] != n[6] || n[8]->src[0] != n[4] ||
        n[8]->src[1] != n[7] || n[1]->data != n[0]->data || n[2]->data != n[0]->data || n[4]->data != n[3]->data) {
        return false;
    }
    static const bool mtp13 = []() {
        const char * s = swift_cuda_v21_setting("THUNDER_SWIFT_OUTMTP13", "1");
        return s && !strcmp(s, "1");
    }();
    if (n[0]->ne[2] != 4 && !(mtp13 && n[0]->ne[2] == 1)) {
        return false;
    }
    const int nt = int(n[0]->ne[2]);
    auto **   s  = n[0]->src;
    if (!valid(s[0], GGML_TYPE_F32) || !valid(s[1], GGML_TYPE_Q8_0) || !valid(s[2], GGML_TYPE_Q8_0) ||
        !valid(s[3], GGML_TYPE_I32) || !ggml_cuda_qsa_attn_supported(ctx->device, n[0]) ||
        !ggml_are_same_shape(s[0], n[0]) || !ggml_are_same_shape(s[1], s[2]) || n[0]->ne[0] != 256 ||
        n[0]->ne[1] != 16 || n[0]->ne[3] != 1 || !ggml_is_contiguous(n[0]) || s[3]->ne[1] != nt ||
        !ggml_is_matrix(s[3]) || !ggml_is_matrix(n[2]) || n[2]->ne[0] != 64 || n[2]->ne[1] != 64 * nt ||
        a->ne[0] != 256 || a->ne[1] != 16 || a->ne[2] != nt || a->ne[3] != 1 || a->nb[0] != 4 || a->nb[1] != 2048 ||
        a->nb[2] != 32768) {
        return false;
    }
    for (int j : { 1, 4, 6, 7, 8 }) {
        if (!ggml_is_matrix(n[j]) || n[j]->ne[0] != 4096 || n[j]->ne[1] != nt || !ggml_is_contiguous(n[j])) {
            return false;
        }
    }
    if (!swift_mm5_apart(a, n[0]) || !swift_mm5_apart(a, n[8]) ||
        (n[0]->data != n[8]->data && !swift_mm5_apart(n[0], n[8]))) {
        return false;
    }
    if (!swift_attn13_launch(*ctx, n[0], (const float *) a->data, (float *) n[8]->data, mode)) {
        return false;
    }
    if (nt == 1) {
        static const bool mtpnotice = []() {
            GGML_LOG_WARN("Swift outmtp13: one-token QSA merge + rotation + gate active\n");
            return true;
        }();
        GGML_UNUSED(mtpnotice);
    }
    static const bool notice = []() {
        GGML_LOG_WARN("Swift attn13: QSA merge + rotation + gate active\n");
        return true;
    }();
    GGML_UNUSED(notice);
    return true;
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
