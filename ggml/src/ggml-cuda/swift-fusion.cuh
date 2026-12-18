#pragma once

// HC down-inject contains 256 gate inputs and 4 future residual coefficients.
// Keep the full scale output alive. Use the same FP32 SiLU and half rounding
// as unary.cu and convert.cu before the unmodified Q8_0 projection.
static __global__ void swift_hc_act4(const float * raw, float * scaled, half * h, float sc, float bias) {
    const int   k           = threadIdx.x;
    const int   i           = blockIdx.x * 260 + k;
    const float v           = sc * raw[i] + bias;
    scaled[i]               = v;
    h[blockIdx.x * 256 + k] = __float2half_rn(ggml_cuda_op_silu_single(v));
    if (k < 4) {
        scaled[i + 256] = sc * raw[i + 256] + bias;
    }
}

// 4 consecutive values per thread, 512 threads in the same row, identical
// grouping and block reduction to norm.cu rms_norm_f32<float,512,1,true,true>.
template <bool Norm>
static __global__ void swift_hc_post4(const float4 * x,
                                      const float4 * res,
                                      const float *  inj,
                                      float4 *       out,
                                      int            ld,
                                      float          factor,
                                      float          bias,
                                      const float4 * gamma,
                                      float4 *       norm,
                                      float          eps) {
    const int    r  = blockIdx.x;
    const int    t  = blockIdx.y;
    const int    c  = threadIdx.x;
    const int    o  = (4 * t + r) * 512 + c;
    const float  p  = factor * ggml_cuda_op_sigmoid_single(inj[t * ld + r]) + bias;
    const float4 xv = x[t * 512 + c], rv = res[o];
    float4       v = make_float4(xv.x * p + rv.x, xv.y * p + rv.y, xv.z * p + rv.z, xv.w * p + rv.w);
    out[o]         = v;
    if constexpr (Norm) {
        const float4     g = gamma[r * 512 + c];
        __shared__ float sm[32];
        float            tmp = 0.f;
        tmp += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        tmp               = block_reduce<block_reduce_method::SUM, 512>(tmp, sm);
        const float scale = rsqrtf(tmp / 2048.f + eps);
        norm[o]           = make_float4(scale * v.x * g.x, scale * v.y * g.y, scale * v.z * g.z, scale * v.w * g.w);
    }
}

static int swift_hc7_mode() {
    static const int mode = []() {
        const char * s = swift_cuda_setting("THUNDER_SWIFT_HC7", "7");
        return s && s[0] >= '1' && s[0] <= '7' && s[1] == 0 ? int(s[0] - '0') : 0;
    }();
    return mode;
}

// The verifier keeps hc_inject (a view of the last 4 of 260 rows)
// until the next HC post. Its address can be reused by the post's result.
// Preserve only those 16 values in the down kernel. Lifetime is confined
// to this graph traversal, using exactly the same stream as the producer.
struct swift_hc9_state {
    ggml_cuda_pool_alloc<float> mirror;
    swift_pair11                pair;
    const ggml_tensor *         producer = nullptr;
    int                         pos      = -1;

    explicit swift_hc9_state(ggml_backend_cuda_context * ctx, ggml_cgraph * cg) {
        static const bool enabled = []() {
            const char * s = swift_cuda_v2_setting("THUNDER_SWIFT_HC9", "1");
            return s && !strcmp(s, "1");
        }();
        if (!enabled || cg->n_nodes < 16 || swift_hc7_mode() != 7 || !ctx->stream_context().concurrent_events.empty() ||
            ggml_cuda_fusion_disabled() || ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA) {
            return;
        }
        for (int j = 0; j < cg->n_nodes; ++j) {
            const auto * t = cg->nodes[j];
            if (t->op == GGML_OP_DSV4_HC_POST && t->ne[0] == 2048 && t->ne[1] == 4 && t->ne[2] == 4) {
                // The preceding graph may have been destroyed. Do not let
                // the pool growth log dereference its old thread-local node.
                ggml_cuda_cur_node = t;
                mirror.alloc(ctx->pool(), 4 * 260);
                break;
            }
        }
    }

    bool valid(ggml_cgraph * cg, int i, const ggml_tensor * inj) {
        if (!producer || !mirror.get() || pos < 0 || pos >= i || cg->nodes[pos] != producer || !inj ||
            inj->op != GGML_OP_VIEW || inj->src[0] != producer || inj->data != (const float *) producer->data + 256 ||
            inj->nb[0] != 4 || inj->nb[1] != 1040 || inj->type != GGML_TYPE_F32 || inj->ne[0] != 4 || inj->ne[1] != 4 ||
            inj->ne[2] != 1 || inj->ne[3] != 1) {
            return false;
        }
        // The normal HC_POST guards check the view shape. Also reject
        // an intervening operation that could have changed the coefficients.
        for (int j = pos + 1; j < i; ++j) {
            const auto * t = cg->nodes[j];
            if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
                t->op == GGML_OP_TRANSPOSE || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                continue;
            }
            if (!t->data || ggml_cuda_cpy_ranges_overlap(t, inj)) {
                return false;
            }
        }
        return true;
    }
};

static int swift_hc6_try(ggml_backend_cuda_context * ctx,
                         ggml_cgraph *               cg,
                         int                         i,
                         swift_hc9_state &           hc9,
                         const ggml_tensor *         inj  = nullptr,
                         float                       k    = 0.f,
                         float                       bias = 0.f);
void       swift_hc7_down(const void *       w,
                          const block_q8_1 * q,
                          float *            scaled,
                          half *             h,
                          float              sc,
                          float              bias,
                          cudaStream_t       stream,
                          float *            mirror);

static int swift_fuse_hc4(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i, swift_hc9_state & hc9) {
    static const int mode = []() {
        const char * f = swift_cuda_setting("THUNDER_SWIFT_FUSE4", "3");
        return f ? atoi(f) : 0;
    }();
    if (!mode || !ctx->stream_context().concurrent_events.empty() ||
        ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA) {
        return 0;
    }
    auto ** ns   = cg->nodes;
    auto *  node = ns[i];
    auto    cont = [](const ggml_tensor * t, int a, int b, int c = 1) {
        return t && t->type == GGML_TYPE_F32 && t->ne[0] == a && t->ne[1] == b && t->ne[2] == c && t->ne[3] == 1 &&
               ggml_is_contiguous(t) && t->data && (uintptr_t) t->data % 16 == 0;
    };
    auto apart = [](const ggml_tensor * a, const ggml_tensor * b) {
        return (uintptr_t) a->data + ggml_nbytes(a) <= (uintptr_t) b->data ||
               (uintptr_t) b->data + ggml_nbytes(b) <= (uintptr_t) a->data;
    };
    if ((mode & 1) && node->op == GGML_OP_SCALE && cont(node, 260, 4) && cont(node->src[0], 260, 4)) {
        int j = ggml_cuda_next_real_node(cg, i);
        if (j < 0 || j + 1 >= cg->n_nodes) {
            return 0;
        }
        auto *s = ns[j], *mm = ns[j + 1];
        if (!(s->flags & GGML_TENSOR_FLAG_COMPUTE) || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            s->op != GGML_OP_UNARY || ggml_get_unary_op(s) != GGML_UNARY_OP_SILU || !cont(s, 256, 4) ||
            (s->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cg, j) != 1 || mm->op != GGML_OP_MUL_MAT ||
            mm->src[1] != s || !cont(mm, 8192, 4) || !ggml_cuda_q8_skinny_mul_mat_supported(mm->src[0], s, mm) ||
            mm->src[0]->ne[0] != 256 || mm->src[0]->ne[1] != 8192) {
            return 0;
        }
        auto * lo = s->src[0];
        if (!lo || lo->data != node->data || lo->op != GGML_OP_VIEW || lo->src[0] != node ||
            !ggml_are_same_shape(lo, s) || lo->type != GGML_TYPE_F32 || lo->nb[0] != 4 || lo->nb[1] != 260 * 4 ||
            !ggml_cuda_fused_output_ranges_ok(node, { node->src[0] }) || !apart(node, mm) || !apart(node, mm->src[0])) {
            return 0;
        }
        ggml_cuda_pool_alloc<half> h(ctx->pool(), 1024);
        swift_hc_act4<<<4, 256, 0, ctx->stream()>>>((const float *) node->src[0]->data, (float *) node->data, h.get(),
                                                    ggml_get_op_params_f32(node, 0), ggml_get_op_params_f32(node, 1));
        CUDA_CHECK(cudaGetLastError());
        const bool ok = ggml_cuda_q8_skinny_mul_mat(*ctx, mm->src[0], s, mm, h.get());
        GGML_ASSERT(ok);
        static const bool log = []() {
            GGML_LOG_WARN("Swift HC4: scale, SiLU and FP16 fused\n");
            return true;
        }();
        GGML_UNUSED(log);
        return j + 1 - i;
    }
    if (!(mode & 2) || node->op != GGML_OP_UNARY || ggml_get_unary_op(node) != GGML_UNARY_OP_SIGMOID ||
        !cont(node, 4, 4) || i + 2 >= cg->n_nodes) {
        return 0;
    }
    auto *sc = ns[i + 1], *out = ns[i + 2];
    if (sc->op != GGML_OP_SCALE || sc->src[0] != node || !cont(sc, 4, 4) || out->op != GGML_OP_DSV4_HC_POST ||
        out->src[2] != sc || out->src[3] != nullptr || !cont(out, 2048, 4, 4) || !cont(out->src[0], 2048, 4) ||
        !cont(out->src[1], 2048, 4, 4) ||
        !ggml_can_fuse_subgraph(cg, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { i + 2 })) {
        return 0;
    }
    auto *      inj = node->src[0];
    ggml_tensor gate9;
    if (hc9.valid(cg, i, inj)) {
        gate9                  = *inj;
        gate9.data             = hc9.mirror.get();
        inj                    = &gate9;
        static const bool once = []() {
            GGML_LOG_WARN("Swift HC9: cached HC injection active\n");
            return true;
        }();
        GGML_UNUSED(once);
    }
    if (!inj || inj->type != GGML_TYPE_F32 || !ggml_are_same_shape(inj, node) || !inj->data || inj->nb[0] != 4 ||
        inj->nb[1] != 260 * 4 || !apart(out, inj) || !apart(out, out->src[0]) ||
        !ggml_cuda_fused_output_ranges_ok(out, { out->src[1] })) {
        return 0;
    }
    const auto * x    = (const float4 *) out->src[0]->data;
    const auto * res  = (const float4 *) out->src[1]->data;
    const auto * gate = (const float *) inj->data;
    const float  k = ggml_get_op_params_f32(sc, 0), bias = ggml_get_op_params_f32(sc, 1);
    auto *       dst = (float4 *) out->data;
    if ((swift_hc7_mode() & 4) && i + 6 < cg->n_nodes && ns[i + 3]->op == GGML_OP_RMS_NORM &&
        ns[i + 3]->src[0] == out) {
        const int n = swift_hc6_try(ctx, cg, i + 3, hc9, inj, k, bias);
        if (n > 0) {
            return n + 3;
        }
    }
    if ((mode & 4) && i + 4 < cg->n_nodes && ns[i + 3]->op == GGML_OP_RMS_NORM && ns[i + 4]->op == GGML_OP_MUL &&
        ns[i + 3]->src[0] == out && ns[i + 4]->src[0] == ns[i + 3] && cont(ns[i + 4]->src[1], 2048, 4) &&
        cont(ns[i + 3], 2048, 4, 4) && cont(ns[i + 4], 2048, 4, 4) &&
        ggml_can_fuse_subgraph(cg, i,
                               { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL },
                               { i + 2, i + 4 }) &&
        ggml_cuda_hc_mix_norm_ranges_ok(out, inj, ns[i + 3], ns[i + 4])) {
        auto * mul = ns[i + 4];
        swift_hc_post4<true>
            <<<dim3(4, 4), 512, 0, ctx->stream()>>>(x, res, gate, dst, 260, k, bias, (const float4 *) mul->src[1]->data,
                                                    (float4 *) mul->data, ggml_get_op_params_f32(ns[i + 3], 0));
        CUDA_CHECK(cudaGetLastError());
        static const bool log = []() {
            GGML_LOG_WARN("Swift HC4: post with RMS fused\n");
            return true;
        }();
        GGML_UNUSED(log);
        return 4;
    }
    swift_hc_post4<false><<<dim3(4, 4), 512, 0, ctx->stream()>>>(x, res, gate, dst, 260, k, bias, nullptr, nullptr, 0);
    CUDA_CHECK(cudaGetLastError());
    static const bool log = []() {
        GGML_LOG_WARN("Swift HC4: post fused\n");
        return true;
    }();
    GGML_UNUSED(log);
    return 2;
}

// Same Volta path as mul_mat_f<half2,32,4,8,false> in mmf.cuh. Each CTA
// computes exactly one original tile. Only the choice of matrix is new.
struct swift_mm5_projection {
    const half2 * w;
    float *       dst;
    int           rows;
};

static __global__ void __launch_bounds__(256, 1) swift_mm5_mmf(swift_mm5_projection a,
                                                               swift_mm5_projection b,
                                                               swift_mm5_projection c,
                                                               const float2 * __restrict__ y,
                                                               const int ncols) {
#if defined(VOLTA_MMA_AVAILABLE)
    using namespace ggml_cuda_mma;
    using A = tile<32, 4, half2, DATA_LAYOUT_I_MAJOR>;
    using B = tile<8, 4, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>;
    using C = tile<32, 8, float, DATA_LAYOUT_I_MAJOR>;
    static_assert(MMF_ROWS_PER_BLOCK == 32 && mmf_get_padding() == 4, "SM70 MMF layout");
    int row = blockIdx.x * 32;
    if (row >= a.rows) {
        row -= a.rows;
        a = b;
        if (row >= b.rows) {
            row -= b.rows;
            a = c;
        }
    }
    const half2 * __restrict__ x = a.w + row * ncols;
    float * __restrict__ dst     = a.dst + row;
    const int              lane = threadIdx.x, warp = threadIdx.y;
    extern __shared__ char swift_mm5_storage[];
    constexpr int          pitch = 32 + mmf_get_padding();
    half2 *                stage = (half2 *) swift_mm5_storage + warp * (32 * pitch);
    C                      acc;
    // Per-warp FP16 pairs, FP32 accumulator order, and mirrored B lanes
    // match the ungrouped kernel. Keep the 4 zero-filled columns as well.
    for (int col = warp * 32 + lane; col < ncols; col += 8 * 32) {
        A fragments[8];
        ggml_cuda_syncwarp();
#    pragma unroll
        for (int i = 0; i < 32; ++i) {
            stage[i * pitch + lane] = x[i * ncols + col];
        }
        ggml_cuda_syncwarp();
#    pragma unroll
        for (int k = 0; k < 32; k += 4) {
            load_ldmatrix(fragments[k / 4], stage + k, pitch);
        }
        ggml_cuda_syncwarp();
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f          = j < 4 ? y[j * ncols + col] : make_float2(0.0f, 0.0f);
            stage[j * pitch + lane] = ggml_cuda_cast<half2>(f);
        }
        ggml_cuda_syncwarp();
#    pragma unroll
        for (int k = 0; k < 32; k += 4) {
            B rhs;
            load_ldmatrix(rhs, stage + k, pitch);
            mma(acc, fragments[k / 4], rhs);
        }
    }
    constexpr int kiw     = 8 * 32 + mmf_get_padding();
    float *       partial = (float *) swift_mm5_storage;
    __syncthreads();
#    pragma unroll
    for (int l = 0; l < C::ne; ++l) {
        partial[C::get_j(l) * kiw + warp * 32 + C::get_i(l)] = acc.x[l];
    }
    __syncthreads();
    if (warp >= 4) {
        return;
    }
    float sum = 0.0f;
#    pragma unroll
    for (int i = 0; i < 8 * 32; i += 32) {
        sum += partial[warp * kiw + i + lane];
    }
    dst[warp * a.rows + lane] = sum;
#else
    GGML_UNUSED_VARS(a, b, c, y, ncols);
    NO_DEVICE_CODE;
#endif
}

// Local to one graph traversal. Never keep a deferred node across captures.
struct swift_mm5_state {
    ggml_cuda_pool_alloc<float> tmp;
    int                         pending = -1;
};

static int swift_mm5_mode() {
    static const int mode = [] {
        const char * s = swift_cuda_setting("THUNDER_SWIFT_MM5", "1");
        return s && (s[0] == '1' || s[0] == '2') && !s[1] ? int(s[0] - '0') : 0;
    }();
    return mode;  // 1 = all, 2 = adjacent only
}

static bool swift_mm5_apart(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t x = (uintptr_t) a->data, y = (uintptr_t) b->data;
    return x < y ? y - x >= ggml_nbytes(a) : x - y >= ggml_nbytes(b);
}

static bool swift_mm5_try(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int & pos, swift_mm5_state & st, int mode) {
    if (st.pending == pos) {
        // The intermediate SSM ops may have reused the final destination.
        // Publish the staged result here, in the original MM's stream slot.
        CUDA_CHECK(cudaMemcpyAsync(g->nodes[pos]->data, st.tmp.get(), 64 * 4 * sizeof(float), cudaMemcpyDeviceToDevice,
                                   ctx->stream()));
        st.pending = -1;
        return true;
    }
    if (st.pending >= 0 || pos + 1 >= g->n_nodes) {
        return false;
    }
    const auto * first = g->nodes[pos];
    const auto * x     = first->src[1];
    if (!x || x->ne[0] != 2048 || x->ne[1] != 4 || !first->src[0]) return false;
    static const bool q8_proj14=[](){
        const char *f=swift_cuda_v22_setting("THUNDER_SWIFT_PIN14", "5", true);
        return f && (f[0]>='1' && f[0]<='5') && !f[1];
    }();
    const bool q8pair=q8_proj14 && first->ne[0]==12288 && first->src[0]->type==GGML_TYPE_Q8_0;
    if (!q8pair && first->src[0]->type != GGML_TYPE_F16) return false;
    const auto & dev = ggml_cuda_info().devices[ctx->device];
    if (dev.cc != GGML_CUDA_CC_VOLTA || dev.warp_size != 32 || !ctx->stream_context().concurrent_events.empty() ||
        ggml_cuda_fusion_disabled()) {
        return false;
    }
    const auto buft   = ggml_backend_cuda_buffer_type(ctx->device);
    auto       matrix = [buft](const ggml_tensor * t, ggml_type type, int n0, int n1, size_t align) {
        return t && t->buffer && t->buffer->buft == buft && t->data && (uintptr_t) t->data % align == 0 &&
               t->type == type && t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == 1 && t->ne[3] == 1 &&
               ggml_is_contiguous(t) && t->nb[0] == ggml_type_size(type) && t->nb[1] == t->nb[0] * n0;
    };
    if (!matrix(x, GGML_TYPE_F32, 2048, 4, alignof(float2))) {
        return false;
    }
    auto matches = [&](int idx, int rows) {
        if (idx >= g->n_nodes) {
            return false;
        }
        const auto * d = g->nodes[idx];
        if (d->op != GGML_OP_MUL_MAT || d->src[1] != x || d->view_src || !(d->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            (d->flags & GGML_TENSOR_FLAG_OUTPUT) || !matrix(d, GGML_TYPE_F32, rows, 4, alignof(float))) {
            return false;
        }
        const auto * w = d->src[0];
        if (q8pair) {
            return w && w->buffer && w->buffer->buft==buft && w->data && !((uintptr_t)w->data%16) &&
                   w->type==GGML_TYPE_Q8_0 && w->ne[0]==2048 && w->ne[1]==rows &&
                   ggml_is_matrix(w) && ggml_is_contiguous(w) && w->op==GGML_OP_NONE && !w->view_src &&
                   ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                   ggml_cuda_q8_skinny_is_repacked(w) && !ggml_cuda_op_mul_mat_use_fwht(d);
        }
        return matrix(w, GGML_TYPE_F16, 2048, rows, alignof(half2)) && !w->view_src && w->op == GGML_OP_NONE &&
               ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
               !ggml_cuda_op_mul_mat_use_fwht(d) && !ggml_cuda_should_use_mmvf(w, dev.cc, 32, 4) &&
               ggml_cuda_should_use_mmf(w->type, dev.cc, 32, w->ne, w->nb, 4, false);
    };
    int       ids[] = { pos, pos + 1, pos + 2 };
    int       n     = 2;
    const int r     = int(first->ne[0]);
    if (r == 8192) {
        if (!matches(pos, r) || !matches(pos + 1, 512) || !matches(pos + 2, 512)) {
            return false;
        }
        n = 3;
    } else if (r == 512) {
        if (!matches(pos, r) || !matches(pos + 1, 512)) {
            return false;
        }
    } else if (r == 12288) {
        if (!matches(pos, r)) {
            return false;
        }
        int j = pos + 1;
        for (; j < g->n_nodes && j <= pos + 48; ++j) {
            const auto * t = g->nodes[j];
            if (t->op == GGML_OP_MUL_MAT) {
                break;
            }
            if (mode != 1) {
                return false;
            }
            if (ggml_cuda_is_view_or_noop(t)) {
                continue;
            }
            // Only step over known ops. The original shared activation must
            // still represent exactly the same bytes at the second MM.
            switch (t->op) {
                case GGML_OP_CPY:
                case GGML_OP_CONT:
                case GGML_OP_CONCAT:
                case GGML_OP_SSM_CONV:
                case GGML_OP_UNARY:
                case GGML_OP_L2_NORM:
                case GGML_OP_RMS_NORM:
                case GGML_OP_MUL:
                case GGML_OP_SCALE:
                case GGML_OP_GET_ROWS:
                case GGML_OP_ADD:
                case GGML_OP_DUP:
                    break;
                default:
                    return false;
            }
            if (!t->data || !swift_mm5_apart(t, x)) {
                return false;
            }
        }
        if (j > pos + 48 || !matches(j, 64)) {
            return false;
        }
        ids[1] = j;
    } else {
        return false;
    }
    const bool staged = ids[1] != pos + 1;
    if (!staged) {
        ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
        if (!ggml_can_fuse_subgraph(g, pos, n, ops, ids, n) ||
            !ggml_cuda_check_fusion_memory_ranges(g, pos, n, ids, n)) {
            return false;
        }
    }
    swift_mm5_projection p[3] = {};
    int                  rows = 0;
    for (int a = 0; a < n; ++a) {
        const auto * d = g->nodes[ids[a]];
        if (!swift_mm5_apart(d, x)) {
            return false;
        }
        for (int b = 0; b < n; ++b) {
            const auto * other = g->nodes[ids[b]];
            if (!swift_mm5_apart(d, other->src[0]) || (a != b && !swift_mm5_apart(d, other))) {
                return false;
            }
        }
        p[a] = { (const half2 *) d->src[0]->data, (float *) d->data, int(d->ne[0]) };
        rows += p[a].rows;
    }
    if (q8pair) {
        // Preserve the original point of publication for beta/alpha. Adjacent
        // and separated projections obey the same liveness checks as F16.
        GGML_ASSERT(n==2 && p[0].rows==12288 && p[1].rows==64);
        const ggml_tensor *ws[4]={first->src[0],g->nodes[ids[1]]->src[0]};
        ggml_tensor beta=*g->nodes[ids[1]];
        if (staged) {
            if (!st.tmp.get()) st.tmp.alloc(ctx->pool(),64*4);
            beta.data=st.tmp.get();
        }
        ggml_tensor *ds[4]={g->nodes[pos],&beta};
        if (!ggml_cuda_q8_skinny_mul_mat_multi(*ctx,ws,ds,2,x)) return false;
        if (staged) st.pending=ids[1];
        else pos+=1;
        static const bool notice=[](){
            GGML_LOG_WARN("Swift pin14: Q8 SSM pair 12288+64 active\n");
            return true;
        }();
        (void)notice;
        return true;
    }
    if (staged) {
        if (!st.tmp.get()) {
            st.tmp.alloc(ctx->pool(), 64 * 4);
        }
        p[1].dst   = st.tmp.get();
        st.pending = ids[1];
    } else {
        pos += n - 1;
    }
    constexpr size_t smem = 8 * 32 * 36 * sizeof(half2);
    if (!(swift_mm6_mode() & 4) ||
        !swift_mm6_launch(*ctx, (const float2 *) x->data, 2048, { p[0].w, p[0].dst, p[0].rows },
                          { p[1].w, p[1].dst, p[1].rows }, { p[2].w, p[2].dst, p[2].rows })) {
        swift_mm5_mmf<<<rows / 32, dim3(32, 8), smem, ctx->stream()>>>(p[0], p[1], p[2], (const float2 *) x->data,
                                                                       2048 / 2);
    }
    CUDA_CHECK(cudaGetLastError());
    static thread_local unsigned reported = 0;
    const unsigned               bit      = r == 8192 ? 1u : r == 512 ? 2u : staged ? 4u : 8u;
    if (!(reported & bit)) {
        reported |= bit;
        GGML_LOG_WARN("THUNDER_SWIFT_MM5=%d active SM70 F16 M4 K2048 N=%d+%d+%d staged=%d\n", mode, p[0].rows,
                      p[1].rows, p[2].rows, int(staged));
    }
    return true;
}

void swift_up_mix10(const void *    weight,
                    const half *    input,
                    float *         gate,
                    const float *   norm,
                    float *         mixed,
                    float           scale,
                    int             mode,
                    cudaStream_t    stream,
                    const uint8_t * next);
void swift_hc6_down(const void * w, const block_q8_1 * q, float * dst, cudaStream_t stream);

// Keep materialized F32 values for the later HC mix. The Q8_1 copy is
// private to the projection. Same grouping as rms_norm_f32<...,512,1>
// and same rounding and integer sum as quantize_q8_1.
template <bool Post>
static __global__ void swift_hc6_norm(const float4 * x,
                                      const float4 * gamma,
                                      float4 *       dst,
                                      block_q8_1 *   q,
                                      float          eps,
                                      const float4 * res,
                                      const float *  inj,
                                      float4 *       post,
                                      float          k,
                                      float          bias) {
    const int    tid = threadIdx.x;
    const int    i   = blockIdx.x * 512 + tid;
    const float4 g   = gamma[i % 2048];
    float4       v;
    if constexpr (Post) {
        const int    t = blockIdx.x / 4, r0 = blockIdx.x % 4;
        const float  p = k * ggml_cuda_op_sigmoid_single(inj[t * 260 + r0]) + bias;
        const float4 z = x[t * 512 + tid], rv = res[i];
        v       = make_float4(z.x * p + rv.x, z.y * p + rv.y, z.z * p + rv.z, z.w * p + rv.w);
        post[i] = v;
    } else {
        v = x[i];
    }
    __shared__ float sm[32];
    float            s = 0.f;
    s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    s               = block_reduce<block_reduce_method::SUM, 512>(s, sm);
    const float  f  = rsqrtf(s / 2048.f + eps);
    const float4 r  = make_float4(f * v.x * g.x, f * v.y * g.y, f * v.z * g.z, f * v.w * g.w);
    dst[i]          = r;
    float a         = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
    a               = warp_reduce_max<8>(a);
    const float  d  = a / 127.f;
    const int8_t x0 = a == 0.f ? 0 : roundf(r.x / d), x1 = a == 0.f ? 0 : roundf(r.y / d);
    const int8_t x2 = a == 0.f ? 0 : roundf(r.z / d), x3 = a == 0.f ? 0 : roundf(r.w / d);
    const int    sum  = warp_reduce_sum<8>((int) x0 + x1 + x2 + x3);
    const int    lane = tid % 8;
    const char4  code = make_char4(x0, x1, x2, x3);
    ggml_cuda_memcpy_1<4>(q[i / 8].qs + 4 * lane, &code);
    if (!lane) {
        q[i / 8].ds = make_half2(d, d * sum);
    }
}

void swift_mtpup13(const void * codes, const half * x, float * out, int tokens, cudaStream_t stream);

// Match mul_mat_vec_q<Q5_K, 1, false, false, false, false>.
// MMVQ_PARAMETERS_TURING covers sm70 and uses two warps per row.
static __global__ void swift_mtpdown13(const void * __restrict__ bank,
                                       const block_q8_1 * __restrict__ q,
                                       float * __restrict__ dst,
                                       half * __restrict__ h,
                                       float sc,
                                       float bias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    constexpr int qk   = ggml_cuda_type_traits<GGML_TYPE_Q5_K>::qk;
    constexpr int qi   = ggml_cuda_type_traits<GGML_TYPE_Q5_K>::qi;
    constexpr int vdr  = VDR_Q5_K_Q8_1_MMVQ;
    constexpr int step = 64 * vdr / qi;
    static_assert(qk == 256 && qi / vdr == 16 && step == 4, "Unexpected Q5_K MMVQ layout");
    const int row  = blockIdx.x;
    const int lane = threadIdx.x, warp = threadIdx.y, tid = 32 * warp + lane;
    const int kqs = vdr * (tid % (qi / vdr));
    float     v   = 0.f;
#    pragma unroll 2
    for (int k = tid / (qi / vdr); k < 8192 / qk; k += step) {
        v += vec_dot_q5_K_q8_1(bank, q + k * (qk / QK8_1), row * (8192 / qk) + k, kqs);
    }
    __shared__ float partial[32];
    if (warp) {
        partial[lane] = v;
    }
    __syncthreads();
    if (warp) {
        return;
    }
    v = warp_reduce_sum<32>(v + partial[lane]);
    if (!lane) {
        const float u = v * sc + bias;
        dst[row]      = u;
        if (row < 256) {
            h[row] = __float2half_rn(ggml_cuda_op_silu_single(u));
        }
    }
#else
    GGML_UNUSED_VARS(bank, q, dst, h, sc, bias);
    NO_DEVICE_CODE;
#endif
}

// M4 uses four ordered per-warp partitions. Keep one row per CTA
// and use the warp corresponding to each token for the final sum.
static __global__ void swift_mtpdown4_13(const void * __restrict__ bank,
                                         const block_q8_1 * __restrict__ q,
                                         float * __restrict__ dst,
                                         half * __restrict__ h,
                                         float sc,
                                         float bias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    constexpr int qk   = ggml_cuda_type_traits<GGML_TYPE_Q5_K>::qk;
    constexpr int qi   = ggml_cuda_type_traits<GGML_TYPE_Q5_K>::qi;
    constexpr int vdr  = VDR_Q5_K_Q8_1_MMVQ;
    constexpr int step = 128 * vdr / qi;
    static_assert(qk == 256 && qi / vdr == 16 && step == 8, "Unexpected Q5_K MMVQ layout");
    const int row  = blockIdx.x;
    const int lane = threadIdx.x, warp = threadIdx.y, tid = 32 * warp + lane;
    const int kqs  = vdr * (tid % (qi / vdr));
    float     v[4] = {};
#    pragma unroll 2
    for (int k = tid / (qi / vdr); k < 8192 / qk; k += step) {
#    pragma unroll
        for (int t = 0; t < 4; t++) {
            v[t] += vec_dot_q5_K_q8_1(bank, q + t * 256 + k * (qk / QK8_1), row * (8192 / qk) + k, kqs);
        }
    }
    __shared__ float partial[4][4][32];
#    pragma unroll
    for (int t = 0; t < 4; t++) {
        partial[warp][t][lane] = v[t];
    }
    __syncthreads();
    float val = partial[0][warp][lane];
#    pragma unroll
    for (int w = 1; w < 4; w++) {
        val += partial[w][warp][lane];
    }
    val = warp_reduce_sum<32>(val);
    if (lane == (row & 1)) {
        const float u         = val * sc + bias;
        dst[warp * 260 + row] = u;
        if (row < 256) {
            h[warp * 256 + row] = __float2half_rn(ggml_cuda_op_silu_single(u));
        }
    }
#else
    GGML_UNUSED_VARS(bank, q, dst, h, sc, bias);
    NO_DEVICE_CODE;
#endif
}

// Post and GET_ROWS must stay separate: the actual h_nextn allocation
// may partially overlap the x tensor consumed by the first kernel.
static __global__ void swift_lastnorm13(const float4 *  post,
                                        const int32_t * ids,
                                        float4 *        selected,
                                        const float4 *  gamma,
                                        float4 *        norm,
                                        float           eps) {
    const int    i = blockIdx.x * 512 + threadIdx.x;
    const float4 v = post[(int64_t) ids[0] * 2048 + i], g = gamma[i];
    selected[i] = v;
    __shared__ float sm[32];
    float            sum = 0.f;
    sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    sum             = block_reduce<block_reduce_method::SUM, 512>(sum, sm);
    const float inv = rsqrtf(sum / 2048.f + eps);
    norm[i]         = make_float4(inv * v.x * g.x, inv * v.y * g.y, inv * v.z * g.z, inv * v.w * g.w);
}

static __global__ void swift_lastact13(const float * raw, half * h, float sc, float bias) {
    const int i = threadIdx.x;
    h[i]        = __float2half_rn(ggml_cuda_op_silu_single(sc * raw[i] + bias));
}

static int swift_last_hc13(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const int mode = []() {
        const char * f = swift_cuda_v21_setting("THUNDER_SWIFT_LASTHC13", "3");
        return f && f[0] >= '1' && f[0] <= '3' && !f[1] ? int(f[0] - '0') : 0;
    }();
    if (!mode || i + 2 >= cg->n_nodes || !ctx->stream_context().concurrent_events.empty() ||
        ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA) {
        return 0;
    }
    auto ** ns    = cg->nodes + i;
    auto    valid = [&](const ggml_tensor * t, int a, int b = 1, ggml_type type = GGML_TYPE_F32) {
        return t && t->buffer && t->buffer->buft == ggml_backend_cuda_buffer_type(ctx->device) && t->data &&
               !((uintptr_t) t->data % 16) && t->type == type && t->ne[0] == a && t->ne[1] == b && ggml_is_matrix(t) &&
               ggml_is_contiguous(t);
    };
    auto apart = [](const ggml_tensor * a, const ggml_tensor * b) {
        return !ggml_cuda_cpy_ranges_overlap(a, b);
    };
    auto * node = ns[0];
    if ((mode & 2) && node->op == GGML_OP_SCALE && valid(node, 256)) {
        auto *raw = node->src[0], *act = ns[1], *up = ns[2];
        if (!valid(raw, 256) || raw->op != GGML_OP_MUL_MAT || !valid(raw->src[0], 8192, 256, GGML_TYPE_Q5_K) ||
            !ggml_cuda_q4k_skinny_is_repacked(raw->src[0]) || act->op != GGML_OP_UNARY ||
            ggml_get_unary_op(act) != GGML_UNARY_OP_SILU || !valid(act, 256) || act->src[0] != node ||
            up->op != GGML_OP_MUL_MAT || up->src[1] != act || !valid(up, 8192) ||
            !valid(up->src[0], 256, 8192, GGML_TYPE_Q5_K) || !ggml_cuda_q4k_skinny_is_repacked(up->src[0]) ||
            !apart(up, up->src[0]) ||
            !ggml_can_fuse_subgraph(cg, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT }, { i + 2 })) {
            return 0;
        }
        ggml_cuda_pool_alloc<half> h(ctx->pool(), 256);
        swift_lastact13<<<1, 256, 0, ctx->stream()>>>((const float *) raw->data, h.get(),
                                                      ggml_get_op_params_f32(node, 0), ggml_get_op_params_f32(node, 1));
        CUDA_CHECK(cudaGetLastError());
        swift_mtpup13(up->src[0]->data, h.get(), (float *) up->data, 1, ctx->stream());
        CUDA_CHECK(cudaGetLastError());
        static const bool notice = []() {
            GGML_LOG_WARN("THUNDER_SWIFT_LASTHC13: Q5_K final HC activation active\n");
            return true;
        }();
        GGML_UNUSED(notice);
        return 2;
    }
    if (!(mode & 1) || node->op != GGML_OP_UNARY || !valid(node, 4) ||
        ggml_get_unary_op(node) != GGML_UNARY_OP_SIGMOID || i + 7 >= cg->n_nodes) {
        return 0;
    }
    auto *inj = node->src[0], *scale = ns[1], *post = ns[2], *flat = ns[3], *out = ns[4], *view = ns[5], *r = ns[6],
         *mul = ns[7];
    if (!valid(inj, 4) || scale->op != GGML_OP_SCALE || scale->src[0] != node || !valid(scale, 4) ||
        post->op != GGML_OP_DSV4_HC_POST || !valid(post, 2048, 4) || post->src[2] != scale || post->src[3] ||
        !valid(post->src[0], 2048) || !valid(post->src[1], 2048, 4) || flat->op != GGML_OP_RESHAPE ||
        flat->src[0] != post || !valid(flat, 8192) || flat->data != post->data || out->op != GGML_OP_GET_ROWS ||
        out->src[0] != flat || !valid(out, 8192) || !valid(out->src[1], 1, 1, GGML_TYPE_I32) ||
        view->op != GGML_OP_RESHAPE || view->src[0] != out || !valid(view, 2048, 4) || view->data != out->data ||
        r->op != GGML_OP_RMS_NORM || r->src[0] != view || !valid(r, 2048, 4) || mul->op != GGML_OP_MUL ||
        mul->src[0] != r || !valid(mul, 2048, 4) || !valid(mul->src[1], 2048, 4) ||
        !(out->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !ggml_can_fuse_subgraph(cg, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { i + 2 }) ||
        !ggml_can_fuse_subgraph(cg, i + 6, { GGML_OP_RMS_NORM, GGML_OP_MUL }, { i + 7 }) || !apart(post, inj) ||
        !apart(post, post->src[0]) || !ggml_cuda_fused_output_ranges_ok(post, { post->src[1] }) || !apart(mul, out) ||
        !apart(out, post) || !apart(out, out->src[1]) || !apart(out, mul->src[1]) || !apart(mul, out->src[1]) ||
        !apart(mul, mul->src[1]) || !ggml_cuda_fused_output_ranges_ok(mul, { post })) {
        return 0;
    }
    swift_hc_post4<false><<<4, 512, 0, ctx->stream()>>>((const float4 *) post->src[0]->data,
                                                        (const float4 *) post->src[1]->data, (const float *) inj->data,
                                                        (float4 *) post->data, 260, ggml_get_op_params_f32(scale, 0),
                                                        ggml_get_op_params_f32(scale, 1), nullptr, nullptr, 0.f);
    CUDA_CHECK(cudaGetLastError());
    swift_lastnorm13<<<4, 512, 0, ctx->stream()>>>((const float4 *) post->data, (const int32_t *) out->src[1]->data,
                                                   (float4 *) out->data, (const float4 *) mul->src[1]->data,
                                                   (float4 *) mul->data, ggml_get_op_params_f32(r, 0));
    CUDA_CHECK(cudaGetLastError());
    static const bool notice = []() {
        GGML_LOG_WARN("THUNDER_SWIFT_LASTHC13: final HC post + selected RMS active\n");
        return true;
    }();
    GGML_UNUSED(notice);
    return 7;
}

static int swift_mtp_hc13(ggml_backend_cuda_context * ctx, ggml_cgraph * cg, int i) {
    static const int enabled = []() {
        const char * f = swift_cuda_v21_setting("THUNDER_SWIFT_MTPHC13", "7");
        return f && f[0] >= '1' && f[0] <= '7' && !f[1] ? int(f[0] - '0') : 0;
    }();
    if (!enabled || i + 8 >= cg->n_nodes || !ctx->stream_context().concurrent_events.empty() ||
        ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA) {
        return 0;
    }
    auto **    ns   = cg->nodes;
    const bool post = ns[i]->op == GGML_OP_UNARY;
    if (post && (!(enabled & 2) || ggml_get_unary_op(ns[i]) != GGML_UNARY_OP_SIGMOID)) {
        return 0;
    }

    const int ri = i + (post ? 3 : 0);
    if (ri + 7 >= cg->n_nodes) {
        return 0;
    }
    auto *r = ns[ri], *m = ns[ri + 1], *v = ns[ri + 2];
    if (r->op != GGML_OP_RMS_NORM || m->op != GGML_OP_MUL || m->src[0] != r || v->op != GGML_OP_RESHAPE ||
        v->src[0] != m || v->data != m->data || v->ne[0] != 8192) {
        return 0;
    }
    const int tokens = v->ne[1];
    if (tokens == 4) {
        if (!(enabled & 4) || post) {
            return 0;
        }
    } else if (tokens != 1 || (!post && !(enabled & 1))) {
        return 0;
    }
    int mi = ri + 3;
    if (ns[mi]->op == GGML_OP_RESHAPE && ns[mi]->src[0] == v && ns[mi]->data == v->data) {
        ++mi;
    }
    if (mi + 4 >= cg->n_nodes) {
        return 0;
    }
    auto *     mm = ns[mi], *sc = ns[mi + 1], *lo = ns[mi + 2], *act = ns[mi + 3], *up = ns[mi + 4];
    auto *     x = r->src[0], *gamma = m->src[1], *w = mm->src[0], *wu = up->src[0];
    const auto buft = ggml_backend_cuda_buffer_type(ctx->device);
    auto       ok   = [&](const ggml_tensor * t, int a, int b = 1, int c = 1) {
        return t && t->buffer && t->buffer->buft == buft && t->data && !((uintptr_t) t->data % 16) &&
               t->type == GGML_TYPE_F32 && t->ne[0] == a && t->ne[1] == b && t->ne[2] == c && t->ne[3] == 1 &&
               ggml_is_contiguous(t);
    };
    auto weight = [&](const ggml_tensor * t, int a, int b) {
        return t && t->data && !((uintptr_t) t->data % 16) && t->buffer && t->buffer->buft == buft &&
               ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && t->op == GGML_OP_NONE &&
               !t->view_src && t->type == GGML_TYPE_Q5_K && ggml_is_matrix(t) && ggml_is_contiguous(t) &&
               t->ne[0] == a && t->ne[1] == b;
    };
    auto apart = [](const ggml_tensor * a, const ggml_tensor * b) {
        return !ggml_cuda_cpy_ranges_overlap(a, b);
    };
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != v || !weight(w, 8192, 260) || ggml_cuda_q4k_skinny_is_repacked(w) ||
        !ok(mm, 260, tokens) || !ok(sc, 260, tokens) || !ok(x, 2048, 4, tokens) || !ok(gamma, 2048, 4) ||
        !ok(r, 2048, 4, tokens) || !ok(m, 2048, 4, tokens) || !ok(v, 8192, tokens) || sc->op != GGML_OP_SCALE ||
        sc->src[0] != mm || lo->op != GGML_OP_VIEW || lo->src[0] != sc || lo->data != sc->data ||
        lo->type != GGML_TYPE_F32 || lo->ne[0] != 256 || lo->ne[1] != tokens || !ggml_is_matrix(lo) || lo->nb[0] != 4 ||
        lo->nb[1] != 260 * 4 || act->op != GGML_OP_UNARY || ggml_get_unary_op(act) != GGML_UNARY_OP_SILU ||
        act->src[0] != lo || !ok(act, 256, tokens) || up->op != GGML_OP_MUL_MAT || up->src[1] != act ||
        !ok(up, 8192, tokens) || !weight(wu, 256, 8192) || !ggml_cuda_q4k_skinny_is_repacked(wu) || !apart(m, gamma) ||
        !apart(m, w) || !apart(m, wu) || !apart(sc, w) || !apart(sc, wu) || !apart(sc, up) || !apart(m, sc) ||
        !apart(m, up) || !apart(up, wu)) {
        return 0;
    }
    for (const auto * t : { r, m, mm, sc, act, up }) {
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }
    }
    for (int j : { ri, mi, mi + 3 }) {
        if ((ns[j]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cg, j) != 1) {
            return 0;
        }
    }
    const ggml_tensor * inj = nullptr;
    if (post) {
        auto *sig = ns[i], *scale = ns[i + 1];
        inj = sig->src[0];
        if (x != ns[i + 2] || x->op != GGML_OP_DSV4_HC_POST || x->src[2] != scale || x->src[3] ||
            !ok(x->src[0], 2048) || !ok(x->src[1], 2048, 4) || !ok(inj, 4) || !ok(sig, 4) || !ok(scale, 4) ||
            scale->op != GGML_OP_SCALE || scale->src[0] != sig || !(x->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !ggml_can_fuse_subgraph(cg, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { i + 2 }) ||
            !apart(x, inj) || !apart(x, x->src[0]) || !apart(x, gamma) ||
            !ggml_cuda_fused_output_ranges_ok(x, { x->src[1] }) || !apart(m, inj) || !apart(m, x->src[0]) ||
            !apart(m, x) || !ggml_cuda_fused_output_ranges_ok(m, { x->src[1] })) {
            return 0;
        }
    } else if (!ggml_cuda_fused_output_ranges_ok(m, { x })) {
        return 0;
    }
    ggml_cuda_pool_alloc<block_q8_1> q(ctx->pool(), 256 * tokens);
    ggml_cuda_pool_alloc<half>       h(ctx->pool(), 256 * tokens);
    auto                             stream = ctx->stream();
    const float                      eps    = ggml_get_op_params_f32(r, 0);
    if (post) {
        swift_hc6_norm<true><<<4, 512, 0, stream>>>(
            (const float4 *) x->src[0]->data, (const float4 *) gamma->data, (float4 *) m->data, q.get(), eps,
            (const float4 *) x->src[1]->data, (const float *) inj->data, (float4 *) x->data,
            ggml_get_op_params_f32(ns[i + 1], 0), ggml_get_op_params_f32(ns[i + 1], 1));
    } else {
        swift_hc6_norm<false><<<4 * tokens, 512, 0, stream>>>((const float4 *) x->data, (const float4 *) gamma->data,
                                                              (float4 *) m->data, q.get(), eps, nullptr, nullptr,
                                                              nullptr, 0.f, 0.f);
    }
    CUDA_CHECK(cudaGetLastError());
    if (tokens == 4) {
        swift_mtpdown4_13<<<260, dim3(32, 4), 0, stream>>>(w->data, q.get(), (float *) sc->data, h.get(),
                                                           ggml_get_op_params_f32(sc, 0),
                                                           ggml_get_op_params_f32(sc, 1));
    } else {
        swift_mtpdown13<<<260, dim3(32, 2), 0, stream>>>(w->data, q.get(), (float *) sc->data, h.get(),
                                                         ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1));
    }
    CUDA_CHECK(cudaGetLastError());
    swift_mtpup13(wu->data, h.get(), (float *) up->data, tokens, stream);
    CUDA_CHECK(cudaGetLastError());
    static thread_local unsigned reported = 0;
    const unsigned               bit      = tokens == 4 ? 4u : post ? 2u : 1u;
    if (!(reported & bit)) {
        reported |= bit;
        GGML_LOG_WARN("THUNDER_SWIFT_MTPHC13=%d: SM70 Q5_K HC M%d active post=%d\n", enabled, tokens, int(post));
    }
    return mi + 4 - i;
}

// roundf rounds halfway values away from zero. For finite |q|<128,
// truncation of add.rz(q, copysign(0.5,q)) implements the same rule:
// the integer threshold is exactly representable, so round-toward-zero
// cannot cross it. Keep the existing division, then convert to int8.
static __device__ __forceinline__ int8_t swift_n11_round(float q) {
    return (int8_t) __float2int_rz(__fadd_rz(q, copysignf(0.5f, q)));
}

template <bool Shortcut, bool ReadOnly>
static __device__ __forceinline__ void swift_hc_norm_body(const float4 * x,
                                                          const float4 * gamma,
                                                          float4 *       dst,
                                                          block_q8_1 *   q,
                                                          float          eps,
                                                          const float4 * res,
                                                          const float *  inj,
                                                          float4 *       post,
                                                          float          k,
                                                          float          bias) {
    const int    tid = threadIdx.x;
    const int    i   = blockIdx.x * 512 + tid;
    const float4 g   = ReadOnly ? __ldg(gamma + i % 2048) : gamma[i % 2048];
    float4       v;
    {
        const int   t = blockIdx.x / 4, r0 = blockIdx.x % 4;
        const float p =
            k * ggml_cuda_op_sigmoid_single(ReadOnly ? __ldg(inj + t * 260 + r0) : inj[t * 260 + r0]) + bias;
        const float4 z = ReadOnly ? __ldg(x + t * 512 + tid) : x[t * 512 + tid], rv = res[i];
        v       = make_float4(z.x * p + rv.x, z.y * p + rv.y, z.z * p + rv.z, z.w * p + rv.w);
        post[i] = v;
    }
    __shared__ float sm[32];
    float            s = 0.f;
    s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    s               = block_reduce<block_reduce_method::SUM, 512>(s, sm);
    const float  f  = rsqrtf(s / 2048.f + eps);
    const float4 r  = make_float4(f * v.x * g.x, f * v.y * g.y, f * v.z * g.z, f * v.w * g.w);
    dst[i]          = r;
    float a         = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
    a               = warp_reduce_max<8>(a);
    const float  d  = a / 127.f;
    const int8_t x0 = a == 0.f ? 0 : (Shortcut ? swift_n11_round(r.x / d) : (int8_t) roundf(r.x / d)),
                 x1 = a == 0.f ? 0 : (Shortcut ? swift_n11_round(r.y / d) : (int8_t) roundf(r.y / d));
    const int8_t x2 = a == 0.f ? 0 : (Shortcut ? swift_n11_round(r.z / d) : (int8_t) roundf(r.z / d)),
                 x3 = a == 0.f ? 0 : (Shortcut ? swift_n11_round(r.w / d) : (int8_t) roundf(r.w / d));

    // Interleave this lane's two successive dot-product fragments, in
    // adjacent 8-byte halves of a 16-byte vector for the private reader.
    static_assert(1024 * sizeof(block_q8_1) >= 34816, "HC10 scratch size");
    const int   slot = (i & ~511) | ((i & 254) << 1) | ((i >> 7) & 2) | (i & 1);
    const char4 code = make_char4(x0, x1, x2, x3);
    ggml_cuda_memcpy_1<4>((uint8_t *) q + slot * 4, &code);
    // Each half scale is needed once per token per 32 values. The
    // integer sum previously in the upper half has no Q8_0 consumer.
    if (!(tid & 7)) {
        const int group                                   = (i >> 3) & 255;
        const int pack                                    = (group >> 6) * 32 + (group & 31);
        auto *    d0                                      = reinterpret_cast<half *>((uint8_t *) q + 32768);
        d0[pack * 8 + ((group >> 5) & 1) * 4 + (i >> 11)] = __float2half_rn(d);
    }
}

template <bool Shortcut, bool ReadOnly>
static __global__ void swift_hc_norm11(const float4 * x,
                                       const float4 * gamma,
                                       float4 *       dst,
                                       block_q8_1 *   q,
                                       float          eps,
                                       const float4 * res,
                                       const float *  inj,
                                       float4 *       post,
                                       float          k,
                                       float          bias) {
    swift_hc_norm_body<Shortcut, ReadOnly>(x, gamma, dst, q, eps, res, inj, post, k, bias);
}

static __global__ void swift_hc_norm12(const float4 *  x,
                                       const float4 *  gamma,
                                       float4 *        dst,
                                       block_q8_1 *    q,
                                       float           eps,
                                       const float4 *  res,
                                       const float *   inj,
                                       float4 *        post,
                                       float           k,
                                       float           bias,
                                       const uint8_t * down,
                                       const uint8_t * up,
                                       const int       ndown) {
    // Volta has 80 SMs. While 16 CTAs update the residual and quantize it,
    // spare CTAs bring in the immutable up matrix and a prefix of down.
    // These are cache hints only: the consumers read their original pointers.
    if (blockIdx.x >= 16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
        constexpr int up_bytes = 8192 * 8 * sizeof(block_q8_0);
        const int     stride   = 32 * 512 * (gridDim.x - 16);
        const int     start    = 32 * ((blockIdx.x - 16) * 512 + threadIdx.x);
        for (int i = start; i < up_bytes + ndown; i += stride) {
            const uint8_t * p = i < up_bytes ? up + i : down + (i - up_bytes);
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
        }
#else
        GGML_UNUSED_VARS(down, up, ndown);
#endif
        return;
    }
    swift_hc_norm_body<false, true>(x, gamma, dst, q, eps, res, inj, post, k, bias);
}

static __global__ void swift_hc_norm10(const float4 * x,
                                       const float4 * gamma,
                                       float4 *       dst,
                                       block_q8_1 *   q,
                                       float          eps,
                                       const float4 * res,
                                       const float *  inj,
                                       float4 *       post,
                                       float          k,
                                       float          bias) {
    const int    tid = threadIdx.x;
    const int    i   = blockIdx.x * 512 + tid;
    const float4 g   = gamma[i % 2048];
    float4       v;
    {
        const int    t = blockIdx.x / 4, r0 = blockIdx.x % 4;
        const float  p = k * ggml_cuda_op_sigmoid_single(inj[t * 260 + r0]) + bias;
        const float4 z = x[t * 512 + tid], rv = res[i];
        v       = make_float4(z.x * p + rv.x, z.y * p + rv.y, z.z * p + rv.z, z.w * p + rv.w);
        post[i] = v;
    }
    __shared__ float sm[32];
    float            s = 0.f;
    s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    s               = block_reduce<block_reduce_method::SUM, 512>(s, sm);
    const float  f  = rsqrtf(s / 2048.f + eps);
    const float4 r  = make_float4(f * v.x * g.x, f * v.y * g.y, f * v.z * g.z, f * v.w * g.w);
    dst[i]          = r;
    float a         = fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w)));
    a               = warp_reduce_max<8>(a);
    const float  d  = a / 127.f;
    const int8_t x0 = a == 0.f ? 0 : roundf(r.x / d), x1 = a == 0.f ? 0 : roundf(r.y / d);
    const int8_t x2 = a == 0.f ? 0 : roundf(r.z / d), x3 = a == 0.f ? 0 : roundf(r.w / d);

    // Interleave this lane's two successive dot-product fragments, in
    // adjacent 8-byte halves of a 16-byte vector for the private reader.
    static_assert(1024 * sizeof(block_q8_1) >= 34816, "HC10 scratch size");
    const int   slot = (i & ~511) | ((i & 254) << 1) | ((i >> 7) & 2) | (i & 1);
    const char4 code = make_char4(x0, x1, x2, x3);
    ggml_cuda_memcpy_1<4>((uint8_t *) q + slot * 4, &code);
    // Each half scale is needed once per token per 32 values. The
    // integer sum previously in the upper half has no Q8_0 consumer.
    if (!(tid & 7)) {
        const int group                                   = (i >> 3) & 255;
        const int pack                                    = (group >> 6) * 32 + (group & 31);
        auto *    d0                                      = reinterpret_cast<half *>((uint8_t *) q + 32768);
        d0[pack * 8 + ((group >> 5) & 1) * 4 + (i >> 11)] = __float2half_rn(d);
    }
}

// Same 128 lanes and 8 ordered dot products per lane as swift_hc7_act.
// Load two successive fragments from the private activation in one
// 128-bit transaction. Scales from the same two fragments share a vector.
template <int Unroll, bool VectorW, bool StreamW = false>
static __global__ void swift_hc_down10(const block_q8_0 * __restrict__ bank,
                                       const int4 * __restrict__ codes,
                                       const uint4 * __restrict__ scales,
                                       float * __restrict__ dst,
                                       half * __restrict__ h,
                                       float sc,
                                       float bias,
                                       float * __restrict__ mirror) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    static_assert(sizeof(block_q8_0) == 34 && QK8_0 == 32, "unexpected HC10 weights");
    const int row    = blockIdx.x;
    const int warp   = threadIdx.y;
    const int lane   = threadIdx.x;
    const int tid    = 32 * warp + lane;
    const int part   = tid & 3;
    float     tmp[4] = {};
    ggml_cuda_pdl_sync();
#    pragma unroll Unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int   k  = (tid >> 2) + pair * 64;
        const uint4 ds = scales[(tid >> 2) + pair * 32];
        int4        y[4];
#    pragma unroll
        for (int j = 0; j < 4; ++j) {
            y[j] = codes[tid + 128 * pair + j * 512];
        }
#    pragma unroll
        for (int t = 0; t < 2; ++t) {
            const unsigned     d0   = t ? ds.z : ds.x;
            const unsigned     d1   = t ? ds.w : ds.y;
            const unsigned     d[4] = { d0 & 65535u, d0 >> 16, d1 & 65535u, d1 >> 16 };
            const block_q8_0 * b    = bank + row * 256 + k + 32 * t;
            float              dx;
            if constexpr (!StreamW || !VectorW) {
                dx = __half2float(b->d);
            }
            int v0, v1;
            if constexpr (VectorW) {
                // Both aligned loads stay within this row. The last
                // block ends exactly on an 8-byte boundary.
                const uint2 *  p = reinterpret_cast<const uint2 *>(bank) + row * 1088 + ((k + 32 * t) * 17) / 4 + part;
                // Prefer streaming reads for weights, retaining the shared
                // activation and the prefetched up matrix for reuse.
                const uint2    a = StreamW ? __ldcs(p) : p[0], z = StreamW ? __ldcs(p + 1) : p[1];
                const int      offset = k & 3;
                const unsigned u      = offset < 2 ? a.x : a.y;
                const unsigned v      = offset < 2 ? a.y : z.x;
                const unsigned w      = offset < 2 ? z.x : z.y;
                if constexpr (StreamW) {
                    // In each quad, lane zero's u starts at offset 0 or 2
                    // bytes before block.qs[-2], the binary16 scale. Keep
                    // that lane's 32-bit word and select the correct half.
                    const unsigned raw = __shfl_sync(0xffffffffu, u, 0, 4) >> ((offset & 1) * 16);
                    dx                 = __half2float(__ushort_as_half((unsigned short) raw));
                }
                const unsigned selector = (offset & 1) ? 0x7654u : 0x5432u;
                v0                      = int(__byte_perm(u, v, selector));
                v1                      = int(__byte_perm(v, w, selector));
            } else {
                const auto * p = reinterpret_cast<const uint16_t *>(b->qs) + part * 4;
                v0             = int(unsigned(p[0]) | (unsigned(p[1]) << 16));
                v1             = int(unsigned(p[2]) | (unsigned(p[3]) << 16));
            }
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float dy  = __half2float(__ushort_as_half((unsigned short) d[j]));
                const int   u0  = t ? y[j].z : y[j].x;
                const int   u1  = t ? y[j].w : y[j].y;
                int         sum = ggml_cuda_dp4a(v0, u0, 0);
                sum             = ggml_cuda_dp4a(v1, u1, sum);
                tmp[j] += dx * dy * float(sum);
            }
        }
    }
    __shared__ float partial[4][4][32];
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
        partial[warp][j][lane] = tmp[j];
    }
    __syncthreads();
    float sum = partial[0][warp][lane];
#    pragma unroll
    for (int w = 1; w < 4; ++w) {
        sum += partial[w][warp][lane];
    }
    sum = warp_reduce_sum<32>(sum);
    if (lane == (row & 1)) {
        const float u         = sc * sum + bias;
        dst[warp * 260 + row] = u;
        if (row < 256) {
            h[warp * 256 + row] = __float2half_rn(ggml_cuda_op_silu_single(u));
        } else {
            mirror[warp * 260 + row - 256] = u;
        }
    }
#else
    GGML_UNUSED_VARS(bank, codes, scales, dst, h, sc, bias, mirror);
    NO_DEVICE_CODE;
#endif
}

static int swift_hc6_try(ggml_backend_cuda_context * ctx,
                         ggml_cgraph *               cg,
                         int                         i,
                         swift_hc9_state &           hc9,
                         const ggml_tensor *         inj,
                         float                       k,
                         float                       bias) {
    static const bool enabled = []() {
        const char *s = swift_cuda_setting("THUNDER_SWIFT_HCN6", "1"),
                   *h = swift_cuda_setting("THUNDER_SWIFT_HC4", "1");
        return s && !strcmp(s, "1") && h && !strcmp(h, "1");
    }();
    if (!enabled || i + 3 >= cg->n_nodes || !ctx->stream_context().concurrent_events.empty() ||
        ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA) {
        return 0;
    }
    auto ** ns = cg->nodes;
    auto *  r = ns[i], *m = ns[i + 1], *v = ns[i + 2];
    int     mi = i + 3;
    // The full four-token verification graph includes a second view of
    // the normalized stream, required later by the HC mixer.
    if ((swift_hc7_mode() & 1) && mi + 1 < cg->n_nodes && ns[mi]->op == GGML_OP_RESHAPE && ns[mi]->src[0] == v &&
        ns[mi]->data == v->data) {
        ++mi;
    }
    auto * mm = ns[mi];
    if (r->op != GGML_OP_RMS_NORM || !(r->flags & GGML_TENSOR_FLAG_COMPUTE) || !(m->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return 0;
    }
    if (m->op != GGML_OP_MUL || m->src[0] != r || v->op != GGML_OP_RESHAPE || v->src[0] != m ||
        mm->op != GGML_OP_MUL_MAT || mm->src[1] != v || v->data != m->data || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !ggml_can_fuse_subgraph(cg, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, { i + 1 })) {
        return 0;
    }
    auto ok = [](const ggml_tensor * t, int a, int b, int c = 1) {
        return t && t->data && t->type == GGML_TYPE_F32 && t->ne[0] == a && t->ne[1] == b && t->ne[2] == c &&
               t->ne[3] == 1 && ggml_is_contiguous(t) && !((uintptr_t) t->data % 16);
    };
    auto *x = r->src[0], *gamma = m->src[1], *w = mm->src[0];
    if (!ok(x, 2048, 4, 4) || !ok(r, 2048, 4, 4) || !ok(m, 2048, 4, 4) || !ok(gamma, 2048, 4) || !ok(v, 8192, 4) ||
        !ok(mm, 260, 4) || !w || w->type != GGML_TYPE_Q8_0 || w->ne[0] != 8192 || w->ne[1] != 260 ||
        !ggml_is_matrix(w) || !ggml_is_contiguous(w) || !w->data || !w->buffer || w->op != GGML_OP_NONE ||
        w->view_src || ggml_cuda_q8_skinny_is_repacked(w) || !ggml_backend_buft_is_cuda(w->buffer->buft) ||
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
        !ggml_cuda_fused_output_ranges_ok(m, { x, gamma, w }) || !ggml_cuda_fused_output_ranges_ok(mm, { m, w })) {
        return 0;
    }
    auto apart = [](const ggml_tensor * a, const ggml_tensor * b) {
        const auto x0 = (uintptr_t) a->data, y0 = (uintptr_t) b->data;
        return x0 < y0 ? y0 - x0 >= ggml_nbytes(a) : x0 - y0 >= ggml_nbytes(b);
    };

    if (inj && hc9.mirror.get() && x->op == GGML_OP_DSV4_HC_POST && apart(x, gamma) && apart(x, w) && mi == i + 4 &&
        mi + 6 < cg->n_nodes && !(mm->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cg, mi) == 1 &&
        !(m->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cg, i + 1) == 1 &&
        !(v->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cg, i + 2) == 2 &&
        !(ns[i + 3]->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cg, i + 3) == 1) {
        auto *sc = ns[mi + 1], *lo = ns[mi + 2], *act = ns[mi + 3], *up = ns[mi + 4];
        auto *gates = ns[mi + 5], *pre = ns[mi + 6];
        if (gates->op == GGML_OP_RESHAPE && gates->src[0] == up && gates->data == up->data &&
            ggml_cuda_hc_pre_reads_mixer(pre, m, up, 4) && ok(pre, 2048, 4) &&
            (pre->flags & GGML_TENSOR_FLAG_COMPUTE) && pre->src[0] == ns[i + 3] && pre->src[1] == gates &&
            ok(ns[i + 3], 2048, 4, 4) && ok(gates, 2048, 4, 4) && apart(pre, up) && apart(pre, x) && apart(x, up) &&
            apart(x, sc) && up->src[0] && apart(x, up->src[0]) && sc->op == GGML_OP_SCALE && sc->src[0] == mm &&
            ok(sc, 260, 4) && (sc->flags & GGML_TENSOR_FLAG_COMPUTE) && lo->op == GGML_OP_VIEW && lo->src[0] == sc &&
            lo->data == sc->data && lo->nb[0] == 4 && lo->nb[1] == 260 * 4 && lo->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(lo, act) && act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_SILU &&
            act->src[0] == lo && ok(act, 256, 4) && (act->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            !(act->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cg, mi + 3) == 1 &&
            up->op == GGML_OP_MUL_MAT && up->src[1] == act && (up->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            ok(up, 8192, 4) && up->src[0]->ne[0] == 256 && up->src[0]->ne[1] == 8192 &&
            ggml_cuda_q8_skinny_mul_mat_supported(up->src[0], act, up) && apart(sc, w) && apart(sc, up) &&
            apart(sc, up->src[0]) && apart(up, up->src[0]) && apart(sc, m) && apart(m, up)) {
            // A real graph often reuses the old residual for 'm' at
            // a nonzero offset. Use pool memory instead and leave all
            // externally observable outputs in their original buffers.
            ggml_cuda_pool_alloc<float4>     norm(ctx->pool(), 8192);
            ggml_cuda_pool_alloc<block_q8_1> q(ctx->pool(), 1024);
            ggml_cuda_pool_alloc<half>       h(ctx->pool(), 1024);

            static const int hcd10 = []() {
                const char * f = swift_cuda_v2_setting("THUNDER_SWIFT_HCD10", "5");
                return f && f[0] >= '1' && f[0] <= '6' && !f[1] ? int(f[0] - '0') : 0;
            }();
            if (hcd10 && !(uintptr_t(w->data) % 8) && !(uintptr_t(q.get()) % 16)) {
                static const int hcn11 = []() {
                    const char * f = swift_cuda_v2_setting("THUNDER_SWIFT_HCN11", "2");
                    return f && f[0] >= '1' && f[0] <= '3' && !f[1] ? int(f[0] - '0') : 0;
                }();
                if (hcn11) {
                    static const bool notice11 = []() {
                        GGML_LOG_WARN("THUNDER_SWIFT_HCN11=%d: SM70 private HC norm active\n", hcn11);
                        return true;
                    }();
                    GGML_UNUSED(notice11);
                }
                static const int hc12 = []() {
                    const char * f = swift_cuda_v21_setting("THUNDER_SWIFT_HC12", "1");
                    return f && f[0] >= '1' && f[0] <= '8' && !f[1] ? int(f[0] - '0') : 0;
                }();
                const auto * up_w    = up->src[0];
                const bool   stage12 = hc12 && hcn11 == 2 && hcd10 == 5 && up_w->type == GGML_TYPE_Q8_0 &&
                                     ggml_is_matrix(up_w) && ggml_is_contiguous(up_w) &&
                                     ggml_cuda_q8_skinny_is_repacked(up_w);
                if (stage12) {
                    const int blocks = (hc12 & 1) ? 32 : 64;
                    const int rows   = (hc12 <= 2) ? 0 : (hc12 <= 4) ? 130 : (hc12 <= 6) ? 260 : 65;
                    swift_hc_norm12<<<16 + blocks, 512, 0, ctx->stream()>>>(
                        (const float4 *) x->src[0]->data, (const float4 *) gamma->data, norm.get(), q.get(),
                        ggml_get_op_params_f32(r, 0), (const float4 *) x->src[1]->data, (const float *) inj->data,
                        (float4 *) x->data, k, bias, (const uint8_t *) w->data, (const uint8_t *) up_w->data,
                        rows * 256 * sizeof(block_q8_0));
                    static const bool notice12 = []() {
                        GGML_LOG_WARN("THUNDER_SWIFT_HC12=%d: SM70 HC weight prefetch active\n", hc12);
                        return true;
                    }();
                    GGML_UNUSED(notice12);
                } else {
                    auto n11 = hcn11 == 3 ? swift_hc_norm11<true, true> :
                               hcn11 == 2 ? swift_hc_norm11<false, true> :
                               hcn11 == 1 ? swift_hc_norm11<true, false> :
                                            swift_hc_norm10;
                    n11<<<16, 512, 0, ctx->stream()>>>((const float4 *) x->src[0]->data, (const float4 *) gamma->data,
                                                       norm.get(), q.get(), ggml_get_op_params_f32(r, 0),
                                                       (const float4 *) x->src[1]->data, (const float *) inj->data,
                                                       (float4 *) x->data, k, bias);
                }
                CUDA_CHECK(cudaGetLastError());
                auto kernel = stage12    ? swift_hc_down10<2, true, true> :
                              hcd10 == 2 ? swift_hc_down10<4, false> :
                              hcd10 == 3 ? swift_hc_down10<1, false> :
                              hcd10 == 4 ? swift_hc_down10<2, true> :
                              hcd10 == 5 ? swift_hc_down10<4, true> :
                              hcd10 == 6 ? swift_hc_down10<1, true> :
                                           swift_hc_down10<2, false>;
                kernel<<<260, dim3(32, 4), 0, ctx->stream()>>>(
                    (const block_q8_0 *) w->data, (const int4 *) q.get(),
                    (const uint4 *) ((const uint8_t *) q.get() + 32768), (float *) sc->data, h.get(),
                    ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1), hc9.mirror.get());
                CUDA_CHECK(cudaGetLastError());
                static const bool notice = []() {
                    GGML_LOG_WARN("THUNDER_SWIFT_HCD10=%d: SM70 paired HC down active\n", hcd10);
                    return true;
                }();
                GGML_UNUSED(notice);
            } else {
                swift_hc6_norm<true><<<16, 512, 0, ctx->stream()>>>(
                    (const float4 *) x->src[0]->data, (const float4 *) gamma->data, norm.get(), q.get(),
                    ggml_get_op_params_f32(r, 0), (const float4 *) x->src[1]->data, (const float *) inj->data,
                    (float4 *) x->data, k, bias);
                CUDA_CHECK(cudaGetLastError());
                swift_hc7_down(w->data, q.get(), (float *) sc->data, h.get(), ggml_get_op_params_f32(sc, 0),
                               ggml_get_op_params_f32(sc, 1), ctx->stream(), hc9.mirror.get());
            }
            hc9.producer = sc;
            hc9.pos      = mi + 1;

            static const int hc10 = []() {
                const char * f = swift_cuda_v2_setting("THUNDER_SWIFT_HC10", "3");
                const char * u = swift_cuda_v2_setting("THUNDER_SWIFT_UP9", "2"),
                           *p  = swift_cuda_v2_setting("THUNDER_SWIFT_PRE8", "3");
                return u && u[0] == '2' && !u[1] && p && p[0] == '3' && !p[1] && f && f[0] >= '1' && f[0] <= '4' &&
                               !f[1] ?
                           int(f[0] - '0') :
                           0;
            }();
            const auto * wu = up->src[0];
            if (hc10 && wu->type == GGML_TYPE_Q8_0 && ggml_is_matrix(wu) && ggml_is_contiguous(wu) &&
                !(uintptr_t(wu->data) % 16) && !(uintptr_t(h.get()) % 16) && apart(pre, wu) && apart(up, wu)) {
                const bool private_gate =
                    !(up->flags & GGML_TENSOR_FLAG_OUTPUT) && !(gates->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    ggml_node_get_use_count(cg, mi + 4) == 1 && ggml_node_get_use_count(cg, mi + 5) == 1;
                // Only immutable original weights on this device are eligible.
                // No extra allocation, stream or persistent pointer registry.
                static const int stage13 = []() {
                    const char * f = swift_cuda_v21_setting("THUNDER_SWIFT_STAGE13", "3");
                    return f && f[0] >= '1' && f[0] <= '3' && !f[1] ? int(f[0] - '0') : 0;
                }();
                const uint8_t * next = nullptr;
                if (stage13) {
                    for (int j = mi + 7; j < cg->n_nodes && j <= mi + 30; j++) {
                        const auto * node = ns[j];
                        if (node->op != GGML_OP_MUL_MAT || node->src[1] != pre ||
                            !(node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                            continue;
                        }
                        const auto * mat = node->src[0];
                        if (!mat || !mat->data || !mat->buffer || mat->op != GGML_OP_NONE || mat->view_src ||
                            mat->ne[0] != 2048 || !ggml_is_matrix(mat) || !ggml_is_contiguous(mat)) {
                            continue;
                        }
                        const bool router = mat->type == GGML_TYPE_F32 && mat->ne[1] == 256;
                        const bool attn   = mat->type == GGML_TYPE_F16 && (mat->ne[1] == 8192 || mat->ne[1] == 12288);
                        if (!((router && (stage13 & 1)) || (attn && (stage13 & 2)))) {
                            continue;
                        }
                        if (mat->buffer->buft != ggml_backend_cuda_buffer_type(ctx->device) ||
                            ggml_backend_buffer_get_usage(mat->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                            ggml_nbytes(mat) < 2097152 || (uintptr_t(mat->data) % 32)) {
                            continue;
                        }
                        next                                  = (const uint8_t *) mat->data;
                        static thread_local unsigned reported = 0;
                        const unsigned               bit      = router ? 1u : (mat->ne[1] == 8192 ? 2u : 4u);
                        if (!(reported & bit)) {
                            reported |= bit;
                            GGML_LOG_WARN("THUNDER_SWIFT_STAGE13=%d: HC prefetch candidate N=%d\n", stage13,
                                          int(mat->ne[1]));
                        }
                        break;
                    }
                }
                swift_up_mix10(wu->data, h.get(), private_gate ? nullptr : (float *) up->data,
                               (const float *) norm.get(), (float *) pre->data, ggml_get_op_params_f32(pre, 0), hc10,
                               ctx->stream(), next);
                static const bool notice = []() {
                    GGML_LOG_WARN("THUNDER_SWIFT_HC10=%d: SM70 fused HC up and pre active\n", hc10);
                    return true;
                }();
                GGML_UNUSED(notice);
                return mi + 6 - i;
            }
            const bool success = ggml_cuda_q8_skinny_mul_mat(*ctx, up->src[0], act, up, h.get());
            GGML_ASSERT(success);
            ggml_tensor xn = *ns[i + 3], mix = *pre;
            xn.data    = norm.get();
            mix.src[0] = &xn;
            ggml_cuda_op_dsv4_hc_pre(*ctx, &mix);
            static const bool once = []() {
                GGML_LOG_WARN("Swift HC9: fused HC post and private norm active\n");
                return true;
            }();
            GGML_UNUSED(once);
            return mi + 6 - i;
        }
    }
    if (inj && (x->op != GGML_OP_DSV4_HC_POST || !apart(x, m) || !apart(x, gamma) || !apart(inj, m) ||
                !apart(x->src[0], m) || !ggml_cuda_fused_output_ranges_ok(m, { x->src[1] }))) {
        return 0;
    }
    ggml_cuda_pool_alloc<block_q8_1> q(ctx->pool(), 1024);
    if (inj) {
        swift_hc6_norm<true><<<16, 512, 0, ctx->stream()>>>(
            (const float4 *) x->src[0]->data, (const float4 *) gamma->data, (float4 *) m->data, q.get(),
            ggml_get_op_params_f32(r, 0), (const float4 *) x->src[1]->data, (const float *) inj->data,
            (float4 *) x->data, k, bias);
        CUDA_CHECK(cudaGetLastError());
        static const bool once = []() {
            GGML_LOG_WARN("Swift HC7: post + norm + Q8_1\n");
            return true;
        }();
        GGML_UNUSED(once);
    } else {
        swift_hc6_norm<false><<<16, 512, 0, ctx->stream()>>>((const float4 *) x->data, (const float4 *) gamma->data,
                                                             (float4 *) m->data, q.get(), ggml_get_op_params_f32(r, 0),
                                                             nullptr, nullptr, nullptr, 0.f, 0.f);
        CUDA_CHECK(cudaGetLastError());
    }
    // Elide raw and SiLU only when neither has another consumer.
    // The scaled tensor still supplies the four later injection values.
    if ((swift_hc7_mode() & 2) && mi + 4 < cg->n_nodes && !(mm->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        ggml_node_get_use_count(cg, mi) == 1) {
        auto *sc = ns[mi + 1], *lo = ns[mi + 2], *act = ns[mi + 3], *up = ns[mi + 4];
        if (sc->op == GGML_OP_SCALE && sc->src[0] == mm && ok(sc, 260, 4) && (sc->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            lo->op == GGML_OP_VIEW && lo->src[0] == sc && lo->data == sc->data && lo->nb[0] == 4 &&
            lo->nb[1] == 260 * 4 && lo->type == GGML_TYPE_F32 && ggml_are_same_shape(lo, act) &&
            act->op == GGML_OP_UNARY && ggml_get_unary_op(act) == GGML_UNARY_OP_SILU && act->src[0] == lo &&
            ok(act, 256, 4) && (act->flags & GGML_TENSOR_FLAG_COMPUTE) && !(act->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            ggml_node_get_use_count(cg, mi + 3) == 1 && up->op == GGML_OP_MUL_MAT && up->src[1] == act &&
            (up->flags & GGML_TENSOR_FLAG_COMPUTE) && ok(up, 8192, 4) && up->src[0]->ne[0] == 256 &&
            up->src[0]->ne[1] == 8192 && ggml_cuda_q8_skinny_mul_mat_supported(up->src[0], act, up) && apart(sc, w) &&
            apart(sc, up) && apart(sc, up->src[0]) && apart(up, up->src[0]) && apart(sc, m) && apart(m, up)) {
            ggml_cuda_pool_alloc<half> h(ctx->pool(), 1024);
            swift_hc7_down(w->data, q.get(), (float *) sc->data, h.get(), ggml_get_op_params_f32(sc, 0),
                           ggml_get_op_params_f32(sc, 1), ctx->stream(), hc9.mirror.get());
            hc9.producer       = sc;
            hc9.pos            = mi + 1;
            const bool success = ggml_cuda_q8_skinny_mul_mat(*ctx, up->src[0], act, up, h.get());
            GGML_ASSERT(success);
            static const bool once = []() {
                GGML_LOG_WARN("Swift HC7: down + scale + SiLU + F16\n");
                return true;
            }();
            GGML_UNUSED(once);
            return mi + 4 - i;
        }
    }
    swift_hc6_down(w->data, q.get(), (float *) mm->data, ctx->stream());
    static const bool once = []() {
        GGML_LOG_WARN("Swift HC6: norm and Q8_1\n");
        return true;
    }();
    GGML_UNUSED(once);
    return mi - i;
}
