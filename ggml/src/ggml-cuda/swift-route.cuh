#pragma once

bool swift_mm10_tail_impl(ggml_backend_cuda_context &,
                          const ggml_tensor *,
                          const ggml_tensor *,
                          const ggml_tensor *,
                          const ggml_tensor *,
                          ggml_tensor *,
                          const ggml_tensor *,
                          ggml_tensor *,
                          const ggml_tensor *,
                          ggml_tensor *);
void swift_route10_launch(ggml_backend_cuda_context & ctx,
                          const float *               logits,
                          float *                     weights,
                          int32_t *                   ids,
                          float                       clamp_val,
                          const float *               x,
                          block_q8_1 *                xq);
void swift_gate10_launch(ggml_backend_cuda_context & ctx,
                         ggml_tensor *               gate,
                         const char * const *        expert_ptrs,
                         const void *                prepacked);

// Match only the unsharded local path skipped by the compact FFN matcher.
// All top-k graph checks remain in the caller. Slots between top-k and
// the gate consist of a single, storage-only reshaping of the FFN input.
void swift_pair11_launch(ggml_backend_cuda_context & ctx,
                         float *                     work,
                         const float *               logits,
                         float *                     weights,
                         int32_t *                   ids,
                         float                       clamp,
                         block_q8_1 *                xq,
                         const ggml_tensor *         x,
                         const ggml_tensor *         gate,
                         const ggml_tensor *         up,
                         const ggml_tensor *         side_w,
                         int                         mode);
void swift_pair11_tail(ggml_backend_cuda_context & ctx,
                       float *                     work,
                       const ggml_tensor *         down,
                       const ggml_tensor *         res,
                       ggml_tensor *               out);

// Compute the independent projections of the shared expert alongside
// routing. Use only graph-private outputs and immutable weights. The
// usual tail matcher must still prove that intermediate nodes are dead.
bool swift_route13(ggml_backend_cuda_context & ctx,
                   const ggml_tensor *         bank,
                   const ggml_tensor *         gate,
                   float *                     work,
                   const float *               logits,
                   float *                     weights,
                   int32_t *                   ids,
                   float                       clamp,
                   const ggml_tensor *         x,
                   const ggml_tensor *         side_w);
void swift_gate13_launch(ggml_backend_cuda_context & ctx,
                         ggml_tensor *               gate,
                         const block_q8_1 *          q,
                         float *                     work,
                         const ggml_tensor *         gw,
                         const ggml_tensor *         uw);

struct swift_pair11 {
    const ggml_tensor *         gate13 = nullptr, *up13 = nullptr;
    ggml_cuda_pool_alloc<float> work;
    int                         target = -1, mode = 0;
    int                         packing  = 0;
    const ggml_tensor *         prepared = nullptr;

    bool grid(ggml_backend_cuda_context * ctx, ggml_tensor * node) {
        if (!packing || target >= 0 || node->op != GGML_OP_MUL_MAT || node->ne[0] != 256 || node->ne[1] != 4 ||
            !ggml_is_matrix(node) || !node->src[0] || !node->src[1] || node->src[1]->ne[1] != 4 ||
            !node->src[1]->buffer || node->src[1]->buffer->buft != ggml_backend_cuda_buffer_type(ctx->device) ||
            !node->buffer || node->buffer->buft != ggml_backend_cuda_buffer_type(ctx->device) || !node->src[1]->data ||
            uintptr_t(node->src[1]->data) % 16 || ggml_cuda_cpy_ranges_overlap(node, node->src[1])) {
            return false;
        }
        if (!ggml_cuda_try_router_grid(*ctx, node->src[0], node->src[1], node, work.get(), packing)) {
            return false;
        }
        prepared = node;
        return true;
    }

    void init(ggml_backend_cuda_context * ctx, ggml_cgraph * g) {
        static const int setting = []() {
            const char * s = swift_cuda_v2_setting("THUNDER_SWIFT_PAIR11", "1");
            const char * m = swift_cuda_v2_setting("THUNDER_SWIFT_MM10", "5");
            return s && s[0] >= '1' && s[0] <= '2' && !s[1] && m && !strcmp(m, "5") ? int(*s - '0') : 0;
        }();
        if (!setting || ggml_cuda_fusion_disabled() || !ctx->stream_context().concurrent_events.empty() ||
            ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA) {
            return;
        }
        for (int i = 0; i < g->n_nodes; i++) {
            const auto * t = g->nodes[i];
            if (t->op == GGML_OP_MUL_MAT_ID && t->ne[0] == 512 && t->ne[1] == 8 && t->ne[2] == 4) {
                ggml_cuda_cur_node = t;
                work.alloc(ctx->pool(), 73728);
                mode           = setting;
                const char * f = swift_cuda_v2_setting("THUNDER_SWIFT_PACK11", "2");
                if (f && (*f == '1' || *f == '2') && !f[1]) {
                    packing = *f - '0';
                }
                break;
            }
        }
    }

    bool prepare(ggml_backend_cuda_context * ctx,
                 const ggml_cgraph *         g,
                 int                         next,
                 const ggml_tensor *         x,
                 const ggml_tensor *         logits,
                 ggml_tensor *               weights,
                 ggml_tensor *               ids,
                 float                       clamp,
                 block_q8_1 *&               q) {
        target = -1;
        if (!mode || !x || x->ne[0] != 2048 || x->ne[1] != 4 || x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) ||
            !ggml_is_contiguous(x) || !x->data || uintptr_t(x->data) % 16) {
            return false;
        }
        int j = next + 2;
        for (; j + 7 < g->n_nodes && j < next + 72; j++) {
            const auto * t = g->nodes[j];
            if (t->op == GGML_OP_MUL_MAT && t->src[1] == x && t->ne[0] == 512) {
                break;
            }
            if (t->op == GGML_OP_MUL_MAT_ID && j > next + 2) {
                return false;
            }
        }
        if (j >= next + 72 || j + 7 >= g->n_nodes) {
            return false;
        }
        auto ** n = g->nodes + j;
        if (n[1]->op != GGML_OP_MUL_MAT || n[2]->op != GGML_OP_GLU || n[3]->op != GGML_OP_MUL_MAT ||
            n[4]->op != GGML_OP_MUL_MAT || n[1]->src[1] != x || n[4]->src[1] != x || n[2]->src[0] != n[0] ||
            n[2]->src[1] != n[1] || n[3]->src[1] != n[2] || ggml_get_glu_op(n[2]) != GGML_GLU_OP_SWIGLU ||
            n[4]->ne[0] != 1 || n[3]->ne[0] != 2048 || !n[3]->src[0]) {
            return false;
        }
        const auto *gw = n[0]->src[0], *uw = n[1]->src[0], *sw = n[4]->src[0], *dw = n[3]->src[0];
        const auto  buft = ggml_backend_cuda_buffer_type(ctx->device);
        for (const auto * w : { gw, uw, sw, dw }) {
            if (!w || w->op != GGML_OP_NONE || !w->buffer || w->buffer->buft != buft ||
                ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || !w->data ||
                uintptr_t(w->data) % 16 || !ggml_is_contiguous(w) || !ggml_is_matrix(w)) {
                return false;
            }
            if (ggml_cuda_cpy_ranges_overlap(weights, w) || ggml_cuda_cpy_ranges_overlap(ids, w)) {
                return false;
            }
        }
        if (gw->ne[0] != 2048 || gw->ne[1] != 512 || !ggml_are_same_shape(gw, uw) || dw->ne[0] != 512 ||
            dw->ne[1] != 2048 || sw->ne[0] != 2048 || sw->ne[1] != 1 || sw->type != GGML_TYPE_F32 ||
            !ggml_cuda_q8_skinny_is_repacked(gw) || !ggml_cuda_q8_skinny_is_repacked(uw) ||
            !ggml_cuda_q8_skinny_is_repacked(dw)) {
            return false;
        }
        for (int k = next; k < j; k++) {
            const auto * t = g->nodes[k];
            if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE) || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            if (!t->data || ggml_cuda_cpy_ranges_overlap(x, t)) {
                return false;
            }
            for (const auto * w : { gw, uw, sw }) {
                if (ggml_cuda_cpy_ranges_overlap(w, t)) {
                    return false;
                }
            }
        }
        const int use =
            (prepared && prepared == logits && logits->src[1] == x && next >= 11 && g->nodes[next - 11] == logits) ?
                packing :
                0;
        prepared = nullptr;
        if (use == 2) {
            q = (block_q8_1 *) (work.get() + 71040);
        }
        if (use == 2 &&
            swift_route13(*ctx, g->nodes[next + 1]->src[0], g->nodes[next + 1], work.get(),
                          (const float *) logits->data, (float *) weights->data, (int32_t *) ids->data, clamp, x, sw)) {
            gate13 = gw;
            up13   = uw;
        } else {
            swift_pair11_launch(*ctx, work.get(), (const float *) logits->data, (float *) weights->data,
                                (int32_t *) ids->data, clamp, q, x, gw, uw, sw, use ? use + 2 : mode);
        }
        target = j;
        return true;
    }
};

static bool swift_try_route10(ggml_backend_cuda_context * ctx,
                              const ggml_cgraph *         g,
                              int                         next,
                              const ggml_tensor *         logits,
                              ggml_tensor *               weights,
                              ggml_tensor *               ids,
                              const ggml_tensor *         clamp,
                              swift_pair11 &              pair) {
    static const bool enabled = []() {
        const char * m = swift_cuda_v2_setting("THUNDER_SWIFT_MOE10", "1");
        const char * r = swift_cuda_v2_setting("THUNDER_SWIFT_ROUTER9", "2");
        const char * t = swift_cuda_setting("THUNDER_SWIFT_TOP6", "1");
        return m && !strcmp(m, "1") && r && !strcmp(r, "2") && t && !strcmp(t, "1");
    }();
    if (!enabled || next + 1 >= g->n_nodes || ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_VOLTA ||
        !ctx->stream_context().concurrent_events.empty() || !clamp || logits->type != GGML_TYPE_F32 ||
        logits->ne[0] != 256 || logits->ne[1] != 4 || !ggml_is_matrix(logits) || !ggml_is_contiguous(logits) ||
        ids->type != GGML_TYPE_I32 || ids->ne[0] != 8 || ids->ne[1] != 4 || !ggml_is_matrix(ids) || ids->nb[0] != 4 ||
        ids->nb[1] != 1024 || weights->type != GGML_TYPE_F32 || weights->ne[0] != 1 || weights->ne[1] != 8 ||
        weights->ne[2] != 4 || weights->ne[3] != 1 || !ggml_is_contiguous(weights) ||
        GGML_PAD(2048, MATRIX_ROW_PADDING) != 2048) {
        return false;
    }

    const auto * x    = g->nodes[next];
    auto *       gate = g->nodes[next + 1];
    if (x->op != GGML_OP_RESHAPE || !(x->flags & GGML_TENSOR_FLAG_COMPUTE) || (x->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        x->type != GGML_TYPE_F32 || x->ne[0] != 2048 || x->ne[1] != 1 || x->ne[2] != 4 || x->ne[3] != 1 ||
        !ggml_is_contiguous(x) || !x->src[0] || x->src[0]->data != x->data || gate->op != GGML_OP_MUL_MAT_ID ||
        !(gate->flags & GGML_TENSOR_FLAG_COMPUTE) || gate->src[1] != x || gate->src[2] != ids || !gate->src[0] ||
        gate->type != GGML_TYPE_F16 || gate->ne[0] != 512 || gate->ne[1] != 8 || gate->ne[2] != 4 || gate->ne[3] != 1 ||
        !ggml_is_contiguous(gate) || ggml_mul_mat_id_is_expert_parallel(gate) ||
        !ggml_cuda_mul_mat_id_swiglu_mmvq(gate, GGML_CUDA_CC_VOLTA)) {
        return false;
    }
    const auto * bank  = gate->src[0];
    const auto   buft  = ggml_backend_cuda_buffer_type(ctx->device);
    auto         local = [buft](const ggml_tensor * a) {
        return a->buffer && a->buffer->buft == buft && a->data;
    };
    if (!local(bank) || !local(gate) || !local(x) || !local(ids) || !local(weights) || !local(logits) ||
        (bank->type != GGML_TYPE_Q4_K && bank->type != GGML_TYPE_Q5_K && bank->type != GGML_TYPE_IQ4_XS) ||
        bank->ne[0] != 2048 || bank->ne[1] != 1024 || bank->ne[2] != 256 || bank->ne[3] != 1 ||
        !ggml_is_contiguous(bank) || ggml_cuda_expert_is_store(bank) ||
        ggml_backend_buffer_get_usage(bank->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
        ggml_cuda_cpy_ranges_overlap(x, ids) || ggml_cuda_cpy_ranges_overlap(x, weights) ||
        ggml_cuda_cpy_ranges_overlap(ids, weights) || ggml_cuda_cpy_ranges_overlap(ids, gate) ||
        ggml_cuda_cpy_ranges_overlap(weights, gate) || ggml_cuda_cpy_ranges_overlap(bank, gate)) {
        return false;
    }

    ggml_cuda_pool_alloc<block_q8_1> packed(ctx->pool(), 4 * 2048 / QK8_1);
    auto *                           packed11 = packed.get();
    if (!pair.prepare(ctx, g, next, x->src[0], logits, weights, ids, ggml_get_op_params_f32(clamp, 0), packed11)) {
        swift_route10_launch(*ctx, (const float *) logits->data, (float *) weights->data, (int32_t *) ids->data,
                             ggml_get_op_params_f32(clamp, 0), (const float *) x->data, packed.get());
    }
    const char * const * ptrs = ggml_cuda_mul_mat_id_mmvq_prologue(*ctx, gate);
    if (pair.gate13) {
        GGML_ASSERT(!ptrs);
        swift_gate13_launch(*ctx, gate, packed11, pair.work.get(), pair.gate13, pair.up13);
        pair.gate13 = pair.up13 = nullptr;
    } else {
        swift_gate10_launch(*ctx, gate, ptrs, packed11);
    }
    static const bool once = []() {
        GGML_LOG_WARN("Swift moe10: router + SM70 input quantization active\n");
        return true;
    }();
    GGML_UNUSED(once);
    return true;
}
