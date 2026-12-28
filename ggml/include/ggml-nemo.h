#pragma once

#include "ggml.h"

// The single-stream Nano KV cache has 256 components per row. The CUDA
// GET_ROWS kernel supports an FP16 destination directly. The CPU reference
// implements the same narrow case so a fallback cannot write FP32 into it.
// Other backends should keep the regular GET_ROWS + CAST graph.
static inline struct ggml_tensor * ggml_nemo_get_rows_f16(
        struct ggml_context * ctx, struct ggml_tensor * rows, struct ggml_tensor * indices) {
    GGML_ASSERT(ggml_is_matrix(rows) && rows->ne[0] == 256);
    GGML_ASSERT(rows->type == GGML_TYPE_Q8_0 || rows->type == GGML_TYPE_F16);
    GGML_ASSERT(ggml_is_vector(indices) && indices->type == GGML_TYPE_I32);
    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, rows->ne[0], indices->ne[0]);
    result->op     = GGML_OP_GET_ROWS;
    result->src[0] = rows;
    result->src[1] = indices;
    return result;
}

// A regular TOP_K_MASK returns the whole history, with non-selected
// positions masked out. The compact form follows the order of the KV gather.
static inline struct ggml_tensor * ggml_nemo_compact_mask(
        struct ggml_context * ctx, struct ggml_tensor * mask, struct ggml_tensor * indices) {
    GGML_ASSERT(ggml_is_matrix(mask) && ggml_is_contiguous(mask) && mask->type == GGML_TYPE_F16);
    GGML_ASSERT(ggml_is_matrix(indices) && ggml_is_contiguous(indices) && indices->type == GGML_TYPE_I32);
    GGML_ASSERT(mask->ne[0] > indices->ne[0] && mask->ne[1] == indices->ne[1]);
    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, indices->ne[0], indices->ne[1]);
    result->op     = GGML_OP_TOP_K_MASK;
    result->src[0] = mask;
    result->src[1] = indices;
    return result;
}

// Keep the full input mask shared across layers. Giving the scheduler
// a fresh host view for each tile duplicates the transfer on each GPU.
// Only the CUDA and CPU indexers support the nonzero mask row offset.
static inline struct ggml_tensor * ggml_nemo_index_slice(
        struct ggml_context * ctx, struct ggml_tensor * q, struct ggml_tensor * keys,
        struct ggml_tensor * weights, struct ggml_tensor * mask, int64_t start, int64_t count) {
    GGML_ASSERT(q->ne[3] == 1 && keys->ne[3] == 1 && ggml_is_matrix(weights) && ggml_is_matrix(mask));
    GGML_ASSERT(q->ne[2] == weights->ne[1] && q->ne[2] == mask->ne[1]);
    GGML_ASSERT(start >= 0 && start <= INT32_MAX && count > 0 && count <= q->ne[2] - start);

    struct ggml_tensor * qt = ggml_view_3d(ctx, q, q->ne[0], q->ne[1], count, q->nb[1], q->nb[2], start*q->nb[2]);
    struct ggml_tensor * wt = ggml_view_2d(ctx, weights, weights->ne[0], count, weights->nb[1], start*weights->nb[1]);
    struct ggml_tensor * mt = ggml_view_2d(ctx, mask, mask->ne[0], count, mask->nb[1], start*mask->nb[1]);
    struct ggml_tensor * result = ggml_lightning_indexer(ctx, qt, keys, wt, mt);
    result->src[3] = mask;
    result->op_params[0] = (int32_t) start;
    return result;
}
