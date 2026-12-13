#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <utility>

// Reconstruct only a proven prefix. The suffix contains the padding sentinels.
inline std::pair<ggml_tensor *, ggml_tensor *> llama_qsa_linear_inputs(
        ggml_context * ctx, ggml_tensor * pool_cells, ggml_tensor * pool_idxs, int64_t n) {
    if (n == 0) {
        return { pool_cells, pool_idxs };
    }
    const int64_t n_pool = pool_cells->ne[0];
    const int64_t kpool = pool_idxs->ne[0];
    GGML_ASSERT(n > 0 && n < n_pool && n*kpool <= (1 << 24));

    auto * ids = ggml_cast(ctx, ggml_arange(ctx, 0.0f, (float) (n*kpool), 1.0f), GGML_TYPE_I32);
    auto * cells = ggml_view_1d(ctx, pool_cells, n_pool - n, n*sizeof(int32_t));
    auto * idxs = ggml_view_1d(ctx, pool_idxs, (n_pool - n)*kpool, n*kpool*sizeof(int32_t));
    return {
        ggml_concat(ctx, ggml_view_1d(ctx, ids, n, 0), cells, 0),
        ggml_reshape_2d(ctx, ggml_concat(ctx, ids, idxs, 0), kpool, n_pool),
    };
}

// With every visible pool selected, scores cannot change the order of the IDs.
inline void llama_qsa_select_all(
        const ggml_tensor * pool_rng, const ggml_tensor * pool_idxs, const ggml_tensor * tail_idxs, ggml_tensor * ids) {
    GGML_ASSERT(ggml_backend_buffer_is_host(ids->buffer));
    const auto * ranges = (const int32_t *) pool_rng->data;
    const auto * cells  = (const int32_t *) pool_idxs->data;
    const auto * tails  = (const int32_t *) tail_idxs->data;
    const int64_t kpool = pool_idxs->ne[0];
    const int64_t n_sel = ids->ne[0];
    for (int64_t i = 0; i < ids->ne[1]; ++i) {
        const int32_t lo = ranges[2*i];
        const int32_t hi = ranges[2*i + 1];
        GGML_ASSERT(0 <= lo && lo <= hi && hi < pool_idxs->ne[1]);
        GGML_ASSERT((hi - lo)*kpool + kpool - 1 <= n_sel);
        auto * row = (int32_t *) ids->data + i*n_sel;
        auto * out = std::copy(cells + lo*kpool, cells + hi*kpool, row);
        for (int64_t j = 0; j < kpool - 1; ++j) {
            const int32_t tail = tails[i*(kpool - 1) + j];
            if (tail != -1) {
                *out++ = tail;
            }
        }
        std::fill(out, row + n_sel, -1);
    }
}
