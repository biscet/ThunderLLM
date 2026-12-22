#pragma once

#include "llama.h"

#include <cmath>

// Only use this in conjunction with the unmodified top-k sampler. A batch that
// fails validation still exposes full logits through llama_get_logits_ith().
LLAMA_API bool llama_try_checked_topk(llama_context * ctx, int32_t k);
LLAMA_API bool llama_has_checked_topk(const llama_context * ctx);

// Scoped host-side check for stateful score modifiers during synchronous decode.
using swift17_check = bool (*)(void *, const float *, const int32_t *, int, int);
LLAMA_API void swift17_set_probe(swift17_check fn, void * user);

// The CUDA bitonic path returns descending scores. Ties can change partial_sort's
// ordering for a fixed seed, including a tie between ranks k and k+1.
inline bool llama_topk_row_is_unique(const float * scores, int32_t count, int32_t k, float sum) {
    // GPU comparisons may flush subnormals to zero. A cutoff in this range
    // cannot exclude a better candidate among the discarded IDs.
    if (!std::isfinite(sum) || k <= 0 || count <= k || !std::isnormal(scores[k - 1])) {
        return false;
    }
    for (int32_t i = 0; i < count; ++i) {
        if (!std::isfinite(scores[i]) || (i < k && !(scores[i] > scores[i + 1])) ||
                (i > k && scores[i] > scores[k])) {
            return false;
        }
    }
    return true;
}
