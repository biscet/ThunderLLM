// Equal-length Decision packing adapted from mistrjirka/llama.cpp b6186f8 and 55a3197.
// MIT license in licenses/LICENSE-llama.cpp.

#pragma once

#include "llama.h"

#include <cstdlib>
#include <cstring>

// Keep the server scheduler and decoder in agreement. Only these two
// Qwen3.5 protocols evaluate the whole prompt independently per question.
inline bool llama_independent_decision(const llama_model * model) {
    auto matches = [model](const char * key, const char * value) {
        char buf[32];
        const int n = llama_model_meta_val_str(model, key, buf, sizeof(buf));
        return n > 0 && size_t(n) < sizeof(buf) && std::strcmp(buf, value) == 0;
    };
    return matches("general.architecture", "qwen35") &&
           matches("qwen35.attention.causal", "false") &&
           (matches("qwen35.decision.type", "vllm-d3") ||
            (matches("qwen35.decision.type", "pplx-decider") &&
             matches("qwen35.decision.protocol_version", "4")));
}

inline bool llama_pack_equal_enabled() {
    const char * value = std::getenv("LLAMA_NONCAUSAL_PACK_EQUAL");
    // Packed GPU reductions can move probabilities even when labels agree.
    return value && std::strcmp(value, "1") == 0;
}
