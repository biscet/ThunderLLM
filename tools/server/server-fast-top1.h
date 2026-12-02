#pragma once

#include <cmath>
#include <cfenv>
#include <cfloat>

// The generic libstdc++ partial_sort(first, first+1, end) uses a one-element
// heap. Every strict record high is swapped with the current first element.
// Reproduce the resulting permutation before adding expf terms to the float sum.
struct server_raw_top1_probs {
    int top_id;
    float top_prob;
    float sampled_prob;
};

static inline bool server_raw_top1(const float * logits, int n, int sampled, server_raw_top1_probs & out) {
#if defined(__GLIBCXX__) && !defined(__FAST_MATH__) && FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_EVAL_METHOD == 0
    if (logits == nullptr || n <= 0 || sampled < 0 || sampled >= n || std::fegetround() != FE_TONEAREST) {
        return false;
    }

    int top = 0;
    float maximum = logits[0];
    if (!std::isfinite(maximum)) {
        return false;
    }
    for (int i = 1; i < n; ++i) {
        const float value = logits[i];
        if (!std::isfinite(value)) {
            return false;
        }
        if (value > maximum) {
            maximum = value;
            top = i;
        }
    }

    // At every point sum >= 1. For binary32 round-to-nearest, a positive
    // addend strictly below 2^-24 rounds away. expf(-17) = 4.14e-8 < 2^-24
    // with ample margin. This shortcut applies only to the reduction; the
    // returned probability of a non-top sampled token still uses expf.
    const auto accumulate = [maximum](float sum, float logit) {
        const float delta = logit - maximum;
        return delta > -17.0f ? sum + expf(delta) : sum;
    };
    float sum = 1.0f; // expf(maximum - maximum), the head of the reordered array
    float record = logits[0];
    for (int i = 1; i <= top; ++i) {
        float value = logits[i];
        if (value > record) {
            const float displaced = record;
            record = value;
            value = displaced;
        }
        sum = accumulate(sum, value);
    }
    // Beyond the first absolute maximum there are no further heap swaps.
    for (int i = top + 1; i < n; ++i) {
        sum = accumulate(sum, logits[i]);
    }

    out.top_id = top;
    out.top_prob = 1.0f / sum;
    out.sampled_prob = sampled == top ? out.top_prob : expf(logits[sampled] - maximum) / sum;
    return true;
#else
    (void) logits;
    (void) n;
    (void) sampled;
    (void) out;
    return false;
#endif
}
