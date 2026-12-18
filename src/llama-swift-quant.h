#pragma once
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

// Two steps of local least squares per block. A proposal is kept only
// when it improves squared reconstruction error at the stored FP16 scale.
// Apply only to backbone projections. Keep the output head on standard Q8_0.
static void swift_fit14(const float * w, uint8_t * blocks, size_t count) {
    for (size_t j = 0; j < count; j += 32, blocks += 34) {
        ggml_fp16_t half;
        std::memcpy(&half, blocks, 2);
        float d = ggml_fp16_to_fp32(half);
        if (!(d > 0.f)) {
            continue;
        }
        int8_t q[32];
        std::memcpy(q, blocks + 2, 32);
        float best = 0.f;
        for (int i = 0; i < 32; ++i) {
            const float e = w[j + i] - d * q[i];
            best += e * e;
        }
        for (int step = 0; step < 2; ++step) {
            float dot = 0.f;
            int   nn  = 0;
            for (int i = 0; i < 32; ++i) {
                dot += w[j + i] * q[i];
                nn += int(q[i]) * int(q[i]);
            }
            if (!nn) {
                break;
            }
            half             = ggml_fp32_to_fp16(dot / nn);
            const float next = ggml_fp16_to_fp32(half);
            if (!(next > 0.f) || next == d) {
                break;
            }
            d                = next;
            const float inv  = 1.f / d;
            float       cost = 0.f;
            for (int i = 0; i < 32; ++i) {
                const float val  = w[j + i] * inv;
                const int   code = (int) (val + (val < 0.f ? -0.5f : 0.5f));
                q[i]             = int8_t(std::max(-127, std::min(127, code)));
                const float e    = w[j + i] - d * q[i];
                cost += e * e;
            }
            if (!(cost < best)) {
                break;
            }
            best = cost;
            std::memcpy(blocks, &half, 2);
            std::memcpy(blocks + 2, q, 32);
        }
    }
}

static inline bool swift_projection_name(const std::string & name) {
    if (name.compare(0, 4, "blk.")) {
        return false;
    }
    size_t i     = 4;
    int    layer = 0;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        layer = layer * 10 + (name[i++] - '0');
        if (layer >= 40) {
            return false;
        }
    }
    if (i == 4 || i >= name.size() || name[i] != '.') {
        return false;
    }
    const auto suffix = name.substr(i + 1);
    return suffix == "attn_qkv_gate.weight" || suffix == "attn_q.weight" || suffix == "attn_k.weight" ||
           suffix == "attn_v.weight" || suffix == "attn_output.weight" || suffix == "ssm_beta_alpha.weight" ||
           suffix == "ssm_out.weight";
}
