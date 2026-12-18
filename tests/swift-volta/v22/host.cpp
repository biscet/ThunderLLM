#ifdef NDEBUG
#    undef NDEBUG
#endif
#include "../../../ggml/src/ggml-cuda/swift-config.cuh"
#include "../../../src/llama-swift-quant.h"
#include "../../../src/llama-swift.h"

#include <cassert>
#include <cmath>
#include <cstdio>

int main() {
    int count = 0;
    for (int i = 0; i <= 40; ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        for (auto * key :
             { "attn_q", "attn_k", "attn_v", "attn_output", "ssm_beta_alpha", "ssm_out", "attn_qkv_gate" }) {
            assert(swift_projection_name(prefix + key + ".weight") == (i < 40));
        }
        for (auto * key : { "attn_q_norm", "ffn_gate_inp", "nextn.eh_proj", "indexer.q_proj", "ssm_conv1d" }) {
            assert(!swift_projection_name(prefix + key + ".weight"));
        }
    }
    for (auto * key : { "output.weight", "blk..attn_k.weight", "blk.7.attn_q.bias", "blk.-1.attn_q.weight" }) {
        assert(!swift_projection_name(key));
    }
    unsetenv("THUNDER_SWIFT_PIN14");
    const char * names[] = { "THUNDER_SWIFT_VOLTA_V2", "THUNDER_SWIFT_VOLTA_V21", "THUNDER_SWIFT_VOLTA_V22" };
    for (int bits = 0; bits < 16; ++bits) {
        setenv("THUNDER_SWIFT_VOLTA", "1", 1);
        for (int j = 0; j < 3; ++j) {
            if (bits & (1 << j)) {
                setenv(names[j], "0", 1);
            } else {
                unsetenv(names[j]);
            }
        }
        setenv("THUNDER_SWIFT_FAST", bits & 8 ? "1" : "0", 1);
        assert(llama_swift_fast_enabled() == (bits == 8));
        assert((swift_cuda_v22_setting("THUNDER_SWIFT_PIN14", "5", true) != nullptr) == (bits == 8));
        assert(llama_swift_v22_enabled() == ((bits & 7) == 0));
    }
    uint32_t state = 17;
    for (int sample = 0; sample < 1024; ++sample) {
        float w[32];
        for (float & v : w) {
            state = 1664525u * state + 1013904223u;
            v     = sample ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(float(int(state >> 16) - 32768) / 65536.f)) : 0.f;
        }
        uint8_t bytes[34];
        assert(ggml_quantize_chunk(GGML_TYPE_Q8_0, w, bytes, 0, 1, 32, nullptr) == 34);
        auto error = [&]() {
            ggml_fp16_t half;
            std::memcpy(&half, bytes, 2);
            const float scale  = ggml_fp16_to_fp32(half);
            double      result = 0;
            for (int j = 0; j < 32; ++j) {
                double d = w[j] - scale * int8_t(bytes[j + 2]);
                result += d * d;
            }
            return result;
        };
        double before = error();
        swift_fit14(w, bytes, 32);
        assert(ggml_validate_row_data(GGML_TYPE_Q8_0, bytes, 34));
        assert(error() <= before);
        count += error() < before;
    }
    assert(count > 0);
    printf("v14 switches and projections passed, %d of 1024 Q8_0 blocks improved.\n", count);
}
