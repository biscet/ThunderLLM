// Check both halves of every IQ4_XS sub-block against ggml's CPU dequantizer.
// Run with a single sm_70 CUDA device visible.
#include "ggml-alloc.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static float f16(float value) {
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));
}

int main() {
    auto gpu = ggml_backend_cuda_init(0);
    if (!gpu) {
        return 1;
    }
    constexpr int k = 512, m = 512, rows = 128, experts = 7, slots = 2;
    auto * ctx = ggml_init({8 << 20, nullptr, true});
    auto * bank = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ4_XS, k, rows, experts);
    auto * in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, m);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, slots, m);
    auto * y = ggml_mul_mat_id_swiglu(ctx, bank, in, ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf || !ggml_backend_supports_op(gpu, y)) {
        std::fprintf(stderr, "IQ4_XS SwiGLU prefill unavailable\n");
        return 1;
    }
    std::mt19937 rng(1234);
    std::vector<uint8_t> raw(ggml_nbytes(bank));
    for (auto & v : raw) {
        v = uint8_t(rng());
    }
    for (size_t i = 0; i < raw.size(); i += ggml_type_size(GGML_TYPE_IQ4_XS)) {
        auto scale = ggml_fp32_to_fp16((int(rng() % 1024) - 512) * 1e-6f);
        std::memcpy(raw.data() + i, &scale, sizeof(scale));
    }
    std::vector<float> w(ggml_nelements(bank)), x(k*m, 0);
    ggml_get_type_traits(GGML_TYPE_IQ4_XS)->to_float(raw.data(), w.data(), w.size());
    for (auto & v : w) {
        v = f16(v);
    }
    std::vector<int32_t> select(m*slots);
    for (int t = 0; t < m; ++t) {
        x[t*k+t] = 1;
        select[t*slots] = t % experts;
        select[t*slots+1] = (t+3) % experts;
    }
    ggml_backend_tensor_set(bank, raw.data(), 0, raw.size());
    ggml_backend_tensor_set(ids, select.data(), 0, ggml_nbytes(ids));
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            for (auto & v : x) {
                v = (int(rng() % 64) - 32) * (1.0f / 512);
            }
        }
        ggml_backend_tensor_set(in, x.data(), 0, ggml_nbytes(in));
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) {
            return 1;
        }
        std::vector<ggml_fp16_t> out(ggml_nelements(y));
        ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        float maxerr = 0;
        for (int j = 0; j < m*slots; ++j) {
            for (int r = 0; r < rows/2; ++r) {
                const float * gate = w.data() + (select[j]*rows + 2*r)*k;
                const float * up = gate + k;
                double g = 0, u = 0;
                for (int i = 0; i < k; ++i) {
                    g += gate[i] * x[(j/slots)*k+i];
                    u += up[i] * x[(j/slots)*k+i];
                }
                const float ref = f16(g / (1.0 + std::exp(-g)) * u);
                const float got = ggml_fp16_to_fp32(out[j*rows/2+r]);
                maxerr = std::max(maxerr, std::fabs(got-ref));
                if (!(std::fabs(got-ref) <= 1e-5f + 0.001f*std::fabs(ref))) {
                    std::fprintf(stderr, "pass %d slot %d row %d: %.8g vs %.8g\n", pass, j, r, got, ref);
                    return 1;
                }
            }
        }
        std::printf("pass=%d outputs=%zu max_abs_error=%.8g\n", pass, out.size(), maxerr);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
}
