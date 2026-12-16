#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// Keep independent Q and K outputs. Include unequal epsilons and scales,
// and force the original paths with unequal token count or a protected node.
static void test(int nt, bool keep_rms, FILE * file) {
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto *                     ctx   = ggml_init({ 8ul << 20, nullptr, true });
    auto *                     graph = ggml_new_graph(ctx);
    auto *                     x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8192, nt, 1);
    std::vector<ggml_tensor *> outputs;
    constexpr int              repetitions = 12;
    for (int i = 0; i < repetitions; ++i) {
        for (int key = 0; key < 2; ++key) {
            auto *     v         = ggml_view_4d(ctx, x, 128, 16, nt, 1, 128 * sizeof(float), 8192 * sizeof(float),
                                                8192 * nt * sizeof(float), key * 2048 * sizeof(float));
            const bool alternate = i % 2 && key;
            auto *     rms       = ggml_rms_norm(ctx, v, alternate ? 0.00015f : 1.e-6f / 128.f);
            auto *     y         = ggml_scale(ctx, rms, alternate ? -0.035f : 1.f / std::sqrt(128.f));
            if (keep_rms) {
                ggml_set_output(rms);
                outputs.push_back(rms);
            }
            ggml_set_output(y);
            ggml_build_forward_expand(graph, y);
            outputs.push_back(y);
        }
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);
    std::mt19937                          rng(627262);
    std::uniform_real_distribution<float> random(-1.f, 1.f);
    std::vector<float>                    vals(ggml_nelements(x));
    for (int rep = 0; rep < 40; ++rep) {
        for (auto & v : vals) {
            v = random(rng) * (rep == 0 ? 0.f : rep % 3 == 0 ? 1.e-7f : 0.435f * rep);
        }
        ggml_backend_tensor_set(x, vals.data(), 0, ggml_nbytes(x));
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        for (int ix = 0; ix < (keep_rms ? 8 : 4); ++ix) {
            auto *             output = outputs[ix];
            std::vector<float> result(ggml_nelements(output));
            ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
            for (float v : result) {
                assert(std::isfinite(v));
            }
            assert(fwrite(result.data(), sizeof(float), result.size(), file) == result.size());
        }
    }
    std::vector<double> times;
    for (int rep = -1; rep < 9; rep++) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 160; ++i) {
            assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        const auto end = std::chrono::steady_clock::now();
        if (rep >= 0) {
            times.push_back(std::chrono::duration<double, std::micro>(end - start).count() / (160 * repetitions));
        }
    }
    std::sort(times.begin(), times.end());
    fprintf(stderr, "QK norm nt=%d keep_RMS=%d min %.3f median %.3f max %.3f us\n", nt, int(keep_rms), times.front(),
            times[4], times.back());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * file = fopen(argv[1], "wb");
    assert(file);
    test(4, false, file);
    test(3, false, file);
    test(4, true, file);
    fclose(file);
}
