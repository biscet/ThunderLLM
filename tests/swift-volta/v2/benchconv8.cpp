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

// 4-token replay, plus fallbacks when CONT must be preserved or the shape differs.
static void test(int nt, bool keep_cont, FILE * file) {
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto *                     ctx   = ggml_init({ 8ul << 20, nullptr, true });
    auto *                     graph = ggml_new_graph(ctx);
    auto *                     x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8192, nt + 3, 1);
    auto *                     w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8192);
    std::vector<ggml_tensor *> outputs;
    constexpr int              repetitions = 8;
    for (int i = 0; i < repetitions; ++i) {
        auto * cont = ggml_cont(ctx, ggml_transpose(ctx, x));
        auto * conv = ggml_ssm_conv(ctx, cont, w);
        auto * y    = ggml_silu(ctx, conv);
        if (keep_cont) {
            ggml_set_output(cont);
            outputs.push_back(cont);
        }
        ggml_set_output(y);
        ggml_build_forward_expand(graph, y);
        outputs.push_back(y);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);
    std::mt19937                          rng(627262);
    std::uniform_real_distribution<float> random(-1.f, 1.f);
    std::vector<float>                    vals(ggml_nelements(x));
    std::vector<float>                    weights(ggml_nelements(w));
    for (int rep = 0; rep < 40; ++rep) {
        for (auto & v : vals) {
            v = random(rng) * (rep <= 1 ? 0.f : 0.13f * rep);
        }
        ggml_backend_tensor_set(x, vals.data(), 0, ggml_nbytes(x));
        for (auto & v : weights) {
            v = random(rng) * (rep % 3 == 0 ? 119.f : rep % 3 == 1 ? 0.003f : 5.f);
        }
        ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        for (auto * output : { outputs.front(), outputs.back() }) {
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
    fprintf(stderr, "SSM nt=%d keep_CONT=%d min %.3f median %.3f max %.3f us\n", nt, int(keep_cont), times.front(),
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
