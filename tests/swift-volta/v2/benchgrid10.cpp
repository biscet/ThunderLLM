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

// Measure one shared 2 MiB router matrix and 16 distinct matrices to
// separate warm cache results from memory streaming.
static void test(ggml_backend_t be, FILE * file, int n) {
    auto *                     c = ggml_init({ 8ul << 20, nullptr, true });
    auto *                     g = ggml_new_graph(c);
    auto *                     x = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 4);
    std::vector<ggml_tensor *> w(n), y(16);
    for (auto & t : w) {
        t = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 256);
        ggml_set_name(t, "blk.0.ffn_gate_inp.weight");
    }
    int index = 0;
    for (auto & t : y) {
        t = ggml_mul_mat(c, w[index++ % n], x);
        ggml_set_output(t);
        ggml_build_forward_expand(g, t);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(610017);
    auto         rnd = [&]() {
        return std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    };
    std::vector<float> bank(2048 * 256), data(2048 * 4), result(256 * 4);
    for (auto * t : w) {
        for (auto & a : bank) {
            a = rnd() * 0.03f;
        }
        ggml_backend_tensor_set(t, bank.data(), 0, ggml_nbytes(t));
    }
    for (int j = 0; j < 20; ++j) {
        for (auto & a : data) {
            a = rnd() * (j == 0 ? 0.f : j % 3 == 0 ? 1.e-6f : j % 3 == 1 ? 100.f : 1.f);
        }
        ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
        assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        for (auto * t : y) {
            ggml_backend_tensor_get(t, result.data(), 0, ggml_nbytes(t));
            for (auto a : result) {
                assert(std::isfinite(a));
            }
            assert(fwrite(result.data(), 4, result.size(), file) == result.size());
        }
    }
    std::vector<double> times;
    for (int rep = -1; rep < 9; ++rep) {
        auto t = std::chrono::steady_clock::now();
        for (int z = 0; z < 120; ++z) {
            assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(be);
        if (rep >= 0) {
            times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() /
                            (120 * 16));
        }
    }
    std::sort(times.begin(), times.end());
    fprintf(stderr, "grid banks=%d min %.3f median %.3f max %.3f us\n", n, times.front(), times[4], times.back());
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    auto be = ggml_backend_cuda_init(0);
    assert(be);
    test(be, f, 1);
    test(be, f, 16);
    ggml_backend_free(be);
    assert(fclose(f) == 0);
}
