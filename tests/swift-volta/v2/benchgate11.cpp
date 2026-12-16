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
#include <string>
#include <vector>
static std::mt19937 rng(392);

static void fill(ggml_tensor * t) {
    std::vector<float> p(t->ne[0] * t->ne[1]);
    for (auto & x : p) {
        x = std::uniform_real_distribution<float>(-.12f, .12f)(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        assert(ggml_nbytes(t) % (p.size() * 4) == 0);
        for (size_t i = 0; i < ggml_nbytes(t); i += p.size() * 4) {
            std::rotate(p.begin(), p.begin() + 3, p.end());
            ggml_backend_tensor_set(t, p.data(), i, p.size() * 4);
        }
        return;
    }
    std::vector<unsigned char> data(ggml_nbytes(t) / t->ne[2]);
    std::vector<float>         imp(t->ne[0], 1.f);
    assert(ggml_quantize_chunk(t->type, p.data(), data.data(), 0, t->ne[1], t->ne[0],
                               t->type == GGML_TYPE_IQ4_XS ? imp.data() : nullptr) == data.size());
    for (int j = 0; j < t->ne[2]; ++j) {
        std::rotate(data.begin(), data.begin() + ggml_row_size(t->type, t->ne[0]), data.end());
        ggml_backend_tensor_set(t, data.data(), j * data.size(), data.size());
    }
}

// Gate-only verification, with independent token activations and fixed expert IDs.
// Compare the entire F16 output against v10 before comparing timings.
static void test(ggml_backend_t be, ggml_type up, FILE * f) {
    auto * c      = ggml_init({ 8ul << 20, nullptr, true });
    auto * g      = ggml_new_graph(c);
    auto * a      = ggml_new_tensor_3d(c, up, 2048, 1024, 256);
    auto * x      = ggml_new_tensor_3d(c, GGML_TYPE_F32, 2048, 1, 4);
    auto * routes = ggml_new_tensor_2d(c, GGML_TYPE_I32, 256, 4);
    auto * ids    = ggml_view_2d(c, routes, 8, 4, 256 * sizeof(int32_t), 0);
    auto * h      = ggml_mul_mat_id_swiglu(c, a, x, ids);
    ggml_set_output(h);
    ggml_build_forward_expand(g, h);
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill(a);
    std::vector<float>    input(2048 * 4);
    std::vector<int32_t>  id(256 * 4, -1);
    std::vector<uint16_t> out(512 * 8 * 4);
    for (int n : { 8, 20, 24, 28, 32 }) {
        for (int iter = 0; iter < 24; iter++) {
            for (int t = 0; t < 4; t++) {
                for (int r = 0; r < 8; r++) {
                    id[256 * t + r] = (((8 * t + r) % n) * 29 + iter * 129 + 255) % 256;
                }
                std::shuffle(id.begin() + 256 * t, id.begin() + 256 * t + 8, rng);
            }
            for (int j = 0; j < 4 * 2048; j++) {
                const float v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
                input[j]      = iter == 0 ? 0.f :
                                iter == 1 ? (j % 32 == 0 ? 127.f : float(j % 23) - 11.5f) * .03125f :
                                            v * (iter % 3 == 0 ? 0.00015f :
                                                 iter % 3 == 1 ? 2.f :
                                                                 .35f);
            }
            ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(routes, id.data(), 0, ggml_nbytes(routes));
            assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(h, out.data(), 0, ggml_nbytes(h));
            assert(fwrite(out.data(), 2, out.size(), f) == out.size());
        }
        std::vector<double> times;
        for (int j = -1; j < 9; j++) {
            auto t = std::chrono::steady_clock::now();
            for (int z = 0; z < 80; z++) {
                assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(be);
            if (j >= 0) {
                times.push_back(
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 80);
            }
        }
        std::sort(times.begin(), times.end());
        printf("gate11 type=%d unique=%d min %.3f median %.3f max %.3f us\n", up, n, times.front(), times[4],
               times.back());
        fflush(stdout);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    auto b = ggml_backend_cuda_init(0);
    assert(b);
    for (auto up : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS }) {
        test(b, up, f);
    }
    ggml_backend_free(b);
    fclose(f);
}
