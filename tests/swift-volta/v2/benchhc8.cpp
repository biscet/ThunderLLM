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

static std::mt19937 rng(627262);

static void fill(ggml_tensor * t, float scale) {
    std::vector<float> vals(ggml_nelements(t));
    for (auto & x : vals) {
        x = scale * std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, vals.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<char> data(ggml_nbytes(t));
        size_t            used = ggml_quantize_chunk(t->type, vals.data(), data.data(), 0, t->ne[1], t->ne[0], nullptr);
        assert(used == data.size());
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
}

static void test(bool norm, int m, FILE * f) {
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto * c       = ggml_init({ 8ul << 20, nullptr, true });
    auto * g       = ggml_new_graph(c);
    auto * inj_all = ggml_new_tensor_2d(c, GGML_TYPE_F32, 260, m);
    auto * w       = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 256, 8192);
    auto * x       = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, m);
    auto * res     = ggml_new_tensor_3d(c, GGML_TYPE_F32, 2048, 4, m);
    auto * gamma   = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 4);
    auto * down    = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 8192, 260);
    auto * inj     = ggml_view_2d(c, inj_all, 4, m, 260 * 4, 256 * 4);
    auto * p       = ggml_scale(c, ggml_sigmoid(c, inj), 2.f);
    auto * post    = ggml_dsv4_hc_post(c, x, res, p, nullptr);
    auto * mul     = ggml_mul(c, ggml_rms_norm(c, post, 1.e-6f), gamma);
    auto * v       = ggml_reshape_2d(c, mul, 8192, m);
    auto * extra   = ggml_reshape_3d(c, v, 2048, 4, m);
    ggml_build_forward_expand(g, extra);
    auto * raw = ggml_mul_mat(c, down, v);
    auto * sc  = ggml_scale(c, raw, .25f);
    auto * lo  = ggml_view_2d(c, sc, 256, m, 260 * 4, 0);
    auto * s   = ggml_silu(c, lo);
    auto * up  = ggml_mul_mat(c, w, s);
    ggml_set_output(up);
    ggml_set_output(post);
    ggml_set_output(mul);
    ggml_set_output(sc);
    auto * mixed = ggml_dsv4_hc_pre_gated(c, extra, ggml_reshape_3d(c, up, 2048, 4, m), 0.25f);
    ggml_set_output(mixed);
    ggml_build_forward_expand(g, mixed);
    auto buf = ggml_backend_alloc_ctx_tensors(c, backend);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill(w, .02f);
    fill(down, .03f);
    for (int i = 0; i < 36; i++) {
        fill(inj_all, (i == 0 ? 0.f : i % 3 == 0 ? 40.f : 2.5f));
        fill(x, .32f * i);
        fill(res, 1.3f);
        fill(gamma, 1.7f);
        assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        for (auto * t : { sc, up, post, mul, mixed }) {
            std::vector<float> v(ggml_nelements(t));
            ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
            for (auto value : v) {
                assert(std::isfinite(value));
            }
            assert(fwrite(v.data(), sizeof(float), v.size(), f) == v.size());
        }
    }
    std::vector<double> times;
    for (int r = 0; r < 7; r++) {
        auto start = std::chrono::steady_clock::now();
        for (int p = 0; p < 450; p++) {
            assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
                        450);
    }
    std::sort(times.begin(), times.end());
    fprintf(stderr, "tested m=%d norm=%d median %.2f us\n", m, norm, times[3]);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    test(true, 4, f);
    fclose(f);
}
