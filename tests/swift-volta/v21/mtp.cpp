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
#include <string_view>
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

struct mixer {
    ggml_tensor *inj, *post, *mul, *v, *extra, *sc, *lo, *up, *pre, *act, *raw;

    mixer(ggml_context * c,
          ggml_cgraph *  g,
          ggml_tensor *  x,
          ggml_tensor *  res,
          ggml_tensor *  prev,
          ggml_tensor *  gamma,
          ggml_tensor *  down,
          ggml_tensor *  w) {
        const int nt = res->ne[2];
        post         = res;
        inj          = nullptr;
        if (prev) {
            inj      = ggml_view_2d(c, prev, 4, nt, 260 * 4, 256 * 4);
            auto * p = ggml_scale(c, ggml_sigmoid(c, inj), 2.f);
            post     = ggml_dsv4_hc_post(c, x, res, p, nullptr);
        }
        mul   = ggml_mul(c, ggml_rms_norm(c, post, 1.e-6f), gamma);
        v     = ggml_reshape_2d(c, mul, 8192, nt);
        extra = ggml_reshape_3d(c, v, 2048, 4, nt);
        ggml_build_forward_expand(g, extra);
        raw = ggml_mul_mat(c, down, v);
        sc  = ggml_scale(c, raw, .25f);
        lo  = ggml_view_2d(c, sc, 256, nt, 260 * 4, 0);
        act = ggml_silu(c, lo);
        up  = ggml_mul_mat(c, w, act);
        pre = ggml_dsv4_hc_pre_gated(c, extra, ggml_reshape_3d(c, up, 2048, 4, nt), 0.25f);
        ggml_build_forward_expand(g, pre);
    }
};

static void test(int nt, int kind, FILE * f) {
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto *                     c     = ggml_init({ 8ul << 20, nullptr, true });
    auto *                     g     = ggml_new_graph(c);
    auto *                     w     = ggml_new_tensor_2d(c, GGML_TYPE_Q5_K, 256, 8192);
    auto *                     w2    = ggml_new_tensor_2d(c, GGML_TYPE_Q5_K, 256, 8192);
    auto *                     res   = ggml_new_tensor_3d(c, GGML_TYPE_F32, 2048, 4, nt);
    auto *                     gamma = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 4);
    auto *                     down  = ggml_new_tensor_2d(c, GGML_TYPE_Q5_K, 8192, 260);
    auto *                     down2 = ggml_new_tensor_2d(c, GGML_TYPE_Q5_K, 8192, 260);
    mixer                      a(c, g, nullptr, res, nullptr, gamma, down, w);
    mixer                      b(c, g, a.pre, a.post, a.sc, gamma, down2, w2);
    std::vector<ggml_tensor *> out = { a.pre, a.mul, a.up, b.post, b.mul, b.sc, b.up, b.pre };
    if (kind == 0) {
        out.push_back(a.sc);
    }
    if (kind == 3) {
        out.push_back(a.raw);
        out.push_back(b.act);
    }
    for (auto t : out) {
        ggml_set_output(t);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(c, backend);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (kind == 1 || kind == 2) {
        a.sc->data = a.lo->data = kind == 1 ? b.post->data : b.mul->data;
        b.inj->data             = (float *) a.sc->data + 256;
    }
    fill(w, .02f);
    fill(down, .03f);
    fill(w2, .03f);
    fill(down2, .04f);
    for (int i = 0; i < 32; i++) {
        fill(res, i == 0 ? 0.f : i % 4 == 0 ? .00001f : i % 3 == 0 ? 40.f : 2.5f);
        fill(gamma, i % 5 == 1 ? 1.7f : i % 7 == 0 ? .0001f : 3.f);
        assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        for (auto * t : out) {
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
        for (int p = 0; p < 250; p++) {
            assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
                        250);
    }
    std::sort(times.begin(), times.end());
    fprintf(stderr, "tested HC pair alias=%d median %.2f us\n", kind, times[3]);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    assert(argc == 3);
    const std::string_view arg = argv[2];
    assert(arg == "1" || arg == "4");
    const int nt = arg == "1" ? 1 : 4;
    FILE *    f  = fopen(argv[1], "wb");
    assert(f);
    for (int i = 0; i < 4; i++) {
        rng.seed(627262);
        test(nt, i, f);
    }
    assert(fclose(f) == 0);
}
