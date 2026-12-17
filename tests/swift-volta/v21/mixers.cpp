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
    ggml_tensor *inj, *post, *mul, *v, *extra, *sc, *lo, *up, *pre;

    mixer(ggml_context * c,
          ggml_cgraph *  g,
          ggml_tensor *  x,
          ggml_tensor *  res,
          ggml_tensor *  prev,
          ggml_tensor *  gamma,
          ggml_tensor *  down,
          ggml_tensor *  w) {
        inj      = ggml_view_2d(c, prev, 4, 4, 260 * 4, 256 * 4);
        auto * p = ggml_scale(c, ggml_sigmoid(c, inj), 2.f);
        post     = ggml_dsv4_hc_post(c, x, res, p, nullptr);
        mul      = ggml_mul(c, ggml_rms_norm(c, post, 1.e-6f), gamma);
        v        = ggml_reshape_2d(c, mul, 8192, 4);
        extra    = ggml_reshape_3d(c, v, 2048, 4, 4);
        ggml_build_forward_expand(g, extra);
        sc  = ggml_scale(c, ggml_mul_mat(c, down, v), .25f);
        lo  = ggml_view_2d(c, sc, 256, 4, 260 * 4, 0);
        up  = ggml_mul_mat(c, w, ggml_silu(c, lo));
        pre = ggml_dsv4_hc_pre_gated(c, extra, ggml_reshape_3d(c, up, 2048, 4, 4), 0.25f);
        ggml_build_forward_expand(g, pre);
    }
};

static void test(int kind, FILE * f, std::string_view mode) {
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto *                     c       = ggml_init({ 8ul << 20, nullptr, true });
    auto *                     g       = ggml_new_graph(c);
    auto *                     inj_all = ggml_new_tensor_2d(c, GGML_TYPE_F32, 260, 4);
    auto *                     w       = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 256, 8192);
    auto *                     x       = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 4);
    auto *                     res     = ggml_new_tensor_3d(c, GGML_TYPE_F32, 2048, 4, 4);
    auto *                     gamma   = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 4);
    auto *                     down    = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 8192, 260);
    mixer                      a(c, g, x, res, inj_all, gamma, down, w);
    std::vector<ggml_tensor *> weights = { w, down };
    mixer                      b       = a;
    std::vector<ggml_tensor *> logits;
    for (int k = 1; k < 8; ++k) {
        auto * wu = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 256, 8192);
        auto * wd = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 8192, 260);
        weights.push_back(wu);
        weights.push_back(wd);
        b = mixer(c, g, b.pre, b.post, b.sc, gamma, wd, wu);
        if (mode != "stage") {
            continue;
        }
        const int     d   = (k == 3 && kind > 0) ? 8192 : (k == 5 && kind > 0) ? 12288 : 256;
        ggml_tensor * mat = ggml_new_tensor_2d(c, d == 256 ? GGML_TYPE_F32 : GGML_TYPE_F16, 2048, d);
        ggml_format_name(mat,
                         d == 256  ? "blk.%d.ffn_gate_inp.weight" :
                         d == 8192 ? "blk.%d.attn_q.weight" :
                                     "blk.%d.attn_qkv_gate.weight",
                         k);
        weights.push_back(mat);
        auto * proj = ggml_mul_mat(c, mat, b.pre);
        ggml_build_forward_expand(g, proj);
        ggml_set_output(proj);
        logits.push_back(proj);
    }
    for (auto t : { a.pre, b.post, b.sc, b.up, b.pre }) {
        ggml_set_output(t);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(c, backend);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto t : weights) {
        fill(t, t->ne[0] == 256 ? .02f : .03f);
    }
    const bool stress = mode == "stress";
    for (int i = 0; i < (stress ? 22 : 15); i++) {
        fill(inj_all, (i == 0 ? 0.f : i % 3 == 0 ? 40.f : 2.5f));
        if (stress) {
            fill(x, i == 0 ? 0.f : .8f * i);
            fill(res, i == 0 ? 0.f : 1.f + i * .1f);
            fill(gamma, i % 5 == 1 ? 0.f : .1f + i * .12f);
        } else {
            fill(x, .32f * i);
            fill(res, 1.3f);
            fill(gamma, 1.7f);
        }
        assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        auto outputs = logits;
        for (auto * t : { a.pre, b.post, b.sc, b.up, b.pre }) {
            outputs.push_back(t);
        }
        for (auto * t : outputs) {
            std::vector<float> v(ggml_nelements(t));
            ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
            for (auto value : v) {
                assert(std::isfinite(value));
            }
            assert(fwrite(v.data(), sizeof(float), v.size(), f) == v.size());
        }
    }
    if (!stress) {
        std::vector<double> times;
        for (int r = 0; r < 7; r++) {
            auto start = std::chrono::steady_clock::now();
            for (int p = 0; p < 100; p++) {
                assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(backend);
            times.push_back(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 100);
        }
        std::sort(times.begin(), times.end());
        fprintf(stderr, "tested HC 8 mixers mode=%s variant=%d median %.2f us\n", mode.data(), kind, times[3]);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    assert(argc == 3);
    const std::string_view mode = argv[2];
    assert(mode == "cold" || mode == "stress" || mode == "stage");
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    if (mode == "stress") {
        for (int i = 0; i < 5; i++) {
            rng.seed(8077 + 1009 * i);
            test(0, f, mode);
        }
    } else {
        for (int i = 0; i < (mode == "stage" ? 2 : 1); i++) {
            rng.seed(627262);
            test(i, f, mode);
        }
    }
    assert(fclose(f) == 0);
}
