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

    void alias_previous(mixer & a, ggml_tensor * slab, int kind) {
        // Original source reads finish before the next operator reuses
        // their storage. Force a partial residual overlap to test scratch.
        a.post->data = slab->data;
        mul->data = v->data = extra->data = (float *) slab->data + 8192;
        if (kind == 1) {
            // Previous injection is in the new post destination.
            a.sc->data = a.lo->data = post->data;
            inj->data               = (float *) a.sc->data + 256;
        } else {
            // ...or at the far end of the norm destination.
            a.sc->data = a.lo->data = (float *) slab->data + 34048;
            inj->data               = (float *) a.sc->data + 256;
        }
    }
};

static void test(int kind, FILE * f) {
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto * c       = ggml_init({ 8ul << 20, nullptr, true });
    auto * g       = ggml_new_graph(c);
    auto * inj_all = ggml_new_tensor_2d(c, GGML_TYPE_F32, 260, 4);
    auto * w       = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 256, 8192);
    auto * x       = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 4);
    auto * res     = ggml_new_tensor_3d(c, GGML_TYPE_F32, 2048, 4, 4);
    auto * gamma   = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 4);
    auto * down    = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 8192, 260);
    auto * slab    = ggml_new_tensor_1d(c, GGML_TYPE_F32, 65536);
    mixer  a(c, g, x, res, inj_all, gamma, down, w);
    mixer  b(c, g, a.pre, a.post, a.sc, gamma, down, w);
    for (auto t : { a.pre, b.post, b.sc, b.up, b.pre }) {
        ggml_set_output(t);
    }
    if (kind == 3) {
        ggml_set_output(b.mul);  // exposed norm disables the private path
    }
    auto buf = ggml_backend_alloc_ctx_tensors(c, backend);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (kind) {
        b.alias_previous(a, slab, kind);
    }
    fill(w, .02f);
    fill(down, .03f);
    for (int i = 0; i < 15; i++) {
        fill(inj_all, (i == 0 ? 0.f : i % 3 == 0 ? 40.f : 2.5f));
        fill(x, .32f * i);
        fill(res, 1.3f);
        fill(gamma, 1.7f);
        assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        for (auto * t : { a.pre, b.post, b.sc, b.up, b.pre, kind == 3 ? b.mul : nullptr }) {
            if (!t) {
                continue;
            }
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
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    for (int i = 0; i < 4; i++) {
        rng.seed(627262);
        test(i, f);
    }
    fclose(f);
}
