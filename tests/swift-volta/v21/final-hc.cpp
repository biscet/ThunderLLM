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

static void test(int kind, FILE * f, bool reuse) {
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto * c     = ggml_init({ 8ul << 20, nullptr, true });
    auto * g     = ggml_new_graph(c);
    auto * w     = ggml_new_tensor_2d(c, GGML_TYPE_Q5_K, 256, 8192);
    auto * res   = ggml_new_tensor_3d(c, GGML_TYPE_F32, 2048, 4, 1);
    auto * gamma = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 4);
    auto * down  = ggml_new_tensor_2d(c, GGML_TYPE_Q5_K, 8192, 256);
    auto * prev  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 260, 1);
    auto * x     = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 1);
    auto * inj   = ggml_view_2d(c, prev, 4, 1, 260 * 4, 256 * 4);
    auto * p     = ggml_scale(c, ggml_sigmoid(c, inj), 2.f);
    auto * post  = ggml_dsv4_hc_post(c, x, res, p, nullptr);
    auto * flat  = ggml_reshape_2d(c, post, 8192, 1);
    auto * ids   = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    auto * out   = ggml_get_rows(c, flat, ids);
    ggml_build_forward_expand(g, out);
    auto * streams = ggml_reshape_3d(c, out, 2048, 4, 1);
    auto * mul     = ggml_mul(c, ggml_rms_norm(c, streams, 1.e-6f), gamma);
    auto * v       = ggml_reshape_2d(c, mul, 8192, 1);
    auto * extra   = ggml_reshape_3d(c, v, 2048, 4, 1);
    ggml_build_forward_expand(g, extra);
    auto * raw = ggml_mul_mat(c, down, v);
    auto * sc  = ggml_scale(c, raw, .25f);
    auto * act = ggml_silu(c, sc);
    auto * up  = ggml_mul_mat(c, w, act);
    auto * pre = ggml_dsv4_hc_pre_gated(c, extra, ggml_reshape_3d(c, up, 2048, 4, 1), 0.25f);
    ggml_build_forward_expand(g, pre);
    std::vector<ggml_tensor *> tensors = { out, mul, raw, up, pre };
    if (reuse) {
        tensors = { out, mul, up, pre };
    } else if (kind != 1) {
        tensors.push_back(post);
    }
    if (kind == 3) {
        tensors.push_back(act);
        tensors.push_back(p);
    }
    for (auto t : tensors) {
        ggml_set_output(t);
    }
    auto * slab = reuse ? ggml_new_tensor_1d(c, GGML_TYPE_F32, 65536) : nullptr;
    auto   buf  = ggml_backend_alloc_ctx_tensors(c, backend);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    // Reproduce the overlapping offsets of a single MTP step in a shared scratch allocation.
    if (reuse) {
        auto addr = [&](size_t o) {
            return (char *) slab->data + o;
        };
        prev->data      = addr(0);
        inj->data       = addr(0x400);
        p->src[0]->data = p->data = addr(0x480);
        x->data                   = addr(0x5300);
        res->data                 = addr(0xa500);
        post->data = flat->data = addr(0x12500);
        out->data = streams->data = addr(0x2500);
        ids->data                 = addr(0x2480);
        mul->src[0]->data = mul->data = v->data = extra->data = addr(0xa500);
        raw->data = sc->data = act->data = addr(0);
        up->data = pre->src[1]->data = addr(0x12500);
        pre->data                    = addr(0);
    } else if (kind == 1) {
        post->data = flat->data = mul->data;
    } else if (kind == 2) {
        post->data = flat->data = res->data;
    }
    fill(w, .02f);
    fill(down, .03f);
    int zero = 0;
    ggml_backend_tensor_set(ids, &zero, 0, 4);
    for (int i = 0; i < 32; i++) {
        fill(res, i == 0 ? 0.f : i % 4 == 0 ? .00001f : i % 3 == 0 ? 40.f : 2.5f);
        fill(gamma, i % 5 == 1 ? 1.7f : i % 7 == 0 ? .0001f : 3.f);
        fill(prev, i % 3 == 0 ? 20.f : 3.f);
        fill(x, i * .3f);
        assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        for (auto * t : tensors) {
            std::vector<float> vals(ggml_nelements(t));
            ggml_backend_tensor_get(t, vals.data(), 0, ggml_nbytes(t));
            for (auto value : vals) {
                assert(std::isfinite(value));
            }
            assert(fwrite(vals.data(), sizeof(float), vals.size(), f) == vals.size());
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
    const std::string_view mode = argv[2];
    assert(mode == "alias" || mode == "reuse");
    const bool reuse = mode == "reuse";
    FILE *     f     = fopen(argv[1], "wb");
    assert(f);
    for (int i = 0; i < (reuse ? 1 : 4); i++) {
        rng.seed(627262);
        test(i, f, reuse);
    }
    assert(fclose(f) == 0);
}
