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

static std::mt19937 rng(7929);

static void fill(ggml_tensor * t, float scale = 1.f) {
    std::vector<float> p(ggml_nelements(t));
    for (auto & x : p) {
        x = std::uniform_real_distribution<float>(-scale, scale)(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, p.data(), 0, ggml_nbytes(t));
        return;
    }
    std::vector<unsigned char> data(ggml_nbytes(t));
    assert(ggml_quantize_chunk(t->type, p.data(), data.data(), 0, t->ne[1], t->ne[0], nullptr) == data.size());
    ggml_backend_tensor_set(t, data.data(), 0, data.size());
}

static void run(ggml_backend_t be, int type, FILE * f) {
    auto *                     c = ggml_init({ 8ul << 20, nullptr, true });
    auto *                     g = ggml_new_graph(c);
    std::vector<ggml_tensor *> out;
    ggml_tensor *              x = nullptr, *w = nullptr, *h = nullptr, *dst = nullptr, *id = nullptr;
    auto                       t = GGML_TYPE_F32;
    if (type == 0) {
        x         = ggml_new_tensor_3d(c, t, 2048, 4, 4);
        h         = ggml_new_tensor_2d(c, t, 2048, 4);
        w         = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 8192, 260);
        auto * r  = ggml_rms_norm(c, x, 1.e-6f);
        auto * m  = ggml_mul(c, r, h);
        auto * v  = ggml_reshape_2d(c, m, 8192, 4);
        auto * mm = ggml_mul_mat(c, w, v);
        out       = { m, mm };
    } else if (type == 1) {
        x        = ggml_new_tensor_2d(c, t, 64, 4);
        h        = ggml_new_tensor_1d(c, t, 32);
        w        = ggml_new_tensor_1d(c, t, 32);
        auto * b = ggml_view_4d(c, x, 1, 32, 4, 1, 4, 256, 1024, 0);
        auto * a = ggml_view_3d(c, x, 32, 4, 1, 256, 1024, 128);
        ggml_build_forward_expand(g, b);
        ggml_build_forward_expand(g, a);
        auto * sig  = ggml_sigmoid(c, b);
        auto * gate = ggml_mul(c, ggml_softplus(c, ggml_add(c, a, h)), w);
        out         = { sig, gate };
    } else {
        const int n = type == 2 ? 512 : type == 3 ? 2048 : 96;
        const int m = type == 4 ? 1 : 4;
        x           = ggml_new_tensor_2d(c, t, n, m);
        id          = ggml_new_tensor_1d(c, GGML_TYPE_I64, m);
        dst         = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, n, 11);
        auto * kv   = ggml_set_rows(c, dst, x, id);
        out         = { kv };
    }
    for (auto * p : out) {
        ggml_set_output(p);
        ggml_build_forward_expand(g, p);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (w) {
        fill(w, .083f);
    }
    if (id) {
        const int64_t ix[4] = { 8, 1, 6, 9 };
        ggml_backend_tensor_set(id, ix, 0, ggml_nbytes(id));
        fill(dst, 0.f);
    }
    for (int j = 0; j < 40; j++) {
        fill(x, j == 0 ? 0.f : j % 3 == 1 ? 50.f : j % 3 == 2 ? .002f : 2.f);
        if (h) {
            fill(h);
        }
        assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        for (auto * o : out) {
            std::vector<char> v(ggml_nbytes(o));
            ggml_backend_tensor_get(o, v.data(), 0, v.size());
            assert(fwrite(v.data(), 1, v.size(), f) == v.size());
        }
    }
    std::vector<double> times;
    for (int j = 0; j < 7; j++) {
        auto t0 = std::chrono::steady_clock::now();
        for (int z = 0; z < 400; z++) {
            assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(be);
        times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 400);
    }
    std::sort(times.begin(), times.end());
    printf("test %d %.3f us\n", type, times[3]);
    fflush(stdout);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    auto b = ggml_backend_cuda_init(0);
    assert(b);
    for (int i = 0; i < 5; i++) {
        run(b, i, f);
    }
    ggml_backend_free(b);
    fclose(f);
}
