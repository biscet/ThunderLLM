// Draft embeddings and residual rows.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CHECK(x)                                                 \
    do {                                                         \
        if (!(x)) {                                              \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
            std::exit(1);                                        \
        }                                                        \
    } while (0)

static void bench(FILE * f, int tokens, bool protect) {
    const int k = 4096, n = 2048, m = 4 * tokens, batch = 1;
    auto      backend = ggml_backend_cuda_init(0);
    CHECK(backend);
    auto * ctx = ggml_init({ 8ul << 20, nullptr, true });
    CHECK(ctx);
    auto *                     graph = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> x, w, y;
    auto                       f32 = [&](int a, int b) {
        auto * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b);
        x.push_back(t);
        return t;
    };
    auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, tokens);
    auto * emb = f32(2048, tokens), *h = f32(8192, 11), *ge = f32(2048, 1), *gh = f32(2048, 4);
    auto * en  = ggml_mul(ctx, ggml_rms_norm(ctx, emb, 1e-6f), ge);
    auto * r   = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, en, 2048, 1, tokens), 2048, 4, tokens, 1);
    auto * g   = ggml_reshape_3d(ctx, ggml_get_rows(ctx, h, ids), 2048, 4, tokens);
    auto * hn  = ggml_mul(ctx, ggml_rms_norm(ctx, g, 1e-5f), gh);
    auto * cat = ggml_reshape_2d(ctx, ggml_concat(ctx, r, hn, 0), k, m);
    if (protect) {
        ggml_set_output(hn);
        y.push_back(hn);
    }

    for (int i = 0; i < batch; ++i) {
        w.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, k, n));

        y.push_back(ggml_mul_mat(ctx, w.back(), cat));
        ggml_set_output(y.back());
        ggml_build_forward_expand(graph, y.back());
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(627262);
    for (auto * t : w) {
        std::vector<float> p(k * n);
        std::vector<char>  buf(ggml_nbytes(t));
        for (auto & x : p) {
            x = std::uniform_real_distribution<float>(-0.09f, 0.09f)(rng);
        }
        CHECK(ggml_quantize_chunk(t->type, p.data(), buf.data(), 0, n, k, nullptr) == buf.size());
        ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
    }
    auto run = [&] {
        CHECK(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
    };
    auto snapshot = [&](float scale) {
        std::vector<float> inp(8192 * 11), out(n * m);
        int32_t            idx[] = { 10, 3, 7, 3 };
        ggml_backend_tensor_set(ids, idx, 0, ggml_nbytes(ids));
        for (auto * t : x) {
            for (float & v : inp) {
                v = scale * (int(rng() % 65537) - 32768) / 32768.f;
            }
            ggml_backend_tensor_set(t, inp.data(), 0, ggml_nbytes(t));
        }
        run();
        ggml_backend_synchronize(backend);
        for (auto * t : y) {
            ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
            for (float v : out) {
                CHECK(std::isfinite(v));
            }
            CHECK(std::fwrite(out.data(), sizeof(float), out.size(), f) == out.size());
        }
    };
    snapshot(0.13f);
    snapshot(0.000019f);
    snapshot(0.f);
    snapshot(0.75f);
    for (int i = 0; i < 8; i++) {
        run();
    }
    ggml_backend_synchronize(backend);
    std::vector<double> times;
    int                 iters = 28;
    for (int i = 0; i < 9; i++) {
        const auto start = std::chrono::steady_clock::now();
        for (int j = 0; j < iters; j++) {
            run();
        }
        ggml_backend_synchronize(backend);
        times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
                        (batch * iters));
    }
    snapshot(2.5f);
    std::sort(times.begin(), times.end());
    std::fprintf(stderr, "K%d N%d M%d min %.3f median %.3f max %.3f us/MM\n", k, n, m, times.front(), times[4],
                 times.back());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    CHECK(argc == 2);
    auto * f = std::fopen(argv[1], "wb");
    CHECK(f);
    for (int t : { 1, 4, 2 }) {
        for (bool p : { false, true }) {
            bench(f, t, p);
        }
    }
    CHECK(std::fclose(f) == 0);
}
