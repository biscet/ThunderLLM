// Q8_0 pairs and triples with a shared input.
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

static void bench(FILE * f, int k, int n, int m, int batch) {
    auto backend = ggml_backend_cuda_init(0);
    CHECK(backend);
    auto * ctx = ggml_init({ 8ul << 20, nullptr, true });
    CHECK(ctx);
    auto *                     graph = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> x, w, y;
    for (int i = 0; i < batch; ++i) {
        w.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, i % batch == 0 ? n : (n == 12288 ? 64 : 512)));
        ggml_set_name(w.back(), n == 12288 ? (i == 0 ? "blk.0.attn_qkv_gate.weight" : "blk.0.ssm_beta_alpha.weight") :
                                             (i == 0 ? "blk.3.attn_q.weight" :
                                                       (i == 1 ? "blk.3.attn_k.weight" : "blk.3.attn_v.weight")));
        if (i % batch == 0) {
            x.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m));
        }
        y.push_back(ggml_mul_mat(ctx, w.back(), x.back()));
        ggml_build_forward_expand(graph, y.back());
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(627262);
    for (auto * t : w) {
        int                n = t->ne[1];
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
        std::vector<float> inp(k * m), out(n * m);
        for (auto * t : x) {
            for (float & v : inp) {
                v = scale * (int(rng() % 65537) - 32768) / 32768.f;
            }
            ggml_backend_tensor_set(t, inp.data(), 0, ggml_nbytes(t));
        }
        run();
        ggml_backend_synchronize(backend);
        for (auto * t : y) {
            out.resize(t->ne[0] * t->ne[1]);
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
                        (iters));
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

    bench(f, 2048, 12288, 4, 2);
    bench(f, 2048, 8192, 4, 3);
    CHECK(std::fclose(f) == 0);
}
