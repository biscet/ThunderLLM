// Compare independent draft projections and a Q5_K triplet sharing one input.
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
#include <string_view>
#include <vector>
#define CHECK(x)                                                 \
    do {                                                         \
        if (!(x)) {                                              \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); \
            std::exit(1);                                        \
        }                                                        \
    } while (0)

static void bench(FILE * f, int k, int n, int m, int batch, bool shared = false) {
    auto backend = ggml_backend_cuda_init(0);
    CHECK(backend);
    auto * ctx = ggml_init({ 8ul << 20, nullptr, true });
    CHECK(ctx);
    auto *                     graph = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> x, w, y;
    for (int i = 0; i < batch; ++i) {
        w.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, k, shared && i % 3 != 0 ? 512 : n));
        if (!shared || i % 3 == 0) {
            x.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m));
        }
        y.push_back(ggml_mul_mat(ctx, w.back(), x.back()));
        if (!shared) {
            ggml_set_output(y.back());
        }
        ggml_build_forward_expand(graph, y.back());
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(627262);
    for (auto * t : w) {
        const int          rows = t->ne[1];
        std::vector<float> p(k * rows);
        std::vector<char>  packed(ggml_nbytes(t));
        for (auto & v : p) {
            v = std::uniform_real_distribution<float>(-0.09f, 0.09f)(rng);
        }
        CHECK(ggml_quantize_chunk(t->type, p.data(), packed.data(), 0, rows, k, nullptr) == packed.size());
        ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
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
                        ((shared ? batch / 3 : batch) * iters));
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
    CHECK(argc == 3);
    const std::string_view mode = argv[2];
    CHECK(mode == "draft" || mode == "qkv");
    auto * f = std::fopen(argv[1], "wb");
    CHECK(f);

    if (mode == "draft") {
        bench(f, 8192, 256, 1, 6);
        bench(f, 4096, 2048, 1, 3);
        bench(f, 4096, 2048, 4, 3);
    } else {
        bench(f, 2048, 8192, 1, 3, true);
        bench(f, 2048, 8192, 4, 3, true);
    }
    CHECK(std::fclose(f) == 0);
}
