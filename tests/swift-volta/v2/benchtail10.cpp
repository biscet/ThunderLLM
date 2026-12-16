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

static void bench(FILE * f, bool with_side) {
    constexpr int batch = 8, k = 2048, n = 512, m = 4;
    auto          backend = ggml_backend_cuda_init(0);
    CHECK(backend);
    auto * ctx = ggml_init({ 8ul << 20, nullptr, true });
    CHECK(ctx);
    auto *                     graph = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> x, w, y, z;
    for (int i = 0; i < batch; ++i) {
        auto * a    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
        auto * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n);
        auto * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n);
        auto * down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n, k);
        auto * b    = ggml_mul_mat(ctx, gate, a);
        auto * c    = ggml_mul_mat(ctx, up, a);
        auto * d    = ggml_mul_mat(ctx, down, ggml_swiglu_split(ctx, b, c));
        x.push_back(a);
        for (auto * t : { gate, up, down }) {
            w.push_back(t);
        }
        auto * s     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        auto * r     = ggml_mul_mat(ctx, s, a);
        auto * h     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
        auto * sg    = ggml_sigmoid(ctx, r);
        auto * gated = ggml_mul(ctx, d, sg);
        auto * sum   = ggml_add(ctx, h, gated);
        ggml_build_forward_expand(graph, d);
        ggml_build_forward_expand(graph, r);
        ggml_set_output(sum);
        ggml_build_forward_expand(graph, sum);
        y.push_back(sum);
        z.push_back(s);
        z.push_back(h);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf);
    if (with_side) {
        for (auto * sum : y) {
            sum->data = sum->src[0]->data;
        }
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937               rng(627263);
    std::vector<unsigned char> data(34 * 32768);
    for (auto * t : w) {
        CHECK(ggml_nbytes(t) == data.size());
        for (size_t b = 0; b < data.size(); b += 34) {
            const unsigned u     = rng();
            const uint16_t scale = uint16_t((u & 0x8000) | (u % 0x1600));
            std::memcpy(&data[b], &scale, 2);
            for (int j = 0; j < 8; ++j) {
                const uint32_t v = rng();
                std::memcpy(&data[b + 2 + 4 * j], &v, 4);
            }
        }
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
    for (auto * t : z) {
        std::vector<float> vals(ggml_nelements(t));
        for (auto & v : vals) {
            v = float(int(rng() % 65537) - 32768) / 65536.f;
        }
        ggml_backend_tensor_set(t, vals.data(), 0, ggml_nbytes(t));
    }
    std::vector<std::vector<float>> prior(y.size(), std::vector<float>(k * m));
    for (auto & v : prior) {
        for (auto & a : v) {
            a = float(int(rng() % 65537) - 32768) / 65536.f;
        }
    }
    auto run = [&] {
        CHECK(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
    };
    auto snapshot = [&](float scale) {
        std::vector<float> inp(k * m);
        for (auto * t : x) {
            for (auto & v : inp) {
                v = scale * (int(rng() % 65537) - 32768) / 32768.f;
            }
            ggml_backend_tensor_set(t, inp.data(), 0, ggml_nbytes(t));
        }
        for (size_t j = 0; j < y.size(); ++j) {
            ggml_backend_tensor_set(y[j]->src[0], prior[j].data(), 0, ggml_nbytes(y[j]));
        }
        run();
        ggml_backend_synchronize(backend);
        for (auto * t : y) {
            std::vector<float> out(ggml_nelements(t));
            ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
            for (float v : out) {
                CHECK(std::isfinite(v));
            }
            CHECK(std::fwrite(out.data(), sizeof(float), out.size(), f) == out.size());
        }
    };
    for (float scale : { 0.13f, 0.000019f, 0.f, 0.75f, 1.3f, -0.5f, 4.0f }) {
        snapshot(scale);
    }
    for (int i = 0; i < 8; i++) {
        run();
    }
    ggml_backend_synchronize(backend);
    std::vector<double> times;
    constexpr int       iters = 28;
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
    std::fprintf(stderr, "SHEXP tail inplace=%d min %.3f median %.3f max %.3f us\n", int(with_side), times.front(),
                 times[4], times.back());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    CHECK(argc == 2);
    auto * f = std::fopen(argv[1], "wb");
    CHECK(f);
    bench(f, true);
    bench(f, false);
    CHECK(std::fclose(f) == 0);
}
