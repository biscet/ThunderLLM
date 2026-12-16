// Use identical binaries with THUNDER_SWIFT_SMALL7=0, 1, 2 and 3 in
// separate processes. Check activation lines and compare dumps with cmp.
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
#include <random>
#include <vector>

#define CHECK(expr)                                                 \
    do {                                                            \
        if (!(expr)) {                                              \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
            std::exit(1);                                           \
        }                                                           \
    } while (0)

static void bench(FILE * file, int rows) {
    auto backend = ggml_backend_cuda_init(0);
    CHECK(backend);
    auto * ctx = ggml_init({ 8ul << 20, nullptr, true });
    CHECK(ctx);
    auto *        graph = ggml_new_graph(ctx);
    // Keep distinct weights and activations for every projection. Even at
    // N64 this exceeds the V100 L2 capacity and amortizes the host launch.
    constexpr int batch = 32;
    ggml_tensor * w[batch], *x[batch], *out[batch];
    for (int i = 0; i < batch; ++i) {
        w[i]   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2048, rows);
        x[i]   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
        out[i] = ggml_mul_mat(ctx, w[i], x[i]);
        ggml_set_output(out[i]);
        ggml_build_forward_expand(graph, out[i]);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937          rng(627262);
    std::vector<uint16_t> h(size_t(rows) * 2048);
    for (auto * t : w) {
        for (auto & v : h) {
            const uint32_t u = rng();
            v                = uint16_t((u & 0x8000u) | (u % 0x3400u));
        }
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    }
    auto enqueue = [&] {
        CHECK(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
    };
    auto snapshot = [&](float scale) {
        std::vector<float> input(2048 * 4);
        for (auto * t : x) {
            for (auto & v : input) {
                v = scale * float(int(rng() % 65537) - 32768) / 32768.f;
            }
            ggml_backend_tensor_set(t, input.data(), 0, ggml_nbytes(t));
        }
        enqueue();
        ggml_backend_synchronize(backend);
        std::vector<float> values(rows * 4);
        for (auto * t : out) {
            ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
            for (float v : values) {
                CHECK(std::isfinite(v));
            }
            CHECK(std::fwrite(values.data(), sizeof(float), values.size(), file) == values.size());
        }
    };
    snapshot(0.13f);
    snapshot(0.000019f);
    snapshot(0.75f);
    for (int j = 0; j < 8; ++j) {
        enqueue();
    }
    ggml_backend_synchronize(backend);
    using clock = std::chrono::steady_clock;
    std::vector<double> times;
    for (int rep = 0; rep < 9; ++rep) {
        const auto start = clock::now();
        for (int j = 0; j < 8; ++j) {
            enqueue();
        }
        ggml_backend_synchronize(backend);
        times.push_back(std::chrono::duration<double, std::micro>(clock::now() - start).count() / (batch * 8));
    }
    snapshot(2.5f);
    std::sort(times.begin(), times.end());
    std::fprintf(stderr, "K2048 N%d M4 min %.3f med %.3f max %.3f us/MM\n", rows, times.front(), times[4],
                 times.back());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    CHECK(argc == 2);
    FILE * file = std::fopen(argv[1], "wb");
    CHECK(file);
    for (int rows : { 128, 512, 64 }) {
        bench(file, rows);
    }
    CHECK(std::fclose(file) == 0);
}
