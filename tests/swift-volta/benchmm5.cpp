// Build once. Run as THUNDER_SWIFT_MM5=0 ./benchmm5 ref.bin and
// THUNDER_SWIFT_MM5=1 ./benchmm5 fast.bin. Check activation lines and cmp.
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

static void test(FILE * file, const char * label, std::vector<int> rows, bool staged) {
    auto backend = ggml_backend_cuda_init(0);
    CHECK(backend);
    auto * ctx = ggml_init({ 8ul << 20, nullptr, true });
    CHECK(ctx);
    auto *                     graph = ggml_new_graph(ctx);
    auto *                     x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
    std::vector<ggml_tensor *> w, out;
    ggml_tensor *              middle = nullptr;
    for (int n : rows) {
        auto * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2048, n);
        auto * mm     = ggml_mul_mat(ctx, weight, x);
        // Keep the projections unmarked, like the interior MMs of Swift.
        // The context allocator preserves all their data until the dump.
        ggml_build_forward_expand(graph, mm);
        w.push_back(weight);
        out.push_back(mm);
        if (staged && out.size() == 1) {
            auto * view = ggml_view_2d(ctx, mm, 64, 4, 64 * sizeof(float), 0);
            middle      = ggml_scale(ctx, view, 0.5f);
            ggml_build_forward_expand(graph, middle);
        }
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (middle) {
        // Simulate ordinary dead-buffer reuse. Writing beta before the
        // intervening scale would corrupt its 256 floats.
        CHECK(ggml_nbytes(middle) == ggml_nbytes(out.back()));
        CHECK(ggml_is_contiguous(middle) && middle->buffer == out.back()->buffer);
        out.back()->data = middle->data;
    }
    std::mt19937 rng(627262);
    size_t       bytes = 0;
    for (auto * t : w) {
        std::vector<uint16_t> h(ggml_nelements(t));
        for (auto & v : h) {
            const uint32_t u = rng();
            v                = uint16_t((u & 0x8000u) | (u % 0x2c00u));  // finite, signs and subnormals
        }
        bytes += ggml_nbytes(t);
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    }
    auto enqueue = [&] {
        CHECK(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
    };
    auto snapshot = [&](float scale) {
        std::vector<float> input(ggml_nelements(x));
        for (auto & v : input) {
            v = scale * float(int(rng() % 65537) - 32768) / 32768.f;
        }
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
        enqueue();
        ggml_backend_synchronize(backend);
        for (auto * t : out) {
            std::vector<float> values(ggml_nelements(t));
            ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
            for (float v : values) {
                CHECK(std::isfinite(v));
            }
            CHECK(std::fwrite(values.data(), sizeof(float), values.size(), file) == values.size());
        }
    };
    snapshot(0.13f);
    for (int j = 0; j < 8; ++j) {
        enqueue();
    }
    ggml_backend_synchronize(backend);
    std::vector<double> times;
    using clock = std::chrono::steady_clock;
    for (int rep = 0; rep < 5; ++rep) {
        const auto start = clock::now();
        for (int j = 0; j < 12; ++j) {
            enqueue();
        }
        ggml_backend_synchronize(backend);
        times.push_back(std::chrono::duration<double, std::micro>(clock::now() - start).count() / 12);
    }
    snapshot(0.75f);  // fresh activations after graph capture and repeated replay
    std::sort(times.begin(), times.end());
    std::fprintf(stderr, "%s 60 iters min %.2f med %.2f max %.2f us, %.1f GB/s\n", label, times.front(), times[2],
                 times.back(), bytes / 1000. / times[2]);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    CHECK(argc == 2);
    FILE * file = std::fopen(argv[1], "wb");
    CHECK(file);
    test(file, "QKV", { 8192, 512, 512 }, false);
    test(file, "KV", { 512, 512 }, false);
    test(file, "QKVZ+beta", { 12288, 64 }, false);
    test(file, "QKVZ+beta staged reuse", { 12288, 64 }, true);
    CHECK(std::fclose(file) == 0);
}
