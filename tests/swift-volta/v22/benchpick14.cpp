// Verify the full reconstruction of a split Swift MTP projection.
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
        w.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n));
        ggml_set_name(w.back(), "swift_draft_proj.weight");
        x.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m));
        y.push_back(ggml_mul_mat(ctx, w.back(), x.back()));
        ggml_set_output(y.back());
        ggml_build_forward_expand(graph, y.back());
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937               rng(627262);
    // Signed scales and every Q8 code, keeping CPU memory use < 6 MiB.
    std::vector<unsigned char> data(34 * 32768);
    for (auto * t : w) {
        const size_t size = ggml_nbytes(t);
        CHECK(size == 34ull * n * (k / 32));
        for (size_t off = 0; off < size; off += data.size()) {
            const size_t bytes = std::min(data.size(), size - off);
            for (size_t b = 0; b < bytes; b += 34) {
                unsigned u = rng();
                uint16_t d = uint16_t((u & 0x8000) | (u % 0x1c00));
                std::memcpy(&data[b], &d, 2);
                for (int j = 0; j < 8; ++j) {
                    const uint32_t v = rng();
                    std::memcpy(&data[b + 2 + 4 * j], &v, 4);
                }
            }
            ggml_backend_tensor_set(t, data.data(), off, bytes);
        }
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
            ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
            size_t active = 0;
            for (float v : out) {
                CHECK(std::isfinite(v) || v == -INFINITY);
                active += std::isfinite(v);
            }
            CHECK(active);
            if (std::getenv("TOP1")) {
                int best = std::max_element(out.begin(), out.end()) - out.begin();
                CHECK(std::fwrite(&best, sizeof(best), 1, f) == 1);
                CHECK(std::fwrite(&out[best], sizeof(float), 1, f) == 1);
                if (std::getenv("STATS")) {
                    std::fprintf(stderr, "active_rows=%zu best=%d val=%f\n", active, best, out[best]);
                }
                continue;
            }
            CHECK(active == out.size());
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
    if (std::getenv("TOP1")) {
        for (int rep = 0; rep < 128; rep++) {
            snapshot(.75f);
        }
    }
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

    bench(f, 2048, 120864, 1, 1);
    CHECK(std::fclose(f) == 0);
}
