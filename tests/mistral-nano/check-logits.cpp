// Run once per THUNDER_NEMO_LOGITS setting: ./check-logits.bin CUDA1 [iterations].
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

constexpr int vocab = 262144, max_rows = 4;
using ids = std::array<int32_t, 64>;

struct sample {
    const char * name;
    std::vector<float> logits = std::vector<float>(vocab * max_rows);
    ids expected[max_rows] = {};
};

static void reference(sample & s) {
    std::vector<int32_t> order(vocab);
    for (int r = 0; r < max_rows; ++r) {
        std::iota(order.begin(), order.end(), 0);
        const float * row = s.logits.data() + r*vocab;
        // top_k_bitonic_chunk and swift_key_of map NaN to -inf. Signed zeros tie.
        auto score = [&](int i) { return std::isnan(row[i]) ? -INFINITY : row[i]; };
        std::partial_sort(order.begin(), order.begin() + 64, order.end(), [&](int a, int b) {
            return score(a) == score(b) ? a < b : score(a) > score(b);
        });
        std::copy_n(order.begin(), 64, s.expected[r].begin());
    }
}

int main(int argc, char ** argv) {
    const char * dev = argc > 1 ? argv[1] : "CUDA1";
    const int iters = argc > 2 ? std::atoi(argv[2]) : 64;
    if (iters < 1 || argc > 3) return 2;
    auto backend = ggml_backend_init_by_name(dev, nullptr);
    if (!backend) {
        std::fprintf(stderr, "Cannot open backend %s\n", dev);
        return 2;
    }
    const char * mode = std::getenv("THUNDER_NEMO_LOGITS");
    std::printf("%s mode=%s vocab=%d iters=%d\n", ggml_backend_name(backend), mode ? mode : "unset", vocab, iters);
    sample cases[] = {{"groups"}, {"cluster"}, {"zeros"}, {"special"}, {"nan"}, {"neg_inf"}, {"ascending"}, {"random"}};
    std::mt19937 rng(387221);
    for (int r = 0; r < max_rows; ++r) {
        for (int c = 0; c < vocab; ++c) {
            const int i = r*vocab + c, lane = c%256, group = c/256;
            const int j = (c + r*769) % vocab;
            // Equal maxima span 1024 groups; in the next case all 64 winners share a group.
            cases[0].logits[i] = lane == (group*97 + r*13)%256 ? 17.f : -float(lane);
            cases[1].logits[i] = group == 1023 - r && lane >= 184 ? 18.f : lane == 0 ? 17.f : -1.f;
            cases[2].logits[i] = j%3 == 0 ? -1.f : j%2 ? -0.f : +0.f;
            cases[3].logits[i] = j == vocab-1 || j == 255 || j == 256 ? INFINITY :
                                 j == 1023 ? 0.f : j == 4097 ? -3.f : j%2 ? NAN : -INFINITY;
            cases[4].logits[i] = j%2 ? NAN : -NAN;
            cases[5].logits[i] = -INFINITY;
            cases[6].logits[i] = float(j);
            cases[7].logits[i] = float(int(rng()%16777216) - 8388608) / 32768.f;
        }
    }
    for (auto & s : cases) reference(s);

    int checked = 0;
    for (int rows = 1; rows <= max_rows; ++rows) for (int k : {1, 10, 64}) {
        auto * ctx = ggml_init({4u << 20, nullptr, true});
        if (!ctx) return 2;
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, vocab, rows);
        auto * y = ggml_top_k(ctx, x, k);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf || !ggml_backend_supports_op(backend, y)) return 2;
        std::vector<int32_t> gpu(rows*k);
        auto run = [&](int n) {
            for (int i = 0; i < n; ++i) {
                if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
                    std::fprintf(stderr, "Compute failed: rows=%d k=%d\n", rows, k);
                    std::exit(2);
                }
            }
            ggml_backend_synchronize(backend);
        };
        for (const auto & s : cases) {
            ggml_backend_tensor_set(x, s.logits.data(), 0, ggml_nbytes(x));
            std::fill(gpu.begin(), gpu.end(), -1);
            ggml_backend_tensor_set(y, gpu.data(), 0, ggml_nbytes(y));
            run(1);
            ggml_backend_tensor_get(y, gpu.data(), 0, ggml_nbytes(y));
            for (int r = 0; r < rows; ++r) for (int j = 0; j < k; ++j) {
                if (gpu[r*k+j] != s.expected[r][j]) {
                    std::fprintf(stderr, "FAIL %s rows=%d k=%d row=%d rank=%d got=%d expected=%d\n",
                                 s.name, rows, k, r, j, gpu[r*k+j], s.expected[r][j]);
                    return 1;
                }
                ++checked;
            }
        }
        // Last sample is random. Exclude transfers and graph warmup from each timing.
        run(8);
        std::array<double, 5> times;
        for (double & t : times) {
            using clock = std::chrono::steady_clock;
            const auto start = clock::now();
            run(iters);
            t = std::chrono::duration<double, std::micro>(clock::now() - start).count()/iters;
        }
        std::sort(times.begin(), times.end());
        std::printf("rows=%d k=%d OK us/graph min=%.3f median=%.3f max=%.3f\n", rows, k, times[0], times[2], times[4]);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    std::printf("PASS %d exact token IDs\n", checked);
}
