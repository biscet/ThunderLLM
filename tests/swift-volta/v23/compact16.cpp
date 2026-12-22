// Compare the ring token from compact top-1 and an expanded vocabulary.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#ifdef SWIFT_TEST_CUDA
#    include "ggml-cuda.h"
#else
#    include "ggml-cpu.h"
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    constexpr int n = 120864, vocab = 248320;
#ifdef SWIFT_TEST_CUDA
    auto backend = ggml_backend_cuda_init(0);
#else
    auto backend = ggml_backend_cpu_init();
#endif
    assert(backend);
    auto * ctx = ggml_init({ 4u << 20, nullptr, true });
    assert(ctx);
    auto * graph = ggml_new_graph(ctx);
    auto * logits = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    auto * map = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    auto * dense = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, vocab);
    ggml_set_name(logits, "swift16_compact_logits");
    auto * top1 = ggml_get_rows(ctx, ggml_reshape_2d(ctx, map, 1, n), ggml_top_k(ctx, logits, 1));
    auto * baseline = ggml_top_k(ctx, dense, 1);
    assert(top1->type == GGML_TYPE_I32 && ggml_nelements(top1) == 1);
    ggml_build_forward_expand(graph, top1);
    ggml_build_forward_expand(graph, baseline);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);

    std::vector<int32_t> ids(n);
    for (int i = 0; i < n; ++i) {
        ids[i] = int32_t(int64_t(i) * (vocab - 1) / (n - 1));
    }
    ggml_backend_tensor_set(map, ids.data(), 0, ggml_nbytes(map));
    std::vector<float> scores(n, -INFINITY), expanded(vocab, -INFINITY);
    int cases = 0;
    auto check = [&] {
        int32_t expected = 0;
        float best = -INFINITY;
        for (int i = 0; i < n; ++i) {
            expanded[ids[i]] = scores[i];
            if (scores[i] > best) {
                best = scores[i];
                expected = ids[i];
            }
        }
        ggml_backend_tensor_set(logits, scores.data(), 0, ggml_nbytes(logits));
        ggml_backend_tensor_set(dense, expanded.data(), 0, ggml_nbytes(dense));
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        int32_t got, ref;
        ggml_backend_tensor_get(top1, &got, 0, sizeof(got));
        ggml_backend_tensor_get(baseline, &ref, 0, sizeof(ref));
        assert(got == expected && ref == expected);
        ++cases;
    };
    check();
    for (int index : { 0, 511, 512, n - 33, n - 32, n - 1 }) {
        scores[index] = 1.f;
        check();
        scores[index] = -INFINITY;
    }
    scores[n - 1] = 0.f;
    scores[31] = -0.f;
    check();
#ifdef SWIFT_TEST_CUDA
    // The CUDA kernel treats NaNs as -infinity.
    std::fill(scores.begin(), scores.end(), NAN);
    check();
    scores[n - 1] = 1.f;
    check();
#endif
    std::mt19937 rng(173);
    for (int trial = 0; trial < 64; ++trial) {
        for (auto & score : scores) {
            score = float(rng() % 65536);
        }
        check();
    }
    std::printf("Swift compact16 passed %d comparisons on %s.\n", cases, ggml_backend_name(backend));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
