// Compare stdout with THUNDER_NEMO_REDUCE=0/1 on the same GPU in separate
// processes. Optional argv[2] times the 3-token case (repeats per batch).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(ggml_backend_t backend, int cols, int routes, int tokens, bool scaled, int reps = 0) {
    ggml_context_ptr ctx(ggml_init({4u << 20, nullptr, true}));
    auto * c = ctx.get();
    auto * g = ggml_new_graph(c);
    auto * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, cols, routes, tokens);
    auto * w = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, routes, tokens);
    auto * s = scaled ? ggml_dup_tensor(c, w) : nullptr;
    auto * weighted = ggml_mul(c, s ? ggml_mul(c, x, s) : x, w);
    ggml_build_forward_expand(g, weighted);
    std::vector<ggml_tensor *> views;
    for (int j = 0; j < routes; ++j) {
        views.push_back(ggml_view_2d(c, weighted, cols, tokens, weighted->nb[2], j*weighted->nb[1]));
        ggml_build_forward_expand(g, views.back());
    }
    auto * y = views[0];
    for (int j = 1; j < routes; ++j) {
        y = ggml_add(c, y, views[j]);
        ggml_build_forward_expand(g, y);
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));
    assert(buf);
    std::mt19937 rng(17011);
    std::vector<float> input(ggml_nelements(x)), weights(ggml_nelements(w)), scales(weights.size(), 1.f);
    std::vector<float> actual(ggml_nelements(y)), fused(actual.size()), separate(actual.size());
    for (int pass = 0; pass < 4; ++pass) {
        // Products have enough significant bits to expose contraction and
        // changes in summation order. Mix in zeros and extreme cancellation.
        for (auto & a : input) a = float(int(rng()%65536)*2 - 65535)/4096.f;
        for (auto & a : weights) a = float(1 + rng()%65535)/65536.f;
        if (s) for (auto & a : scales) a = float(1 + rng()%65535)/32768.f;
        if (pass == 1) weights[routes-1] = 0.f;
        if (pass == 2) for (int j = 0; j < routes; ++j) weights[j] *= (j%2 ? -1.f : 1.f);
        if (pass == 3) {
            weights[0] = weights[1] = weights[2] = 1.f;
            input[0] = 0x1p25f;
            input[cols] = 1.f;
            input[2*cols] = -0x1p25f;
        }
        ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
        if (s) ggml_backend_tensor_set(s, scales.data(), 0, ggml_nbytes(s));
        ggml_backend_tensor_memset(y, 0xff, 0, ggml_nbytes(y));
        assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
        for (int t = 0; t < tokens; ++t) {
            for (int col = 0; col < cols; ++col) {
                float a = 0.f, b = 0.f;
                for (int j = 0; j < routes; ++j) {
                    const int row = t*routes+j;
                    const float v = input[row*cols+col] * scales[row];
                    volatile float product = v * weights[row];
                    a = j ? std::fma(v, weights[row], a) : product;
                    b = j ? b + product : product;
                }
                fused[t*cols+col] = a;
                separate[t*cols+col] = b;
            }
        }
        // CPU may use distinct MUL/ADD operations. CUDA normally contracts
        // the accumulation. Compare full backend results with cmp as well.
        assert(std::memcmp(fused.data(), separate.data(), ggml_nbytes(y)) != 0);
        const bool fma = std::memcmp(actual.data(), fused.data(), ggml_nbytes(y)) == 0;
        assert(fma || std::memcmp(actual.data(), separate.data(), ggml_nbytes(y)) == 0);
        assert(std::fwrite(actual.data(), sizeof(float), actual.size(), stdout) == actual.size());
        if (!pass) std::fprintf(stderr, "PASS %s cols=%d routes=%d t=%d scale=%d %s\n", ggml_backend_name(backend),
                cols, routes, tokens, int(scaled), fma ? "fma" : "mul+add");
    }
    if (reps) {
        using clock = std::chrono::steady_clock;
        std::vector<double> samples;
        for (int b = 0; b < 6; ++b) {
            const auto start = clock::now();
            for (int r = 0; r < reps; ++r) assert(ggml_backend_graph_compute_async(backend, g) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
            if (b) samples.push_back(std::chrono::duration<double, std::micro>(clock::now()-start).count()/reps);
        }
        std::sort(samples.begin(), samples.end());
        std::fprintf(stderr, "%s t=3 median %.3f us/graph\n", ggml_backend_name(backend), samples[2]);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2 || argc > 3) return 2;
    const int reps = argc == 3 ? std::atoi(argv[2]) : 0;
    assert(reps >= 0 && reps <= 100000);
    ggml_backend_ptr backend(ggml_backend_init_by_name(argv[1], nullptr));
    assert(backend);
    for (int n : {1, 2, 3, 4}) check(backend.get(), 768, 10, n, false, n == 3 ? reps : 0);
    check(backend.get(), 768, 10, 3, true);
    check(backend.get(), 768, 8, 3, false);
    check(backend.get(), 512, 10, 3, false);
    assert(std::fflush(stdout) == 0);
}
