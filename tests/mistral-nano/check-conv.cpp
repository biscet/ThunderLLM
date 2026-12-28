// Compare the SiLU result and every history column after a sequence of
// speculative accepts, full rollbacks and partial rollbacks on one GPU.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static void check(ggml_backend_t backend, int tokens, bool expose_cols) {
    constexpr int width = 16896;
    constexpr int hist = 6;
    ggml_context_ptr ctx(ggml_init({4u << 20, nullptr, true}));
    auto * c = ctx.get();
    auto * graph = ggml_new_graph(c);
    auto matrix = [c](int d, int n) { return ggml_new_tensor_2d(c, GGML_TYPE_F32, d, n); };
    auto * history = matrix(width, hist);
    auto * keep = ggml_new_tensor_1d(c, GGML_TYPE_I32, 3);
    auto * q = matrix(3072, tokens);
    auto * k = matrix(9216, tokens);
    auto * v = matrix(4608, tokens);
    auto * w = matrix(4, width);
    auto * packed = ggml_concat(c, ggml_concat(c, q, k, 0), v, 0);
    auto * new_rows = ggml_reshape_3d(c, packed, width, tokens, 1);
    auto * cols = ggml_concat(c, ggml_get_rows(c, history, keep), new_rows, 1);
    auto * window = ggml_cont(c, ggml_transpose(c, cols));
    auto * tail = ggml_view_3d(c, cols, width, 3 + tokens, 1, cols->nb[1], cols->nb[2], 0);
    auto * dst = ggml_reshape_3d(c, history, width, hist, 1);
    auto * target = ggml_view_3d(c, dst, width, 3 + tokens, 1, history->nb[1], history->nb[2], 0);
    ggml_build_forward_expand(graph, ggml_cpy(c, tail, target));
    auto * mixed = ggml_silu(c, ggml_ssm_conv(c, window, w));
    ggml_build_forward_expand(graph, mixed);
    if (expose_cols) ggml_set_output(cols);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));
    assert(buf);
    std::mt19937 gen(741);
    auto fill = [&](ggml_tensor * a) {
        std::vector<float> x(ggml_nelements(a));
        for (auto & f : x) f = (int(gen() % 65536) - 32768) / 16384.f;
        ggml_backend_tensor_set(a, x.data(), 0, ggml_nbytes(a));
    };
    auto dump = [](ggml_tensor * a) {
        std::vector<float> x(ggml_nelements(a));
        ggml_backend_tensor_get(a, x.data(), 0, ggml_nbytes(a));
        for (float f : x) assert(std::isfinite(f));
        assert(std::fwrite(x.data(), sizeof(float), x.size(), stdout) == x.size());
    };
    fill(history);
    fill(w);
    for (int n : { 0, tokens, 1, tokens - 1, 0, 2 }) {
        for (auto * a : { q, k, v }) fill(a);
        const int32_t ids[] = { n, n+1, n+2 };
        ggml_backend_tensor_set(keep, ids, 0, sizeof(ids));
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        dump(history);
        dump(mixed);
        if (expose_cols) dump(cols);
    }
    std::fprintf(stderr, "PASS tokens=%d exposed=%d\n", tokens, int(expose_cols));
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    ggml_backend_ptr backend(ggml_backend_init_by_name(argv[1], nullptr));
    assert(backend);
    for (int n : { 2, 3 }) {
        check(backend.get(), n, false);
        check(backend.get(), n, true);
    }
}
