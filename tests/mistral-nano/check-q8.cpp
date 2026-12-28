// Feed the original and the fixed-row kernels the same nonzero Q8_0 data.
// Compare output bytes across separate runs because CUDA reads flags once.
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

static void check(ggml_backend_t backend, int k, const std::vector<int> & outputs, int m) {
    ggml_context_ptr weights(ggml_init({1u << 20, nullptr, true}));
    ggml_context_ptr ctx(ggml_init({4u << 20, nullptr, true}));
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, m);
    auto * g = ggml_new_graph(ctx.get());
    std::vector<ggml_tensor *> w, y;
    for (int n : outputs) {
        w.push_back(ggml_new_tensor_2d(weights.get(), GGML_TYPE_Q8_0, k, n));
        y.push_back(ggml_mul_mat(ctx.get(), w.back(), x));
        ggml_build_forward_expand(g, y.back());
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    ggml_backend_buffer_ptr params(ggml_backend_alloc_ctx_tensors(weights.get(), backend));
    assert(buf && params);
    ggml_backend_buffer_set_usage(params.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::mt19937 rng(556);
    std::vector<float> rows(k*m);
    // Stream small chunks even for the vocabulary projection.
    for (auto * t : w) {
        const int nr = std::min<int>(t->ne[1], 1024);
        std::vector<float> input(nr*k);
        for (auto & a : input) a = (int(rng()%8193) - 4096)/8192.f;
        std::vector<unsigned char> data(ggml_row_size(t->type, k)*nr);
        assert(ggml_quantize_chunk(t->type, input.data(), data.data(), 0, nr, k, nullptr) == data.size());
        for (size_t off = 0; off < ggml_nbytes(t); off += data.size()) {
            ggml_backend_tensor_set(t, data.data(), off, std::min(ggml_nbytes(t) - off, data.size()));
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (auto & a : rows) a = (int(rng()%2049) - 1024)/512.f;
        ggml_backend_tensor_set(x, rows.data(), 0, ggml_nbytes(x));
        for (auto * out : y) ggml_backend_tensor_memset(out, 0xff, 0, ggml_nbytes(out));
        assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        for (auto * out : y) {
            std::vector<float> values(ggml_nelements(out));
            ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
            for (auto a : values) assert(std::isfinite(a));
            assert(std::any_of(values.begin(), values.end(), [](float a) { return a != 0; }));
            const int n = out->ne[0];
            for (int j = 1; j < m; ++j) {
                assert(!std::equal(values.begin(), values.begin() + n, values.begin() + j*n));
            }
            assert(std::fwrite(values.data(), sizeof(float), values.size(), stdout) == values.size());
        }
    }
}

int main() {
    ggml_backend_ptr backend(ggml_backend_init_by_name("CUDA1", nullptr));
    assert(backend);
    for (int m : {1, 2, 3}) {
        check(backend.get(), 3072, {4096}, m);
        check(backend.get(), 3072, {3072}, m);
        check(backend.get(), 4096, {3072}, m);
        check(backend.get(), 3072, {3072, 9216, 4608, 1536}, m);
        check(backend.get(), 3072, {262144}, m);
    }
    assert(std::fflush(stdout) == 0);
}
