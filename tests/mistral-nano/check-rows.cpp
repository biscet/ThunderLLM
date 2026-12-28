// Run with THUNDER_NEMO_ROWS=0 and 1 in separate processes. Compare the
// binary results on stdout and require the fusion notice on the second run.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

enum layout { replay, reset, distinct, unaligned, strided, multi, reordered };

static void check(ggml_backend_t backend, int proposals, layout mode) {
    ggml_context_ptr ctx(ggml_init({4u << 20, nullptr, true}));
    assert(ctx);
    auto * c = ctx.get();
    auto * graph = ggml_new_graph(c);
    auto * id = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    auto * id2 = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    ggml_set_input(id);
    ggml_set_input(id2);
    const int width = 24*128*3*(proposals + 1);
    const int cols[] = { width, width, width/64 };
    const int rows = mode == multi ? 2 : 1;
    ggml_tensor * src[3], * out[3];
    for (int p = 0; p < 3; ++p) {
        const int n = cols[p];
        const int off = mode == unaligned && p == 1 ? 1 : 0;
        const int pitch = mode == strided && p == 1 ? n + 4 : n;
        src[p] = ggml_new_tensor_2d(c, GGML_TYPE_F32, pitch + off, rows);
        auto * states = off || pitch != n
            ? ggml_view_2d(c, src[p], n, rows, pitch*sizeof(float), off*sizeof(float))
            : ggml_reshape_2d(c, src[p], n, rows);
        // Model the empty state clear and extra-row copies in build_rs().
        auto * zero = ggml_view_1d(c, states, mode == reset && p == 1 ? n : 0, 0);
        ggml_build_forward_expand(graph, ggml_fill_inplace(c, zero, 0.f));
        if (mode == reordered && p == 1) {
            // An intervening operation changes V and must not be skipped.
            ggml_build_forward_expand(graph, ggml_scale_inplace(c, states, -2.f));
        }
        out[p] = ggml_get_rows(c, states, mode == distinct && p == 1 ? id2 : id);
        auto * use = ggml_view_2d(c, out[p], n, 1, out[p]->nb[1], 0);
        ggml_build_forward_expand(graph, use);
        auto * tail = ggml_view_2d(c, out[p], n, 0, out[p]->nb[1], out[p]->nb[1]);
        auto * unused = ggml_view_2d(c, src[p], n, 0, src[p]->nb[1], src[p]->nb[1]);
        ggml_build_forward_expand(graph, ggml_cpy(c, tail, unused));
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));
    assert(buf);
    std::mt19937 rng(17011);
    for (int rep = 0; rep < 3; ++rep) {
        const int32_t row = rep % rows;
        ggml_backend_tensor_set(id, &row, 0, sizeof(row));
        ggml_backend_tensor_set(id2, &row, 0, sizeof(row));
        std::vector<float> ref[3];
        for (int p = 0; p < 3; ++p) {
            std::vector<float> data(ggml_nelements(src[p]));
            for (float & v : data) v = (int(rng()%65536)*2 - 65535)/32768.f;
            data[0] = -0.f;
            ggml_backend_tensor_set(src[p], data.data(), 0, ggml_nbytes(src[p]));
            const int start = row*src[p]->ne[0] + (mode == unaligned && p == 1);
            ref[p].assign(data.begin() + start, data.begin() + start + cols[p]);
            if (mode == reset && p == 1) std::fill(ref[p].begin(), ref[p].end(), 0.f);
            if (mode == reordered && p == 1) for (auto & v : ref[p]) v *= -2.f;
            ggml_backend_tensor_memset(out[p], 0xff, 0, ggml_nbytes(out[p]));
        }
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        for (int p = 0; p < 3; ++p) {
            std::vector<float> actual(cols[p]);
            ggml_backend_tensor_get(out[p], actual.data(), 0, ggml_nbytes(out[p]));
            if (std::memcmp(actual.data(), ref[p].data(), ggml_nbytes(out[p]))) {
                std::fprintf(stderr, "mismatch proposals=%d mode=%d rep=%d plane=%d\n", proposals, int(mode), rep, p);
                std::abort();
            }
            assert(std::fwrite(actual.data(), sizeof(float), actual.size(), stdout) == actual.size());
        }
    }
    std::fprintf(stderr, "PASS %s proposals=%d layout=%d\n", ggml_backend_name(backend), proposals, int(mode));
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    ggml_backend_ptr backend(ggml_backend_init_by_name(argv[1], nullptr));
    assert(backend);
    for (int n : { 1, 2, 3 }) check(backend.get(), n, replay);
    for (auto mode : { reset, distinct, unaligned, strided, multi, reordered }) check(backend.get(), 2, mode);
    assert(std::fflush(stdout) == 0);
}
