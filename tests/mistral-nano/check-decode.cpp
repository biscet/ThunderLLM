// Compare raw results from the same GPU in different processes. THUNDER_NEMO_PAD
// and THUNDER_NEMO_NORM are read once. Four tokens also exercise fallback.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static void check(ggml_backend_t backend, int n) {
    ggml_context_ptr ctx(ggml_init({4u << 20, nullptr, true}));
    assert(ctx);
    auto * c = ctx.get();
    auto * graph = ggml_new_graph(c);
    ggml_context_ptr params(ggml_init({1u << 20, nullptr, true}));
    std::vector<ggml_tensor *> projections, weights;
    auto project = [&](ggml_tensor * x, int rows) {
        auto * w = ggml_new_tensor_2d(params.get(), GGML_TYPE_Q8_0, x->ne[0], rows);
        weights.push_back(w);
        projections.push_back(ggml_mul_mat(c, w, x));
        ggml_build_forward_expand(graph, projections.back());
    };
    auto matrix = [c](int d, int rows) { return ggml_new_tensor_2d(c, GGML_TYPE_F32, d, rows); };
    auto * q = matrix(3072, n);
    auto * k = matrix(9216, n);
    auto * v = matrix(4608, n);
    auto * qkv = ggml_concat(c, ggml_concat(c, q, k, 0), v, 0);
    ggml_build_forward_expand(graph, qkv);

    // Nano pads Q on the left and decay on the right. The V view starts
    // after Q and K with an unpadded width of 64 and a 16896-float stride.
    auto * qi = ggml_reshape_4d(c, q, 128, 24, 1, n);
    auto * vi = ggml_view_4d(c, qkv, 64, 24, 3, n, 64*4, 1536*4, 16896*4, 12288*4);
    auto * g = ggml_new_tensor_3d(c, GGML_TYPE_F32, 24, 1, n);
    auto * gp = ggml_pad(c, g, 0, 2, 0, 0);
    auto * qp = ggml_pad_ext(c, qi, 0, 0, 0, 0, 2, 0, 0, 0);
    auto * vp = ggml_pad(c, vi, 64, 0, 0, 0);
    for (auto * op : { qi, vi, g, gp, qp, vp }) ggml_build_forward_expand(graph, op);

    const float eps = 1e-6f;
    // Use nonzero values even in the normally ignored halves of the GDN
    // output so that an erroneous stride or step cannot silently pass.
    auto * state = ggml_new_tensor_4d(c, GGML_TYPE_F32, 128, 24, 3, n);
    auto * gate = matrix(1536, n);
    auto * w = matrix(1536, 1);
    auto * value = ggml_view_3d(c, state, 64, 24, n, state->nb[1], state->nb[3], 2*state->nb[2]);
    auto * rows = ggml_cont_2d(c, value, 1536, n);
    auto * gated = ggml_mul(c, rows, ggml_silu(c, gate));
    auto * norm = ggml_rms_norm(c, ggml_reshape_3d(c, gated, 64, 24, n), eps);
    auto * tail = ggml_mul(c, ggml_reshape_2d(c, norm, 1536, n), w);
    project(tail, 3072);

    auto * stream = matrix(3, 3072*n);
    auto * read = matrix(3, 1);
    auto * weight = matrix(3072, 1);
    auto * sum = ggml_mul_mat(c, read, stream);
    auto * rms = ggml_rms_norm(c, ggml_reshape_2d(c, sum, 3072, n), eps);
    auto * residual = ggml_mul(c, rms, weight);
    // Nano GDP on SM86 can share the input pack for exactly these four
    // adjacent projections. Compare all four outputs, including the gate.
    for (int rows : { 3072, 9216, 4608, 1536 }) project(residual, rows);

    // A view separates the two projections in the GDP graph. Without it
    // the reference backend selects a different activation representation.
    project(residual, 72);
    ggml_build_forward_expand(graph, ggml_view_4d(c, qkv, 64, 24, 3, n, 64*4, 1536*4, 16896*4, 12288*4));
    project(residual, 24);

    auto * router = matrix(3072, 512);
    auto * scores = ggml_mul_mat(c, router, residual);
    ggml_build_forward_expand(graph, scores);

    auto * logits = ggml_new_tensor_3d(c, GGML_TYPE_F32, 4096, 10, n);
    auto * capped = ggml_scale(c, ggml_tanh(c, ggml_scale(c, logits, 1.f/7.f)), 7.f);
    auto * act = ggml_sqr(c, ggml_relu(c, capped));
    ggml_build_forward_expand(graph, act);

    auto * shared = matrix(4096, n);
    project(ggml_sqr(c, ggml_relu(c, ggml_scale(c, ggml_tanh(c, ggml_scale(c, shared, 1.f/7.f)), 7.f))), 3072);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));
    ggml_backend_buffer_ptr wb(ggml_backend_alloc_ctx_tensors(params.get(), backend));
    assert(wb && buf);
    ggml_backend_buffer_set_usage(wb.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(1704);
    auto set = [&](ggml_tensor * t) {
        std::vector<float> x(ggml_nelements(t));
        for (auto & el : x) el = (int(rng()%65536)*2 - 65535)/32749.f;
        ggml_backend_tensor_set(t, x.data(), 0, x.size()*sizeof(float));
        return x;
    };
    for (auto * t : weights) {
        std::vector<float> rows(t->ne[0]*256);
        for (auto & el : rows) el = (int(rng()%2049) - 1024)/2048.f;
        std::vector<unsigned char> data(ggml_row_size(t->type, t->ne[0])*256);
        assert(ggml_quantize_chunk(t->type, rows.data(), data.data(), 0, 256, t->ne[0], nullptr) == data.size());
        for (size_t off = 0; off < ggml_nbytes(t); off += data.size()) {
            ggml_backend_tensor_set(t, data.data(), off, std::min(data.size(), ggml_nbytes(t) - off));
        }
    }
    set(router);
    auto dump = [n](ggml_tensor * t, const std::vector<float> & ref) {
        std::vector<float> out(ggml_nelements(t));
        ggml_backend_tensor_get(t, out.data(), 0, out.size()*sizeof(float));
        if (!ref.empty()) {
            assert(ref.size() == out.size());
            assert(std::memcmp(ref.data(), out.data(), out.size()*sizeof(float)) == 0);
        }
        for (auto x : out) assert(std::isfinite(x));
        assert(std::any_of(out.begin(), out.end(), [](float x) { return x != 0; }));
        const auto width = out.size()/n;
        for (int i = 1; i < n; ++i) {
            assert(!std::equal(out.begin(), out.begin() + width, out.begin() + i*width));
        }
        assert(std::fwrite(out.data(), sizeof(float), out.size(), stdout) == out.size());
    };
    for (int rep = 0; rep < 3; ++rep) {
        // Fresh inputs on every replay expose stale CUDA graph data.
        auto a = set(q), b = set(k), d = set(v), e = set(g);
        for (auto * t : { state, gate, w, stream, read, weight, logits, shared }) set(t);
        std::vector<float> qkv_ref(16896*n), gp_ref(72*n), qp_ref(9216*n), vp_ref(9216*n);
        for (int t = 0; t < n; ++t) {
            float * row = qkv_ref.data() + t*16896;
            std::copy_n(a.data() + t*3072, 3072, row);
            std::copy_n(b.data() + t*9216, 9216, row + 3072);
            std::copy_n(d.data() + t*4608, 4608, row + 12288);
            std::copy_n(e.data() + t*24, 24, gp_ref.data() + t*72);
            std::copy_n(a.data() + t*3072, 3072, qp_ref.data() + t*9216 + 6144);
            for (int j = 0; j < 72; ++j) {
                std::copy_n(d.data() + t*4608 + j*64, 64, vp_ref.data() + t*9216 + j*128);
            }
        }
        for (auto * out : { qkv, gp, qp, vp, tail, residual, act }) {
            ggml_backend_tensor_memset(out, 0xff, 0, ggml_nbytes(out));
        }
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        dump(qkv, qkv_ref);
        dump(gp, gp_ref);
        dump(qp, qp_ref);
        dump(vp, vp_ref);
        dump(tail, {});
        dump(residual, {});
        dump(act, {});
        dump(scores, {});
        for (auto * t : projections) dump(t, {});
    }
    std::fprintf(stderr, "%s t=%d, QKV, G/Q/V pads, gated norm, residual read, activation and Q8 projections checked\n",
                 ggml_backend_name(backend), n);
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    ggml_backend_ptr backend(ggml_backend_init_by_name(argv[1], nullptr));
    assert(backend);
    for (int n : { 1, 2, 3, 4 }) check(backend.get(), n);
    assert(std::fflush(stdout) == 0);
}
