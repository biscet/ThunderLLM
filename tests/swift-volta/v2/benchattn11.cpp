#ifdef NDEBUG
#    undef NDEBUG
#endif
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using Tensor = ggml_tensor *;

static void put(Tensor t, std::mt19937 & rng, float scale) {
    std::vector<float> a(ggml_nelements(t));
    for (auto & v : a) {
        v = scale * (int(rng() % 65537) - 32768) / 32768.f;
    }
    ggml_backend_tensor_set(t, a.data(), 0, ggml_nbytes(t));
}

static void dump(Tensor t, FILE * f) {
    std::vector<float> a(ggml_nelements(t));
    ggml_backend_tensor_get(t, a.data(), 0, ggml_nbytes(t));
    for (float v : a) {
        assert(std::isfinite(v));
    }
    assert(fwrite(a.data(), sizeof(float), a.size(), f) == a.size());
}

static void hadamard(Tensor w, int n) {
    std::vector<float> a(n * n);
    const float        scale = 1.f / std::sqrt(float(n));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            a[i * n + j] = __builtin_parity(unsigned(i & j)) ? -scale : scale;
        }
    }
    ggml_backend_tensor_set(w, a.data(), 0, ggml_nbytes(w));
}

static void timing(ggml_backend_t be, ggml_cgraph * g, const char * label, int keep, int alias) {
    using Clock = std::chrono::steady_clock;
    std::vector<double> times;
    for (int i = 0; i < 7; ++i) {
        const auto start = Clock::now();
        for (int j = 0; j < 320; ++j) {
            assert(ggml_backend_graph_compute_async(be, g) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(be);
        times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 320);
    }
    std::sort(times.begin(), times.end());
    printf("attn11 %s keep=%d alias=%d median %.3f us\n", label, keep, alias, times[3]);
}

static void key_cache(ggml_backend_t be, bool keep, FILE * f) {
    auto * c = ggml_init({ 8ul << 20, nullptr, true });
    auto * g = ggml_new_graph(c);
    auto * w = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 256);
    ggml_set_name(w, "cache_k_rot");
    auto * x  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 8);
    auto * v  = ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 2, 4);
    auto * kc = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 512, 2059);
    auto * vc = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 512, 2059);
    ggml_set_name(kc, "cache_k_l3");
    ggml_set_name(vc, "cache_v_l3");
    auto * ki = ggml_new_tensor_1d(c, GGML_TYPE_I64, 4);
    auto * vi = ggml_new_tensor_1d(c, GGML_TYPE_I64, 4);
    ggml_set_name(ki, "attn_inp_k_idxs");
    ggml_set_name(vi, "attn_inp_v_idxs");
    auto * mm = ggml_mul_mat(c, w, x);
    ggml_mul_mat_set_hint(mm, GGML_HINT_SRC0_IS_HADAMARD);
    if (keep) {
        ggml_set_output(mm);
    }
    auto * r     = ggml_reshape_3d(c, mm, 256, 2, 4);
    auto * kview = ggml_view_2d(c, r, 512, 4, 2048, 0);
    auto * sk    = ggml_set_rows(c, kc, kview, ki);
    auto * vview = ggml_view_2d(c, v, 512, 4, 2048, 0);
    auto * sv    = ggml_set_rows(c, vc, vview, vi);
    ggml_build_forward_expand(g, sk);
    ggml_build_forward_expand(g, sv);
    assert(ggml_graph_n_nodes(g) == 6);
    int idx = 0;
    for (auto * t : { mm, r, kview, sk, vview, sv }) {
        assert(ggml_graph_node(g, idx++) == t);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    hadamard(w, 256);
    std::mt19937 rng(627411);
    auto         write_indices = [&](Tensor t, int64_t ids[4], int step, bool values) {
        const int base = step == 0 ? 0 : step == 1 ? 2055 : int(rng() % 2059);
        const int jump = step < 2 ? 1 : (values ? 373 : 173);
        for (int i = 0; i < 4; i++) {
            ids[i] = (base + jump * i) % 2059;
        }
        ggml_backend_tensor_set(t, ids, 0, 4 * sizeof(int64_t));
    };
    constexpr size_t           bytes = 512 / 32 * 34;
    std::vector<unsigned char> blank(ggml_nbytes(kc), 0x5a), row(bytes);
    for (auto * t : { kc, vc }) {
        ggml_backend_tensor_set(t, blank.data(), 0, blank.size());
    }
    auto dump_rows = [&](Tensor t, const int64_t ids[4]) {
        assert(t->nb[1] == bytes);
        for (int j = 0; j < 4; j++) {
            ggml_backend_tensor_get(t, row.data(), size_t(ids[j]) * bytes, bytes);
            assert(fwrite(row.data(), 1, bytes, f) == bytes);
        }
    };
    for (int step = 0; step < 40; ++step) {
        int64_t a[4], b[4];
        write_indices(ki, a, step, false);
        write_indices(vi, b, step, true);
        put(x, rng, step == 0 ? 0.f : step == 1 ? .00001f : step % 3 == 0 ? 14.f : 1.f);
        put(v, rng, step == 0 ? 0.f : step == 1 ? .00002f : 2.f);
        assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        dump_rows(kc, a);
        dump_rows(vc, b);
        if (keep) {
            dump(mm, f);
        }
    }
    timing(be, g, "K/V", keep, 0);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}

static void gate(ggml_backend_t be, bool keep, bool alias, FILE * f) {
    auto * c = ggml_init({ 8ul << 20, nullptr, true });
    auto * g = ggml_new_graph(c);
    auto * w = ggml_new_tensor_2d(c, GGML_TYPE_F32, 64, 64);
    ggml_set_name(w, "cache_v_rot");
    auto * x    = ggml_new_tensor_2d(c, GGML_TYPE_F32, 64, 256);
    auto * full = ggml_new_tensor_2d(c, GGML_TYPE_F32, 8192, 4);
    ggml_set_name(full, "Qcur_full-3");
    auto * mm = ggml_mul_mat(c, w, x);
    ggml_mul_mat_set_hint(mm, GGML_HINT_SRC0_IS_HADAMARD);
    if (keep) {
        ggml_set_output(mm);
    }
    auto * r = ggml_reshape_2d(c, mm, 4096, 4);
    ggml_set_name(r, "attn_pregate-3");
    auto * view = ggml_view_3d(c, full, 256, 16, 4, 2048, 32768, 1024);
    auto * cont = ggml_cont_2d(c, view, 4096, 4);
    ggml_set_name(cont, "gate_reshaped-3");
    auto * sig = ggml_sigmoid(c, cont);
    ggml_set_name(sig, "gate_sigmoid-3");
    auto * out = ggml_mul(c, r, sig);
    ggml_set_name(out, "attn_gated-3");
    ggml_build_forward_expand(g, out);
    assert(ggml_graph_n_nodes(g) == 6);
    int idx = 0;
    for (auto * t : { mm, r, view, cont, sig, out }) {
        assert(ggml_graph_node(g, idx++) == t);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    if (alias) {
        cont->data = sig->data = out->data = x->data;
    }
    hadamard(w, 64);
    std::mt19937 rng(627412);
    for (int step = 0; step < 32; ++step) {
        put(x, rng, step == 0 ? 0.f : step == 2 ? .00001f : 1.75f);
        put(full, rng, step < 2 ? 0.f : step % 3 == 0 ? 80.f : 4.f);
        assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        dump(out, f);
        if (keep) {
            dump(mm, f);
        }
    }
    timing(be, g, "gate", keep, alias);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    auto be = ggml_backend_cuda_init(0);
    assert(be);
    key_cache(be, false, f);
    gate(be, false, false, f);
    gate(be, false, true, f);
    key_cache(be, true, f);
    gate(be, true, false, f);
    ggml_backend_free(be);
    assert(fclose(f) == 0);
}
