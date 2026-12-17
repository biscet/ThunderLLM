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
#include <string_view>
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

// The decoder uses Q: [256,16,nt], K and V: [256,2,nkv,1] Q8_0 and
// [nsel,nt] IDs with valid prefix, then -1. Record every output bit.
static constexpr int nkv = 8192;
static std::mt19937  rng(170957);

static std::vector<uint8_t> cache() {
    std::vector<float> fp(256 * 2 * nkv);
    for (size_t j = 0; j < fp.size(); ++j) {
        const float sc = (j / 32) % 19 == 0 ? 0.f : (j / 32) % 7 == 0 ? 0.00015f : (j / 32) % 5 == 0 ? 3.25f : 0.75f;
        fp[j]          = std::uniform_real_distribution<float>(-sc, sc)(rng);
    }
    std::vector<uint8_t> packed(ggml_row_size(GGML_TYPE_Q8_0, 256) * 2 * nkv);
    const auto           n = ggml_quantize_chunk(GGML_TYPE_Q8_0, fp.data(), packed.data(), 0, 2 * nkv, 256, nullptr);
    assert(n == packed.size());
    return packed;
}

static void test(ggml_backend_t               be,
                 FILE *                       file,
                 bool                         keep,
                 bool                         alias,
                 int                          nt,
                 int                          nsel,
                 const std::vector<uint8_t> & pk,
                 const std::vector<uint8_t> & pv) {
    auto * c   = ggml_init({ 8ul << 20, nullptr, true });
    auto * g   = ggml_new_graph(c);
    auto * q   = ggml_new_tensor_3d(c, GGML_TYPE_F32, 256, 16, nt);
    auto * k   = ggml_new_tensor_4d(c, GGML_TYPE_Q8_0, 256, 2, nkv, 1);
    auto * v   = ggml_new_tensor_4d(c, GGML_TYPE_Q8_0, 256, 2, nkv, 1);
    auto * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, nsel, nt);
    auto * qsa = ggml_qsa_attn(c, q, k, v, ids, 1.0f / 16.f);
    if (keep) {
        ggml_set_output(qsa);
    }
    auto * flat = ggml_reshape_2d(c, qsa, 4096, nt);
    auto * w    = ggml_new_tensor_2d(c, GGML_TYPE_F32, 64, 64);
    ggml_set_name(w, "cache_v_rot");
    auto * input = ggml_reshape_2d(c, flat, 64, 64 * nt);
    auto * full  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 8192, nt);
    ggml_set_name(full, "Qcur_full-3");
    auto * mm = ggml_mul_mat(c, w, input);
    ggml_mul_mat_set_hint(mm, GGML_HINT_SRC0_IS_HADAMARD);
    if (keep) {
        ggml_set_output(mm);
    }
    auto * r = ggml_reshape_2d(c, mm, 4096, nt);
    ggml_set_name(r, "attn_pregate-3");
    auto * view = ggml_view_3d(c, full, 256, 16, nt, 2048, 32768, 1024);
    auto * cont = ggml_cont_2d(c, view, 4096, nt);
    ggml_set_name(cont, "gate_reshaped-3");
    auto * sig = ggml_sigmoid(c, cont);
    ggml_set_name(sig, "gate_sigmoid-3");
    auto * out = ggml_mul(c, r, sig);
    ggml_set_name(out, "attn_gated-3");
    ggml_build_forward_expand(g, out);
    assert(ggml_graph_n_nodes(g) == 9);
    int idx = 0;
    for (auto * t : { qsa, flat, input, mm, r, view, cont, sig, out }) {
        assert(ggml_graph_node(g, idx++) == t);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    if (alias) {
        cont->data = sig->data = out->data = input->data;
    }
    hadamard(w, 64);
    assert(ggml_nbytes(k) == pk.size() && ggml_nbytes(v) == pv.size());
    ggml_backend_tensor_set(k, pk.data(), 0, pk.size());
    ggml_backend_tensor_set(v, pv.data(), 0, pv.size());
    std::vector<int32_t> select(nsel * nt);
    std::vector<float>   x(ggml_nelements(q)), y(ggml_nelements(out));
    for (int valid : { 0, 1, 3, 31, 32, 63, 64, 65, 128, 255, 447, 1024, 1025, 2047, 2048, nsel - 1, nsel }) {
        if (valid > nsel) {
            continue;
        }
        for (int mode = 0; mode < 3; ++mode) {
            for (int token = 0; token < nt; ++token) {
                int count = mode == 1 ? std::max(0, valid - token) : valid;
                for (int i = 0; i < nsel; ++i) {
                    const int cell           = mode == 0 ? i :
                                               mode == 1 ? ((i * 3571 + 13 * token + 8191) % nkv) :
                                                           (i % 43 + 6569);
                    select[token * nsel + i] = i < count ? cell : -1;
                }
            }
            const float sc = mode == 0 ? 1.f : mode == 1 ? 14.f : valid % 2 == 0 ? 0.f : 0.0001f;
            for (auto & a : x) {
                a = std::uniform_real_distribution<float>(-sc, sc)(rng);
            }
            put(full, rng, mode == 1 ? 80.f : 4.f);
            ggml_backend_tensor_set(q, x.data(), 0, ggml_nbytes(q));
            ggml_backend_tensor_set(ids, select.data(), 0, ggml_nbytes(ids));
            assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
            for (float a : y) {
                assert(std::isfinite(a));
                if (!valid) {
                    assert(a == 0.f);
                }
            }
            assert(fwrite(y.data(), 4, y.size(), file) == y.size());
            if (keep) {
                dump(qsa, file);
                dump(mm, file);
            }
            if (keep || (nsel != 2051 && nsel != 2052) || mode != 0 ||
                (valid != 128 && valid != 447 && valid != 1024 && valid != nsel)) {
                continue;
            }
            std::vector<double> times;
            for (int rep = -1; rep < 7; ++rep) {
                auto start = std::chrono::steady_clock::now();
                for (int j = 0; j < 90; ++j) {
                    assert(ggml_backend_graph_compute_async(be, g) == GGML_STATUS_SUCCESS);
                }
                ggml_backend_synchronize(be);
                auto end = std::chrono::steady_clock::now();
                if (rep >= 0) {
                    times.push_back(std::chrono::duration<double, std::micro>(end - start).count() / 90);
                }
            }
            std::sort(times.begin(), times.end());
            fprintf(stderr, "QSA nt=%d nsel=%d valid=%d min %.3f median %.3f max %.3f us\n", nt, nsel, valid,
                    times.front(), times[3], times.back());
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}

int main(int argc, char ** argv) {
    assert(argc == 3);
    const std::string_view arg = argv[2];
    assert(arg == "1" || arg == "4");
    const int nt = arg == "1" ? 1 : 4;

    FILE * f = fopen(argv[1], "wb");
    assert(f);
    auto be = ggml_backend_cuda_init(0);
    assert(be);
    const auto pk = cache(), pv = cache();
    test(be, f, false, true, nt, 2051, pk, pv);
    test(be, f, false, false, nt, 2052, pk, pv);
    test(be, f, true, false, nt, 2051, pk, pv);
    test(be, f, false, true, nt, 2048, pk, pv);
    test(be, f, false, true, nt, 65, pk, pv);
    ggml_backend_free(be);
    assert(fclose(f) == 0);
}
