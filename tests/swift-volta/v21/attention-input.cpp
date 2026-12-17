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

static void timing(ggml_backend_t be, ggml_cgraph * g, const char * label, int keep, int dims) {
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
    printf("attention-input %s keep=%d dims=%d median %.3f us\n", label, keep, dims, times[3]);
}

template <int nt> static void pre(ggml_backend_t be, int kind, FILE * f) {
    auto * c  = ggml_init({ 8ul << 20, nullptr, true });
    auto * g  = ggml_new_graph(c);
    auto * wk = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 256);
    auto * wv = ggml_new_tensor_2d(c, GGML_TYPE_F32, 64, 64);
    ggml_set_name(wk, "cache_k_rot");
    ggml_set_name(wv, "cache_v_rot");
    auto * fq  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 8192, nt);
    auto * fk  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 512, nt);
    auto * fv  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 512, nt);
    auto * gq  = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
    auto * gk  = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
    auto * pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * nt);
    auto * kc  = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 512, 2059);
    auto * vc  = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 512, 2059);
    ggml_set_name(kc, "cache_k_l3");
    ggml_set_name(vc, "cache_v_l3");
    auto * ki = ggml_new_tensor_1d(c, GGML_TYPE_I64, nt);
    auto * vi = ggml_new_tensor_1d(c, GGML_TYPE_I64, nt);
    ggml_set_name(ki, "attn_inp_k_idxs");
    ggml_set_name(vi, "attn_inp_v_idxs");
    const int  dims   = kind == 1 ? 256 : kind == 2 ? 128 : 64;
    const bool keep   = kind == 4;
    auto       rotary = [&](Tensor x) {
        int       sections[4] = { 11, 11, 10, 0 };
        const int mode        = kind == 2 ? GGML_ROPE_TYPE_MROPE : GGML_ROPE_TYPE_IMROPE;
        auto * r = ggml_rope_multi(c, x, pos, nullptr, dims, sections, mode, 32768, 10000000.f, kind == 3 ? .5f : 1.f,
                                   kind == 3 ? 1.f : 0.f, 1.f, 32.f, 1.f);
        if (kind == 3) {
            r->op_params[15] = 192;
        }
        return r;
    };
    auto mm = [&](Tensor w, Tensor x) {
        auto * m = ggml_mul_mat(c, w, x);
        ggml_mul_mat_set_hint(m, GGML_HINT_SRC0_IS_HADAMARD);
        return m;
    };
    auto * q  = ggml_view_3d(c, fq, 256, 16, nt, 2048, 32768, 0);
    auto * qn = ggml_mul(c, ggml_rms_norm(c, q, 1.e-6f), gq);
    auto * qr = rotary(qn);
    if (keep) {
        ggml_set_output(qr);
    }
    auto * qm  = mm(wk, ggml_reshape_2d(c, qr, 256, 16 * nt));
    auto * out = ggml_reshape_3d(c, qm, 256, 16, nt);
    ggml_set_output(out);
    auto * v  = ggml_reshape_3d(c, fv, 256, 2, nt);
    auto * vm = mm(wv, ggml_reshape_2d(c, v, 64, 8 * nt));
    auto * vr = ggml_reshape_3d(c, vm, 256, 2, nt);
    auto * k  = ggml_reshape_3d(c, fk, 256, 2, nt);
    auto * kn = ggml_mul(c, ggml_rms_norm(c, k, 1.e-6f), gk);
    auto * kr = rotary(kn);
    auto * km = mm(wk, ggml_reshape_2d(c, kr, 256, 2 * nt));
    auto * kv = ggml_reshape_3d(c, km, 256, 2, nt);
    auto * sk = ggml_set_rows(c, kc, ggml_view_2d(c, kv, 512, nt, 2048, 0), ki);
    auto * sv = ggml_set_rows(c, vc, ggml_view_2d(c, vr, 512, nt, 2048, 0), vi);
    ggml_build_forward_expand(g, out);
    ggml_build_forward_expand(g, vr);
    ggml_build_forward_expand(g, sk);
    ggml_build_forward_expand(g, sv);
    assert(ggml_graph_n_nodes(g) == 22);
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    hadamard(wk, 256);
    hadamard(wv, 64);
    std::mt19937 rng(627413 + kind);
    auto         write_indices = [&](Tensor t, int64_t ids[nt], int step, bool values) {
        const int base = step == 0 ? 0 : step == 1 ? 2055 : int(rng() % 2059);
        const int jump = step < 2 ? 1 : (values ? 373 : 173);
        for (int i = 0; i < nt; i++) {
            ids[i] = (base + jump * i) % 2059;
        }
        ggml_backend_tensor_set(t, ids, 0, nt * sizeof(int64_t));
    };
    constexpr size_t           bytes = 512 / 32 * 34;
    std::vector<unsigned char> blank(ggml_nbytes(kc), 0x5a), row(bytes);
    for (auto * t : { kc, vc }) {
        ggml_backend_tensor_set(t, blank.data(), 0, blank.size());
    }
    auto dump_rows = [&](Tensor t, const int64_t ids[nt]) {
        assert(t->nb[1] == bytes);
        for (int j = 0; j < nt; j++) {
            ggml_backend_tensor_get(t, row.data(), size_t(ids[j]) * bytes, bytes);
            assert(fwrite(row.data(), 1, bytes, f) == bytes);
        }
    };
    for (int step = 0; step < 40; ++step) {
        int64_t a[nt], b[nt];
        write_indices(ki, a, step, false);
        write_indices(vi, b, step, true);

        int32_t p[4 * nt];
        for (int j = 0; j < 4 * nt; ++j) {
            p[j] = step == 0 ? 0 : step == 1 ? j % 4 : (int) (rng() % 524800);
        }
        ggml_backend_tensor_set(pos, p, 0, sizeof(p));
        put(fq, rng, step == 0 ? 0.f : step == 1 ? .00001f : step % 3 == 0 ? 14.f : 1.f);
        put(fk, rng, step == 0 ? 0.f : step == 1 ? .00002f : 2.f);
        put(fv, rng, step == 0 ? 0.f : step == 1 ? .00004f : 2.f);
        put(gq, rng, step == 2 ? 0.f : 2.0f);
        put(gk, rng, step == 2 ? 0.f : 2.0f);
        assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        dump(out, f);
        dump_rows(kc, a);
        dump_rows(vc, b);
        if (keep) {
            dump(qr, f);
        }
    }
    timing(be, g, "QKV", keep, dims);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}

int main(int argc, char ** argv) {
    assert(argc == 3);
    const std::string_view arg = argv[2];
    assert(arg == "1" || arg == "4");
    const int nt = arg == "1" ? 1 : 4;
    FILE *    f  = fopen(argv[1], "wb");
    assert(f);
    auto be = ggml_backend_cuda_init(0);
    assert(be);
    for (int kind = 0; kind < 5; kind++) {
        if (nt == 4) {
            pre<4>(be, kind, f);
        } else {
            pre<1>(be, kind, f);
        }
    }
    ggml_backend_free(be);
    return fclose(f);
}
