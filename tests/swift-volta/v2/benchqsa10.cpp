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
    auto * out = ggml_qsa_attn(c, q, k, v, ids, 1.0f / 16.f);
    ggml_set_output(out);
    ggml_build_forward_expand(g, out);
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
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
            if ((nsel != 2051 && nsel != 2052) || mode != 0 ||
                (valid != 128 && valid != 447 && valid != 1024 && valid != nsel)) {
                continue;
            }
            std::vector<double> times;
            for (int rep = -1; rep < 7; ++rep) {
                auto start = std::chrono::steady_clock::now();
                for (int j = 0; j < 90; ++j) {
                    assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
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
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    auto be = ggml_backend_cuda_init(0);
    assert(be);
    const auto pk = cache(), pv = cache();
    for (int nt : { 4, 1 }) {
        for (int ns : { 2051, 2052, 2048, 65 }) {
            test(be, f, nt, ns, pk, pv);
        }
    }
    ggml_backend_free(be);
    assert(fclose(f) == 0);
}
