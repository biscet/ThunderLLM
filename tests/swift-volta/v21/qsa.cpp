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
                 std::string_view             suite,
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
    std::vector<int>     lengths;
    if (suite == "gaps") {
        lengths = { 0,   1,   16,  32,  48,  63,  64,  65,  96,   127,  128,  129, 150,
                    191, 192, 193, 255, 256, 257, 447, 448, 1023, 1024, 1025, nsel };
    } else if (suite == "sparse") {
        lengths = { 1, 16, 32, 48, 64, 65, 96, 128, 150, 192, 256, 447, 1024, 2051 };
    } else {
        lengths = { 64, 128, 150, 192, 256, 257, 320, 384, 385, 447, 448, 512, 576, 640, 704, 768, 832, 1024, 2051 };
    }
    const int modes = suite == "gaps" ? 6 : 3;
    for (int valid : lengths) {
        if (valid > nsel) {
            continue;
        }
        for (int mode = 0; mode < modes; ++mode) {
            for (int token = 0; token < nt; ++token) {
                int count = mode == 1 ? std::max(0, valid - token) : valid;
                for (int i = 0; i < nsel; ++i) {
                    const int  cell          = mode == 0 ? i :
                                               mode == 1 ? ((i * 3571 + 13 * token + 8191) % nkv) :
                                                           (i % 43 + 6569);
                    const bool hole          = mode == 3 ? ((i / 64) % 3 == 1) :
                                               mode == 4 ? ((i % 47) == 12 || i == 128) :
                                               mode == 5 ? i == 192 || i == 256 || (i % 2 && i % 5) :
                                                           false;
                    select[token * nsel + i] = i < count && !hole ? cell : -1;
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
            if (suite == "gaps" || mode != 0) {
                continue;
            }
            const auto compute = suite == "mid" ? ggml_backend_graph_compute_async : ggml_backend_graph_compute;
            std::vector<double> times;
            for (int rep = -1; rep < 5; ++rep) {
                auto start = std::chrono::steady_clock::now();
                for (int j = 0; j < 40; ++j) {
                    assert(compute(be, g) == GGML_STATUS_SUCCESS);
                }
                ggml_backend_synchronize(be);
                auto end = std::chrono::steady_clock::now();
                if (rep >= 0) {
                    times.push_back(std::chrono::duration<double, std::micro>(end - start).count() / 40);
                }
            }
            std::sort(times.begin(), times.end());
            fprintf(stderr, "QSA nt=%d nsel=%d valid=%d min %.3f median %.3f max %.3f us\n", nt, nsel, valid,
                    times.front(), times[2], times.back());
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}

int main(int argc, char ** argv) {
    assert(argc == 3);
    const std::string_view suite = argv[2];
    assert(suite == "gaps" || suite == "sparse" || suite == "mid");
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    auto be = ggml_backend_cuda_init(0);
    assert(be);
    const auto pk = cache(), pv = cache();
    if (suite == "gaps") {
        for (int nt : { 4, 1 }) {
            for (int ns : { 2048, 2049, 2051, 2052, 2112, 2113 }) {
                test(be, f, nt, ns, suite, pk, pv);
            }
        }
    } else {
        test(be, f, suite == "mid" ? 1 : 4, 2051, suite, pk, pv);
        test(be, f, suite == "mid" ? 4 : 1, 2051, suite, pk, pv);
    }
    ggml_backend_free(be);
    assert(fclose(f) == 0);
}
