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

// Standalone Swift router. Keep IDs at the real stride of 256, not packed.
// Compare complete files with cmp, including all-equal rows, repeated winners
// from one lane, interleaved ties, clamped sums and uneven random scales.
static void test(ggml_backend_t be, FILE * file, int nt, bool matrix, bool scaled) {
    auto *        c = ggml_init({ 8ul << 20, nullptr, true });
    auto *        g = ggml_new_graph(c);
    auto *        x = ggml_new_tensor_2d(c, GGML_TYPE_F32, matrix ? 2048 : 256, nt);
    ggml_tensor * w = nullptr;
    if (matrix) {
        w = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 256);
        ggml_set_name(w, "blk.0.ffn_gate_inp.weight");
    }
    const int    reps = nt == 4 && !scaled ? 16 : 1;
    ggml_tensor *ids = nullptr, *out = nullptr, *logits = nullptr;
    for (int i = 0; i < reps; ++i) {
        logits      = matrix ? ggml_mul_mat(c, w, x) : x;
        auto * p    = ggml_soft_max(c, logits);
        auto * q    = ggml_reshape_3d(c, p, 1, 256, nt);
        ids         = ggml_argsort_top_k(c, p, 8);
        auto * sel  = ggml_get_rows(c, q, ids);
        auto * view = ggml_reshape_2d(c, sel, 8, nt);
        auto * sum  = ggml_sum_rows(c, view);
        auto * cl   = ggml_clamp(c, sum, scaled ? 0.3f : 1.e-6f, INFINITY);
        auto * div  = ggml_div(c, view, cl);
        out         = ggml_reshape_3d(c, div, 1, 8, nt);
        if (scaled) {
            out = ggml_scale(c, out, -1.75f);
        }
        // ggml_set_output on these two views would also protect ARGSORT
        // and DIV, preventing the fusion. The context owns all buffers.
        if (matrix) {
            ggml_set_output(logits);
        }
        ggml_build_forward_expand(g, out);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937                          rng(21037);
    std::uniform_real_distribution<float> rnd(-1.f, 1.f);
    if (matrix) {
        std::vector<float> r(ggml_nelements(w));
        for (auto & v : r) {
            v = rnd(rng) * 0.07f;
        }
        ggml_backend_tensor_set(w, r.data(), 0, ggml_nbytes(w));
    }
    std::vector<float> a(ggml_nelements(x)), prob(8 * nt), raw(256 * nt);
    for (int j = 0; j < (matrix ? 48 : 128); ++j) {
        for (int i = 0; i < (int) a.size(); ++i) {
            switch (j % 9) {
                case 0:
                    a[i] = 0.f;
                    break;
                case 1:
                    a[i] = ((i + j) % 32 == 1) ? 4.f : -3.f;
                    break;
                case 2:
                    a[i] = float((i * 13 + j) % 23);
                    break;
                case 3:
                    a[i] = 1.e-8f * rnd(rng);
                    break;
                case 4:
                    a[i] = 480.f * rnd(rng);
                    break;
                case 5:
                    a[i] = float((i + j) % 5 == 0);
                    break;
                default:
                    a[i] = rnd(rng) * float(1 + j % 4);
                    break;
            }
        }
        ggml_backend_tensor_set(x, a.data(), 0, ggml_nbytes(x));
        assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        if (matrix) {
            ggml_backend_tensor_get(logits, raw.data(), 0, ggml_nbytes(logits));
            assert(fwrite(raw.data(), 4, raw.size(), file) == raw.size());
        }
        ggml_backend_tensor_get(out, prob.data(), 0, ggml_nbytes(out));
        for (auto v : prob) {
            assert(std::isfinite(v));
        }
        assert(fwrite(prob.data(), 4, prob.size(), file) == prob.size());
        for (int r = 0; r < nt; ++r) {
            int32_t ix[8];
            ggml_backend_tensor_get(ids, ix, r * ids->nb[1], sizeof(ix));
            bool seen[256] = {};
            for (int k = 0; k < 8; ++k) {
                assert(ix[k] >= 0 && ix[k] < 256 && !seen[ix[k]]);
                if (j % 9 == 0) {
                    assert(ix[k] == k);
                }
                seen[ix[k]] = true;
            }
            assert(fwrite(ix, 4, 8, file) == 8);
        }
    }
    if (reps > 1) {
        for (auto & v : a) {
            v = rnd(rng);
        }
        ggml_backend_tensor_set(x, a.data(), 0, ggml_nbytes(x));
        std::vector<double> times;
        for (int trial = -1; trial < 7; ++trial) {
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 96; ++it) {
                assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(be);
            auto t1 = std::chrono::steady_clock::now();
            if (trial >= 0) {
                times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / (96 * reps));
            }
        }
        std::sort(times.begin(), times.end());
        fprintf(stderr, "Router%s nt=%d min %.3f median %.3f max %.3f us\n", matrix ? "+projection" : "", nt,
                times.front(), times[3], times.back());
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
    for (int n : { 4, 1, 2, 3, 5 }) {
        test(be, f, n, false, false);
        test(be, f, n, false, true);
        test(be, f, n, true, false);
    }
    ggml_backend_free(be);
    assert(fclose(f) == 0);
}
