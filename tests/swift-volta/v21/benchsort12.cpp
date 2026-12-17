#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::mt19937 rng(627262);

static void test(int k, int m, FILE * f) {
    constexpr int n       = 248320;
    auto          backend = ggml_backend_cuda_init(0);
    assert(backend);
    ggml_context * c   = ggml_init({ 8ul << 20, nullptr, true });
    auto *         g   = ggml_new_graph(c);
    auto *         x   = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, m);
    auto *         out = ggml_top_k(c, x, k);
    ggml_set_output(out);
    ggml_build_forward_expand(g, out);
    auto buf = ggml_backend_alloc_ctx_tensors(c, backend);
    assert(buf);
    std::vector<float> logits(n * m);
    std::vector<int>   best(n), got(m * k);
    for (int i = 0; i < 18; i++) {
        for (int j = 0; j < m * n; j++) {
            float v = std::uniform_real_distribution<float>(-2.f, 2.f)(rng);
            switch (i) {
                case 0:
                    v = NAN;
                    break;
                case 1:
                    v = -INFINITY;
                    break;
                case 2:
                    v = j % 2 ? 0.f : -0.f;
                    break;
                case 3:
                    v = INFINITY;
                    break;
                case 4:
                    v = j % (n + 7);
                    break;
                case 5:
                    v = -float(j % n);
                    break;
                case 6:
                    v = (j % n >= n - 128) ? float(j % n) : -INFINITY;
                    break;
                case 7:
                    v = j % 33 == 0 ? NAN : (j % 245 == 0 ? INFINITY : v);
                    break;
                case 8:
                    v = float(rng() % 13) - 7;
                    break;
                case 16:
                    v = j % n == 1 ? std::ldexp(1.0f, -149) :
                                     (j % n == 2 ? -std::ldexp(1.0f, -149) : (j % 2 ? -0.f : 0.f));
                    break;
                case 17:
                    v = j % 4 == 0 ? -std::ldexp(1.0f, -127) :
                        j % 4 == 1 ? std::ldexp(1.0f, -127) :
                                     (j % 4 == 2 ? std::ldexp(1.0f, -135) : -0.f);
                    break;
                case 9:
                    v = j % 81 == 0 ? v : -INFINITY;
                    break;
            }
            logits[j] = v;
        }
        ggml_backend_tensor_set(x, logits.data(), 0, ggml_nbytes(x));
        assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        for (int row = 0; row < m; row++) {
            for (int j = 0; j < n; j++) {
                best[j] = j;
            }
            auto at = [&](int a) {
                float v = logits[row * n + a];
                return std::isnan(v) ? -INFINITY : (std::fpclassify(v) == FP_SUBNORMAL ? 0.f : v);
            };
            std::partial_sort(best.begin(), best.begin() + k, best.end(), [&](int a, int b) {
                float va = at(a), vb = at(b);
                return va > vb || (va == vb && a < b);
            });
            for (int j = 0; j < k; j++) {
                if (best[j] != got[row * k + j]) {
                    fprintf(stderr, "mismatch %d case=%d row=%d col=%d ref=%d got=%d\n", k, i, row, j, best[j],
                            got[row * k + j]);
                    abort();
                }
            }
        }
        assert(fwrite(got.data(), sizeof(int), got.size(), f) == got.size());
    }
    std::vector<double> times;
    for (int rep = -1; rep < 5; rep++) {
        auto start = std::chrono::steady_clock::now();
        for (int p = 0; p < 120; p++) {
            assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        auto end = std::chrono::steady_clock::now();
        if (rep >= 0) {
            times.push_back(std::chrono::duration<double, std::micro>(end - start).count() / 120);
        }
    }
    std::sort(times.begin(), times.end());
    fprintf(stderr, "passed m=%d k=%d us=%.2f\n", m, k, times[2]);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    test(1, 1, f);
    for (int k : { 2, 20, 21, 32, 63, 64 }) {
        test(k, 4, f);
    }
    assert(fclose(f) == 0);
}
