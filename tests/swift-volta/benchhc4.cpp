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
#include <string>
#include <vector>

static std::mt19937 rng(627262);

static void fill(ggml_tensor * t, float scale) {
    std::vector<float> vals(ggml_nelements(t));
    for (auto & x : vals) {
        x = scale * std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, vals.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<char> data(ggml_nbytes(t));
        size_t            used = ggml_quantize_chunk(t->type, vals.data(), data.data(), 0, t->ne[1], t->ne[0], nullptr);
        assert(used == data.size());
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
}

static void test(int k, int m, int r, int n, FILE * f) {
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    ggml_context * c    = ggml_init({ 8ul << 20, nullptr, true });
    auto *         g    = ggml_new_graph(c);
    auto *         x    = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, n);
    auto *         base = ggml_new_tensor_2d(c, r == 8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16, k, m);
    ggml_set_name(base,
                  r == 8 ? (m == 248320 ? "output.weight" : "swift_draft_proj.weight") : "blk.0.attn_qkv_gate.weight");
    auto * out = ggml_mul_mat(c, base, x);
    ggml_set_output(out);
    ggml_build_forward_expand(g, out);
    auto buf = ggml_backend_alloc_ctx_tensors(c, backend);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    int                chunk = std::min(m, 512);
    std::vector<float> vals(k * chunk);
    std::vector<char>  data(ggml_row_size(base->type, k) * chunk);
    for (auto & x : vals) {
        x = 0.02f * std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    }
    for (int j = 0; j < m; j += chunk) {
        int count = std::min(chunk, m - j);
        std::rotate(vals.begin(), vals.begin() + 131, vals.end());
        auto used = ggml_quantize_chunk(base->type, vals.data(), data.data(), 0, count, k, nullptr);
        ggml_backend_tensor_set(base, data.data(), j * ggml_row_size(base->type, k), used);
    }
    std::vector<float> value(m * n);
    for (int i = 0; i < 28; i++) {
        fill(x, i % 2 ? 0.75f : 0.13f);
        assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, value.data(), 0, ggml_nbytes(out));
        for (auto v : value) {
            assert(std::isfinite(v));
        }
        assert(fwrite(value.data(), sizeof(float), value.size(), f) == value.size());
    }
    int                 rounds = r == 8 ? 450 : 180;
    std::vector<double> times;
    for (int rep = -1; rep < 7; rep++) {
        auto start = std::chrono::steady_clock::now();
        for (int p = 0; p < rounds; p++) {
            assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(backend);
        auto end = std::chrono::steady_clock::now();
        if (rep >= 0) {
            times.push_back(std::chrono::duration<double, std::micro>(end - start).count() / rounds);
        }
    }
    std::sort(times.begin(), times.end());
    fprintf(stderr, "tested %dx%d r=%d cols=%d min %.2f med %.2f us max %.2f GB/s %.1f extra=%d\n", k, m, r, n,
            times[0], times[3], times.back(), ggml_nbytes(base) / 1000. / times[3], int(base->extra != nullptr));
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    ggml_backend_free(backend);
}

int main(int argc, char ** argv) {
    assert(argc == 3);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    if (std::string(argv[2]) == "q8") {
        test(8192, 260, 8, 4, f);
        test(256, 8192, 8, 4, f);
    } else {
        for (int n : { 4 }) {
            for (int m : { 64, 512, 8192, 12288 }) {
                test(2048, m, 0, n, f);
            }
            test(4096, 2048, 0, n, f);
        }
    }
    fclose(f);
}
