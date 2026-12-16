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
static std::mt19937 rng(392);

static void fill(ggml_tensor * t) {
    std::vector<float> p(t->ne[0] * t->ne[1]);
    for (auto & x : p) {
        x = std::uniform_real_distribution<float>(-.12f, .12f)(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        assert(ggml_nbytes(t) % (p.size() * 4) == 0);
        for (size_t i = 0; i < ggml_nbytes(t); i += p.size() * 4) {
            std::rotate(p.begin(), p.begin() + 3, p.end());
            ggml_backend_tensor_set(t, p.data(), i, p.size() * 4);
        }
        return;
    }
    std::vector<unsigned char> data(ggml_nbytes(t) / t->ne[2]);
    assert(ggml_quantize_chunk(t->type, p.data(), data.data(), 0, t->ne[1], t->ne[0], nullptr) == data.size());
    for (int j = 0; j < t->ne[2]; ++j) {
        std::rotate(data.begin(), data.begin() + ggml_row_size(t->type, t->ne[0]), data.end());
        ggml_backend_tensor_set(t, data.data(), j * data.size(), data.size());
    }
}

static void moe(ggml_backend_t be, ggml_type up, ggml_type dn, FILE * f) {
    auto *        c    = ggml_init({ 8ul << 20, nullptr, true });
    auto *        g    = ggml_new_graph(c);
    auto *        a    = ggml_new_tensor_3d(c, up, 2048, 1024, 256);
    auto *        b    = ggml_new_tensor_3d(c, dn, 512, 2048, 256);
    auto *        x    = ggml_new_tensor_3d(c, GGML_TYPE_F32, 2048, 1, 4);
    auto *        w    = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, 8, 4);
    auto *        ids  = ggml_new_tensor_2d(c, GGML_TYPE_I32, 8, 4);
    auto *        act  = ggml_mul_mat_id_swiglu(c, a, x, ids);
    auto *        down = ggml_mul_mat_id(c, b, act, ids);
    auto *        wr   = ggml_mul(c, down, w);
    ggml_tensor * sum  = nullptr;
    for (int i = 0; i < 8; i++) {
        auto * v = ggml_view_2d(c, wr, 2048, 4, wr->nb[2], i * wr->nb[1]);
        sum      = i ? ggml_add(c, sum, v) : v;
    }
    ggml_set_output(sum);
    ggml_build_forward_expand(g, sum);
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill(a);
    fill(b);
    fill(w);
    fill(x);
    std::vector<float> value(8192);
    for (int n : { 32, 26, 21, 16, 8 }) {
        int ordered[32];
        for (int i = 0; i < 32; ++i) {
            ordered[i] = ((i % n) * 17 + 31) % 256;
        }
        for (int i = 0; i < 32; i += 8) {
            std::shuffle(ordered + i, ordered + i + 8, rng);
        }
        ggml_backend_tensor_set(ids, ordered, 0, sizeof ordered);
        for (int j = 0; j < 4; j++) {
            assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_tensor_get(sum, value.data(), 0, ggml_nbytes(sum));
        for (auto v : value) {
            assert(std::isfinite(v));
        }
        assert(fwrite(value.data(), 4, value.size(), f) == value.size());
        std::vector<double> times;
        for (int j = 0; j < 9; j++) {
            auto t = std::chrono::steady_clock::now();
            for (int z = 0; z < 80; z++) {
                assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(be);
            times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() /
                            80);
        }
        std::sort(times.begin(), times.end());
        printf("moe %d %d %d %.2f\n", up, dn, n, times[4]);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    auto b = ggml_backend_cuda_init(0);
    assert(b);
    moe(b, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, f);
    moe(b, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, f);
    ggml_backend_free(b);
    fclose(f);
}
