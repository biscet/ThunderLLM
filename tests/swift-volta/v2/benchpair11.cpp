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
    std::vector<float>         imp(t->ne[0], 1.f);
    assert(ggml_quantize_chunk(t->type, p.data(), data.data(), 0, t->ne[1], t->ne[0],
                               t->type == GGML_TYPE_IQ4_XS ? imp.data() : nullptr) == data.size());
    for (int j = 0; j < t->ne[2]; ++j) {
        std::rotate(data.begin(), data.begin() + ggml_row_size(t->type, t->ne[0]), data.end());
        ggml_backend_tensor_set(t, data.data(), j * data.size(), data.size());
    }
}

static void moe(ggml_backend_t be, ggml_type up, ggml_type dn, FILE * f, int nt) {
    auto * c      = ggml_init({ 8ul << 20, nullptr, true });
    auto * g      = ggml_new_graph(c);
    auto * a      = ggml_new_tensor_3d(c, up, 2048, 1024, 256);
    auto * b      = ggml_new_tensor_3d(c, dn, 512, 2048, 256);
    auto * seed   = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, nt);
    auto * z      = ggml_scale(c, seed, .75f);
    auto * router = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 256);
    ggml_set_name(router, "blk.0.ffn_gate_inp.weight");
    auto * sw     = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 1);
    auto * gw     = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 2048, 512);
    auto * uw     = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 2048, 512);
    auto * dw     = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 512, 2048);
    auto * logits = ggml_mul_mat(c, router, z);
    auto * p      = ggml_soft_max(c, logits);
    auto * pp     = ggml_reshape_3d(c, p, 1, 256, nt);
    auto * ids    = ggml_argsort_top_k(c, p, 8);
    auto * get    = ggml_get_rows(c, pp, ids);
    auto * sel    = ggml_reshape_2d(c, get, 8, nt);
    auto * cl     = ggml_clamp(c, ggml_sum_rows(c, sel), 1.e-6f, INFINITY);
    auto * w      = ggml_reshape_3d(c, ggml_div(c, sel, cl), 1, 8, nt);
    ggml_build_forward_expand(g, w);
    auto *        x    = ggml_reshape_3d(c, z, 2048, 1, nt);
    auto *        act  = ggml_mul_mat_id_swiglu(c, a, x, ids);
    auto *        down = ggml_mul_mat_id(c, b, act, ids);
    auto *        wr   = ggml_mul(c, down, w);
    ggml_tensor * sum  = nullptr;
    for (int i = 0; i < 8; i++) {
        auto * v = ggml_view_2d(c, wr, 2048, nt, wr->nb[2], i * wr->nb[1]);
        ggml_build_forward_expand(g, v);
        sum = i ? ggml_add(c, sum, v) : v;
    }
    ggml_set_output(act);
    ggml_set_output(sum);
    ggml_build_forward_expand(g, sum);
    auto * mixed  = ggml_swiglu_split(c, ggml_mul_mat(c, gw, z), ggml_mul_mat(c, uw, z));
    auto * shared = ggml_mul_mat(c, dw, mixed);
    auto * side   = ggml_mul_mat(c, sw, z);
    auto * result = ggml_add(c, sum, ggml_mul(c, shared, ggml_sigmoid(c, side)));
    ggml_build_forward_expand(g, shared);
    ggml_build_forward_expand(g, side);
    ggml_set_output(result);
    ggml_build_forward_expand(g, result);
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    fill(a);
    fill(b);
    fill(gw);
    fill(uw);
    fill(dw);
    fill(sw);
    fill(router);
    if (up == GGML_TYPE_Q5_K) {
        result->data = sum->data;
    }
    std::vector<float>          value(2048 * nt), weights(8 * nt), input(2048 * nt), scores(256 * nt);
    std::vector<unsigned short> hidden(512 * 8 * nt);
    for (int n : { 8, 16, 24 }) {
        if (n > 8 * nt) {
            continue;
        }
        for (int rep = 0; rep < 5; ++rep) {
            for (size_t i = 0; i < input.size(); ++i) {
                float v  = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
                input[i] = (rep == 0 ? 0.f : rep == 1 ? 1.e-6f : rep == 2 ? 4.f : rep == 3 ? .01f : 1.f) * v;
                if (rep == 3) {
                    input[i] = (i % 32 == 0 ? 127.f : float(int(i % 29) - 15) + .5f) * .03125f;
                }
            }
            ggml_backend_tensor_set(seed, input.data(), 0, ggml_nbytes(seed));

            assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(result, value.data(), 0, ggml_nbytes(result));
            ggml_backend_tensor_get(act, hidden.data(), 0, ggml_nbytes(act));
            ggml_backend_tensor_get(w, weights.data(), 0, ggml_nbytes(w));
            assert(fwrite(hidden.data(), 2, hidden.size(), f) == hidden.size());
            assert(fwrite(weights.data(), 4, weights.size(), f) == weights.size());
            for (int r = 0; r < nt; ++r) {
                int32_t ix[8];
                ggml_backend_tensor_get(ids, ix, r * ids->nb[1], sizeof(ix));
                assert(fwrite(ix, 4, 8, f) == 8);
            }
            for (auto v : value) {
                assert(std::isfinite(v));
            }
            assert(fwrite(value.data(), 4, value.size(), f) == value.size());
        }
        if (nt < 4) {
            continue;
        }
        std::vector<double> times;
        for (int j = 0; j < 7; j++) {
            auto t = std::chrono::steady_clock::now();
            for (int z = 0; z < 80; z++) {
                assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(be);
            times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() /
                            80);
        }
        std::sort(times.begin(), times.end());
        printf("fork %d %d %d median %.3f us\n", up, dn, n, times[3]);
        fflush(stdout);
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
    moe(b, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, f, 4);
    moe(b, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, f, 4);
    moe(b, GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K, f, 4);
    moe(b, GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, f, 4);
    moe(b, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, f, 3);
    ggml_backend_free(b);
    fclose(f);
}
