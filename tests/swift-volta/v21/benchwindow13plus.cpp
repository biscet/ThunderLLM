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

static void run(int keep, FILE * f) {
    auto b = ggml_backend_cuda_init(0);
    assert(b);
    auto * c      = ggml_init({ 8ul << 20, nullptr, true });
    auto * g      = ggml_new_graph(c);
    auto   x      = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 4);
    auto   w      = ggml_new_tensor_2d(c, GGML_TYPE_F16, 2048, 12288);
    auto   wa     = ggml_new_tensor_2d(c, GGML_TYPE_F16, 2048, 64);
    auto   wc     = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4, 8192);
    auto   a      = ggml_new_tensor_1d(c, GGML_TYPE_F32, 32);
    auto   dt     = ggml_new_tensor_1d(c, GGML_TYPE_F32, 32);
    auto   cache  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 8192, 7);
    auto   ids    = ggml_new_tensor_1d(c, GGML_TYPE_I32, 3);
    auto   gather = ggml_get_rows(c, cache, ids);
    auto   mm     = ggml_mul_mat(c, w, x);
    auto   fresh  = ggml_view_2d(c, mm, 8192, 4, 4 * 12288, 0);
    auto   cat    = ggml_concat(c, gather, fresh, 1);
    auto   cp     = ggml_cpy(c, ggml_view_2d(c, cat, 8192, 7, 32768, 0), cache);
    ggml_build_forward_expand(g, cp);
    auto y = ggml_silu(c, ggml_ssm_conv(c, ggml_cont(c, ggml_transpose(c, cat)), wc));
    ggml_build_forward_expand(g, y);
    auto qk = [&](int key) {
        auto v   = ggml_view_4d(c, y, 128, 16, 4, 1, 128 * 4, 8192 * 4, 8192 * 4 * 4, key * 2048 * 4);
        auto rms = ggml_rms_norm(c, v, key ? 0.00015f : 1.e-6f / 128.f);
        if (keep == 3) {
            ggml_set_output(rms);
        }
        auto scaled = ggml_scale(c, rms, key ? -0.035f : 1.f / std::sqrt(128.f));
        ggml_build_forward_expand(g, scaled);
        return scaled;
    };
    auto q     = qk(0);
    auto k     = qk(1);
    auto m     = ggml_mul_mat(c, wa, x);
    auto beta  = ggml_view_3d(c, m, 1, 32, 4, 4, 256, 0);
    auto alpha = ggml_view_2d(c, m, 32, 4, 256, 128);
    ggml_build_forward_expand(g, beta);
    ggml_build_forward_expand(g, alpha);
    auto sb   = ggml_sigmoid(c, beta);
    auto gate = ggml_mul(c, ggml_softplus(c, ggml_add(c, alpha, dt)), a);
    ggml_build_forward_expand(g, sb);
    ggml_build_forward_expand(g, gate);
    if (keep == 1) {
        ggml_set_output(m);
        ggml_set_output(cat);
    }
    for (auto t : { y, q, k, sb, gate }) {
        ggml_set_output(t);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(c, b);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    // Guard against reusing consumed MM storage for the Q and K outputs.
    // This layout is safe with separate convolution and Q/K kernel launches.
    if (keep == 2) {
        q->data = mm->data;
        k->data = (float *) mm->data + 8192;
    }
    std::mt19937 rng(9149);
    auto         fill = [&](ggml_tensor * t, float scale) {
        std::vector<float> z(ggml_nelements(t));
        for (auto & v : z) {
            v = scale * (int(rng() % 4097) - 2048) / 2048.f;
        }
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(z.size());
            ggml_fp32_to_fp16_row(z.data(), h.data(), h.size());
            ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
        } else {
            ggml_backend_tensor_set(t, z.data(), 0, ggml_nbytes(t));
        }
    };
    fill(w, 0.07f);
    fill(wa, .86f);
    fill(cache, 1.f);
    for (int i = 0; i < 18; i++) {
        const int offset = i % 5;
        int       rows[] = { offset, offset + 1, offset + 2 };
        if (i % 3 == 2) {
            std::swap(rows[0], rows[2]);
        }
        if (i == 17) {
            rows[0] = rows[1] = rows[2] = 6;
        }
        ggml_backend_tensor_set(ids, rows, 0, 12);
        fill(x, i % 4 == 0 ? 0.f : i % 4 == 1 ? .001f : 2.f);
        fill(wc, i % 3 == 0 ? 23.f : 0.03f);
        fill(a, .5f);
        fill(dt, 2.f);
        assert(ggml_backend_graph_compute(b, g) == GGML_STATUS_SUCCESS);
        for (auto t : { y, q, k, sb, gate, cache, keep == 1 ? m : nullptr, keep == 1 ? cat : nullptr }) {
            if (!t) {
                continue;
            }
            std::vector<float> v(ggml_nelements(t));
            ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
            for (float p : v) {
                assert(std::isfinite(p));
            }
            assert(fwrite(v.data(), 4, v.size(), f) == v.size());
        }
    }
    std::vector<double> times;
    for (int i = 0; i < 7; i++) {
        auto start = std::chrono::steady_clock::now();
        for (int j = 0; j < 90; j++) {
            assert(ggml_backend_graph_compute_async(b, g) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(b);
        times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
                        90);
    }
    std::sort(times.begin(), times.end());
    fprintf(stderr, "window13 keep=%d median %.2f us\n", keep, times[3]);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    ggml_backend_free(b);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    for (int i = 0; i < 4; i++) {
        run(i, f);
    }
    assert(fclose(f) == 0);
}
