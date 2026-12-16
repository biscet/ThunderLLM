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
    auto *        c       = ggml_init({ 8ul << 20, nullptr, true });
    auto *        g       = ggml_new_graph(c);
    auto          x       = ggml_new_tensor_2d(c, GGML_TYPE_F32, 8192, 13);
    auto          w       = ggml_new_tensor_2d(c, GGML_TYPE_F16, 4, 8192);
    auto          t       = ggml_cont(c, ggml_transpose(c, x));
    ggml_tensor * acc     = nullptr;
    int           spacing = keep == 2 ? 2 : 3;
    for (int j = 0; j < 4; j++) {
        auto part  = ggml_cont(c, ggml_transpose(c, ggml_view_2d(c, t, 4, 8192, 52, j * spacing * 4)));
        auto wp    = ggml_cont(c, ggml_view_2d(c, w, 1, 8192, 8, j * 2));
        auto scale = ggml_cast(c, ggml_reshape_1d(c, wp, 8192), GGML_TYPE_F32);
        auto prod  = ggml_mul(c, part, scale);
        acc        = acc ? ggml_add(c, acc, prod) : prod;
    }
    auto y = ggml_cont(c, ggml_silu(c, acc));
    ggml_build_forward_expand(g, y);
    if (keep == 1) {
        ggml_set_output(t);
    }
    ggml_set_output(y);
    auto buf = ggml_backend_alloc_ctx_tensors(c, b);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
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
    for (int i = 0; i < 18; i++) {
        fill(x, i % 4 == 0 ? 0.f : i % 4 == 1 ? .001f : 2.f);
        fill(w, i % 3 == 0 ? 23.f : 0.03f);
        assert(ggml_backend_graph_compute(b, g) == GGML_STATUS_SUCCESS);
        for (auto a : { y, keep == 1 ? t : nullptr }) {
            if (!a) {
                continue;
            }
            std::vector<float> v(ggml_nelements(a));
            ggml_backend_tensor_get(a, v.data(), 0, ggml_nbytes(a));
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
    fprintf(stderr, "PLE fallback=%d median %.2f us\n", keep, times[3]);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    ggml_backend_free(b);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    for (int i = 0; i < 3; i++) {
        run(i, f);
    }
    fclose(f);
}
