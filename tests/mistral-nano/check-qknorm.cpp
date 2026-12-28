// Compare stdout across THUNDER_NEMO_QKNORM=0 and =1 in separate processes.
// Optional argv[2] times the ordinary three-token graph in batches.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

enum layout { normal, early_view, wide_stride, shifted, changed_factor, changed_eps, barrier, live_norm };

static void check(ggml_backend_t backend, int tokens, layout mode, int reps = 0) {
    ggml_context_ptr ctx(ggml_init({4u << 20, nullptr, true}));
    auto * c = ctx.get();
    auto * g = ggml_new_graph(c);
    const int stride = mode == wide_stride ? 16928 : 16896;
    const int off = mode == shifted ? 4 : 0;
    const float eps = 1e-6f/128;
    const float factor = 1.f/std::sqrt(128.f);
    const float eps_k = mode == changed_eps ? eps*8 : eps;
    const float factor_k = mode == changed_factor ? factor*2 : factor;
    auto * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, stride, tokens);
    auto part = [&](int pos, int steps) {
        return ggml_view_4d(c, x, 128, 24, steps, tokens, 128*sizeof(float), 3072*sizeof(float),
                stride*sizeof(float), (pos+off)*sizeof(float));
    };
    auto * qv = part(0, 1);
    auto * kv = part(3072, 3);
    auto * rq = ggml_rms_norm(c, qv, eps);
    if (mode == live_norm) ggml_set_output(rq);
    auto * q = ggml_scale(c, rq, factor);
    auto * k = ggml_scale(c, ggml_rms_norm(c, kv, eps_k), factor_k);
    if (mode == early_view) ggml_build_forward_expand(g, kv);
    ggml_build_forward_expand(g, q);
    if (mode == barrier) ggml_build_forward_expand(g, ggml_scale_inplace(c, x, -0.5f));
    ggml_build_forward_expand(g, k);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));
    assert(buf);
    std::mt19937 rng(17011);
    std::vector<float> data(ggml_nelements(x));
    auto capture = [&](ggml_tensor * dst, int pos, int heads, float e, float f) {
        std::vector<float> actual(ggml_nelements(dst));
        ggml_backend_tensor_get(dst, actual.data(), 0, ggml_nbytes(dst));
        for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < heads; ++h) {
                const auto * src = data.data()+stride*t+off+pos+h*128;
                const float scale = mode == barrier && pos ? -0.5f : 1.f;
                double sum = 0;
                for (int i = 0; i < 128; ++i) {
                    const double v = src[i]*scale;
                    sum += v*v;
                }
                for (int i = 0; i < 128; ++i) {
                    const double ref = src[i]*scale*f/std::sqrt(sum/128 + e);
                    const float got = actual[(t*heads+h)*128 + i];
                    assert(std::isfinite(got) && std::abs(got-ref) <= 2e-6*(1 + std::abs(ref)));
                }
            }
        }
        assert(std::fwrite(actual.data(), sizeof(float), actual.size(), stdout) == actual.size());
    };
    for (int rep = 0; rep < 4; ++rep) {
        for (auto & a : data) a = float(int(rng()%65536)*2 - 65535)/32749.f;
        for (int t = 0; t < tokens; ++t) {
            auto * p = data.data() + t*stride + off;
            std::fill_n(p+128, 128, 0.f);
            for (int i = 0; i < 128; ++i) {
                p[i] *= 0.00005f;
                p[3072+i] *= 0.00005f;
                p[3072+128+i] *= 10000.f;
            }
        }
        ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
        for (auto * dst : { q, k, rq }) ggml_backend_tensor_memset(dst, 0xff, 0, ggml_nbytes(dst));
        assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        capture(q, 0, 24, eps, factor);
        capture(k, 3072, 72, eps_k, factor_k);
        if (mode == live_norm) capture(rq, 0, 24, eps, 1.f);
    }
    std::fprintf(stderr, "PASS %s t=%d layout=%d\n", ggml_backend_name(backend), tokens, int(mode));
    if (reps) {
        using clock = std::chrono::steady_clock;
        std::vector<double> samples;
        for (int batch = 0; batch < 6; ++batch) {
            const auto start = clock::now();
            for (int r = 0; r < reps; ++r) assert(ggml_backend_graph_compute_async(backend, g) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
            if (batch) samples.push_back(std::chrono::duration<double, std::micro>(clock::now()-start).count()/reps);
        }
        std::sort(samples.begin(), samples.end());
        std::fprintf(stderr, "%s t=3 median %.3f us/graph\n", ggml_backend_name(backend), samples[2]);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2 || argc > 3) return 2;
    const int reps = argc == 3 ? std::atoi(argv[2]) : 0;
    assert(reps >= 0 && reps <= 100000);
    ggml_backend_ptr backend(ggml_backend_init_by_name(argv[1], nullptr));
    assert(backend);
    for (int n : { 1, 2, 3, 4 }) check(backend.get(), n, normal, n == 3 ? reps : 0);
    for (auto mode : { early_view, wide_stride, shifted, changed_factor, changed_eps, barrier, live_norm }) {
        check(backend.get(), 3, mode);
    }
    assert(std::fflush(stdout) == 0);
}
