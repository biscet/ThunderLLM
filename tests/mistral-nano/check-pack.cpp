// Compare stdout across THUNDER_NEMO_QK_PACK=0 and =1 in separate processes.
// Set THUNDER_NEMO_QKNORM=1 and THUNDER_NEMO_PAD=1 in both processes.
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
#include <cstring>
#include <random>
#include <vector>

enum layout { normal, moved_value, middle_query, clamped, live_query, live_decay, barrier };

static void check(ggml_backend_t backend, int t, layout mode, int reps = 0) {
    ggml_context_ptr ctx(ggml_init({4u << 20, nullptr, true}));
    auto * c = ctx.get();
    auto * graph = ggml_new_graph(c);
    auto matrix = [c](int n, int rows) { return ggml_new_tensor_2d(c, GGML_TYPE_F32, n, rows); };
    auto * x = matrix(16896, t);
    auto * alpha = matrix(24, t);
    auto * beta = matrix(72, t);
    auto * dt = matrix(24, 1);
    auto * a = matrix(24, 1);
    const int v_off = mode == moved_value ? 12284 : 12288;
    const int q_step = mode == middle_query ? 1 : 2;
    auto norm = [&](int pos, int steps) {
        auto * v = ggml_view_4d(c, x, 128, 24, steps, t, 128*4, 3072*4, 16896*4, pos*4);
        return ggml_scale(c, ggml_rms_norm(c, v, 1e-6f/128), 1.f/std::sqrt(128.f));
    };
    auto * v = ggml_view_4d(c, x, 64, 24, 3, t, 64*4, 1536*4, 16896*4, v_off*4);
    auto * q = norm(0, 1);
    auto * k = norm(3072, 3);
    auto * decay = ggml_mul(c, ggml_softplus(c, ggml_add(c, alpha, dt)), a);
    if (mode == clamped) decay = ggml_clamp(c, decay, -1.25f, 0.f);
    auto * g = ggml_reshape_3d(c, decay, 24, 1, t);
    auto * b = ggml_sigmoid(c, beta);
    auto * gp = ggml_pad(c, g, 0, 2, 0, 0);
    auto * qp = ggml_pad_ext(c, q, 0, 0, 0, 0, q_step, 2-q_step, 0, 0);
    auto * vp = ggml_pad(c, v, 64, 0, 0, 0);
    if (mode == live_query) ggml_set_output(q);
    if (mode == live_decay) ggml_set_output(decay);
    // Nano places the value view before the two normalizations.
    for (auto * node : {v, q, k}) ggml_build_forward_expand(graph, node);
    if (mode == barrier) ggml_build_forward_expand(graph, ggml_scale_inplace(c, alpha, -1.f));
    for (auto * node : {g, b, gp, qp, vp}) ggml_build_forward_expand(graph, node);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));
    assert(buf);
    std::mt19937 rng(17011);
    auto values = [&](ggml_tensor * src) {
        std::vector<float> r(ggml_nelements(src));
        for (auto & el : r) el = (int(rng()%65536)*2 - 65535)/32768.f;
        return r;
    };
    auto set = [](ggml_tensor * node, const std::vector<float> & data) {
        ggml_backend_tensor_set(node, data.data(), 0, ggml_nbytes(node));
    };
    auto capture = [](ggml_tensor * dst, const std::vector<float> & expected, bool exact = false) {
        std::vector<float> data(ggml_nelements(dst));
        assert(data.size() == expected.size());
        ggml_backend_tensor_get(dst, data.data(), 0, ggml_nbytes(dst));
        if (exact) assert(!std::memcmp(data.data(), expected.data(), ggml_nbytes(dst)));
        for (size_t j = 0; j < data.size(); ++j) {
            assert(std::isfinite(data[j]) && std::abs(data[j]-expected[j]) <= 3e-6f*(1.f + std::abs(expected[j])));
        }
        assert(std::fwrite(data.data(), sizeof(float), data.size(), stdout) == data.size());
    };
    for (int rep = 0; rep < 4; ++rep) {
        auto data = values(x), al = values(alpha), be = values(beta), bias = values(dt), mul = values(a);
        for (float & z : al) z *= 16;
        for (float & z : be) z *= 9;
        for (float & z : mul) z = -std::abs(z);
        for (int i = 0; i < t; ++i) {
            auto * p = data.data()+16896*i;
            std::fill_n(p+128, 128, 0.f);
            for (int j = 0; j < 128; ++j) p[j] *= 0.00005f;
            for (int j = 0; j < 3; ++j) {
                bias[j] = 0.f;
                al[24*i+j] = 20.f + (j-1)/1024.f;
            }
        }
        set(x, data); set(alpha, al); set(beta, be); set(dt, bias); set(a, mul);
        for (auto * node : {q, k, decay, b, gp, qp, vp}) ggml_backend_tensor_memset(node, 0xff, 0, ggml_nbytes(node));
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        std::vector<float> qr(3072*t), kr(9216*t), qpr(9216*t), vpr(9216*t), gr(24*t), gpr(72*t), br(72*t);
        for (int i = 0; i < t; ++i) {
            for (int row = 0; row < 96; ++row) {
                const auto * src = data.data() + i*16896 + row*128;
                auto * dst = row < 24 ? qr.data()+i*3072+row*128 : kr.data()+i*9216+(row-24)*128;
                double sum = 1e-6;
                for (int j = 0; j < 128; ++j) sum += double(src[j])*src[j];
                for (int j = 0; j < 128; ++j) dst[j] = src[j]/std::sqrt(sum);
            }
            std::copy_n(qr.data()+i*3072, 3072, qpr.data()+i*9216+q_step*3072);
            for (int row = 0; row < 72; ++row) {
                const int pos = 72*i+row;
                std::copy_n(data.data()+16896*i+v_off+64*row, 64, vpr.data()+128*pos);
                br[pos] = 1.f/(1.f+std::exp(-be[pos]));
                if (row >= 24) continue;
                const int idx = 24*i+row;
                const float z = (mode == barrier ? -al[idx] : al[idx])+bias[row];
                float gate = (z > 20.f ? z : std::log1p(std::exp(z)))*mul[row];
                if (mode == clamped) gate = std::clamp(gate, -1.25f, 0.f);
                gpr[pos] = gr[idx] = gate;
            }
        }
        capture(k, kr); capture(b, br); capture(gp, gpr); capture(qp, qpr); capture(vp, vpr, true);
        if (mode == live_query) capture(q, qr);
        if (mode == live_decay) capture(decay, gr);
    }
    std::fprintf(stderr, "PASS %s t=%d layout=%d\n", ggml_backend_name(backend), t, int(mode));
    if (reps) {
        using clock = std::chrono::steady_clock;
        std::vector<double> samples;
        for (int batch = 0; batch < 6; ++batch) {
            const auto start = clock::now();
            for (int r = 0; r < reps; ++r) assert(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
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
    for (auto mode : { moved_value, middle_query, clamped, live_query, live_decay, barrier }) check(backend.get(), 3, mode);
    assert(std::fflush(stdout) == 0);
}
