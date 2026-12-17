#ifdef NDEBUG
#    undef NDEBUG
#endif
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
#include <cstring>
#include <random>
#include <vector>

using Floats = std::vector<float>;
static std::mt19937 rng(392478);

static Floats set_random(ggml_tensor * t, float lo, float hi) {
    assert(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
    Floats                                v(ggml_nelements(t));
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto & a : v) {
        a = d(rng);
    }
    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

static Floats read_f32(ggml_tensor * t) {
    assert(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
    Floats values(ggml_nelements(t));
    ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
    for (float a : values) {
        assert(std::isfinite(a));
    }
    return values;
}

static bool identical(const Floats & a, const Floats & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = std::fopen(argv[1], "wb");
    assert(f);
    auto *     ctx   = ggml_init({ 8ul << 20, nullptr, true });
    auto *     graph = ggml_new_graph(ctx);
    const auto type  = GGML_TYPE_F32;
    auto       leaf  = [&](const char * name, int n) {
        auto * t = ggml_new_tensor_2d(ctx, type, n, 1);
        ggml_set_name(t, name);
        return t;
    };
    auto * s0    = leaf("cache_s_l0", 524288);
    auto * pk0   = leaf("cache_spk_l0", 8192);
    auto * pv0   = leaf("cache_spv_l0", 16384);
    auto * gb0   = leaf("cache_spgb_l0", 256);
    auto * s     = ggml_reshape_4d(ctx, s0, 128, 128, 32, 1);
    auto * pk    = ggml_reshape_4d(ctx, pk0, 128, 16, 4, 1);
    auto * pv    = ggml_reshape_4d(ctx, pv0, 128, 32, 4, 1);
    auto * pgb   = ggml_reshape_4d(ctx, gb0, 1, 32, 8, 1);
    auto * n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    auto x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 4);
    auto ww     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2048, 12288);
    auto wa     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 2048, 64);
    auto wc     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8192);
    auto aa     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
    auto dt     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
    auto cache  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 7);
    auto ids    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
    auto gather = ggml_get_rows(ctx, cache, ids);
    auto mm     = ggml_mul_mat(ctx, ww, x);
    auto fresh  = ggml_view_2d(ctx, mm, 8192, 4, 4 * 12288, 0);
    auto cat    = ggml_concat(ctx, gather, fresh, 1);
    auto cp     = ggml_cpy(ctx, ggml_view_2d(ctx, cat, 8192, 7, 32768, 0), cache);
    ggml_build_forward_expand(graph, cp);
    auto conv = ggml_silu(ctx, ggml_ssm_conv(ctx, ggml_cont(ctx, ggml_transpose(ctx, cat)), wc));
    ggml_build_forward_expand(graph, conv);
    auto qk = [&](int key) {
        auto v      = ggml_view_4d(ctx, conv, 128, 16, 4, 1, 128 * 4, 8192 * 4, 8192 * 4 * 4, key * 2048 * 4);
        auto rms    = ggml_rms_norm(ctx, v, key ? 0.00015f : 1.e-6f / 128.f);
        auto scaled = ggml_scale(ctx, rms, key ? -0.035f : 1.f / std::sqrt(128.f));
        ggml_build_forward_expand(graph, scaled);
        return scaled;
    };
    auto q     = qk(0);
    auto k     = qk(1);
    auto m     = ggml_mul_mat(ctx, wa, x);
    auto beta  = ggml_view_3d(ctx, m, 1, 32, 4, 4, 256, 0);
    auto alpha = ggml_view_2d(ctx, m, 32, 4, 256, 128);
    ggml_build_forward_expand(graph, beta);
    ggml_build_forward_expand(graph, alpha);
    auto sb    = ggml_sigmoid(ctx, beta);
    auto gate0 = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), aa);
    ggml_build_forward_expand(graph, sb);
    ggml_build_forward_expand(graph, gate0);
    auto * g = ggml_reshape_4d(ctx, gate0, 1, 32, 4, 1);
    auto * b = ggml_reshape_4d(ctx, sb, 1, 32, 4, 1);
    auto * v = ggml_view_4d(ctx, conv, 128, 32, 4, 1, 512, 32768, 131072, 16384);
    ggml_set_name(q, "q_conv_predelta-0");
    ggml_set_name(k, "k_conv_predelta-0");
    ggml_set_name(v, "v_conv_predelta-0");
    ggml_set_name(s, "state_predelta-0");
    ggml_set_name(g, "gate-0");
    ggml_set_name(b, "beta_sigmoid-0");

    auto * gdn       = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, pk, pv, pgb, n_rep, true);
    auto * tail      = ggml_view_2d(ctx, gdn, 524288, 1, 2097152, 65536);
    auto * state_dst = ggml_view_2d(ctx, s0, 524288, 1, 2097152, 0);
    ggml_build_forward_expand(graph, ggml_cpy(ctx, tail, state_dst));

    // The destination reshapes share cache storage with the pending inputs.
    auto * ck    = ggml_reshape_4d(ctx, pk0, 128, 16, 4, 1);
    auto * cv    = ggml_reshape_4d(ctx, pv0, 128, 32, 4, 1);
    auto * cgb   = ggml_reshape_4d(ctx, gb0, 1, 32, 8, 1);
    auto   store = [&](ggml_tensor * x, ggml_tensor * c, int t0) {
        auto * from = ggml_view_4d(ctx, x, x->ne[0], x->ne[1], 4, 1, x->nb[1], x->nb[2], x->nb[3], 0);
        auto * to   = ggml_view_4d(ctx, c, x->ne[0], x->ne[1], 4, 1, c->nb[1], c->nb[2], c->nb[3], t0 * c->nb[2]);
        ggml_build_forward_expand(graph, ggml_cpy(ctx, from, to));
        return to;
    };
    auto * dstk = store(k, ck, 0);
    auto * dstv = store(v, cv, 0);
    auto * dstg = store(g, cgb, 0);
    auto * dstb = store(b, cgb, 4);
    auto * att  = ggml_view_4d(ctx, gdn, 128, 32, 4, 1, 512, 16384, 65536, 0);
    ggml_set_name(att, "attn_output-0");
    ggml_build_forward_expand(graph, att);

    // Check exactly nodes 89 through 108 of the Swift verifier graph.
    const int first = ggml_graph_n_nodes(graph) - 20;
    assert(first >= 0);
    const ggml_op ops[] = { GGML_OP_GATED_DELTA_NET,
                            GGML_OP_VIEW,
                            GGML_OP_VIEW,
                            GGML_OP_CPY,
                            GGML_OP_VIEW,
                            GGML_OP_RESHAPE,
                            GGML_OP_VIEW,
                            GGML_OP_CPY,
                            GGML_OP_VIEW,
                            GGML_OP_RESHAPE,
                            GGML_OP_VIEW,
                            GGML_OP_CPY,
                            GGML_OP_VIEW,
                            GGML_OP_RESHAPE,
                            GGML_OP_VIEW,
                            GGML_OP_CPY,
                            GGML_OP_VIEW,
                            GGML_OP_VIEW,
                            GGML_OP_CPY,
                            GGML_OP_VIEW };
    int           ng = 0, nt = 0;
    for (int i = 0; i < 20; ++i) {
        auto * node = ggml_graph_node(graph, first + i);
        assert(node->op == ops[i]);
        fprintf(stderr, "node %d flags %d\n", i, node->flags);
        for (auto * src : node->src) {
            ng += src == gdn;
            nt += src == tail;
        }
    }
    assert(ng == 2 && nt == 1 && ggml_graph_node(graph, first) == gdn);
    auto * xz   = mm;
    auto * w    = ggml_new_tensor_1d(ctx, type, 128);
    auto * z    = ggml_view_2d(ctx, xz, 4096, 4, 49152, 32768);
    auto * gate = ggml_view_4d(ctx, z, 128, 32, 4, 1, 512, 49152, 196608, 0);
    auto * norm = ggml_mul(ctx, ggml_rms_norm(ctx, att, 1e-5f), w);
    ggml_build_forward_expand(graph, norm);
    auto * dst = ggml_mul(ctx, norm, ggml_sigmoid(ctx, gate));
    ggml_build_forward_expand(graph, dst);
    auto * be = ggml_backend_cuda_init(0);
    assert(be);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    assert(buf);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(buf, 0x24);
    dst->data        = conv->data;
    auto half_random = [&](ggml_tensor * t) {
        std::vector<float> z(ggml_nelements(t));
        for (auto & v : z) {
            v = .06f * (int(rng() % 4097) - 2048) / 2048.f;
        }
        std::vector<ggml_fp16_t> h(z.size());
        ggml_fp32_to_fp16_row(z.data(), h.data(), h.size());
        ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
    };
    half_random(ww);
    half_random(wa);
    set_random(wc, -.74f, .74f);
    set_random(aa, -1.1f, -.2f);
    set_random(dt, -1.f, 1.f);
    set_random(cache, -1.f, 1.f);
    assert(s->data == state_dst->data && pk->data == dstk->data && pv->data == dstv->data);
    assert(pgb->data == dstg->data && static_cast<char *>(pgb->data) + 512 == dstb->data);

    // Five independent initial states and five chained verifications.
    // The binary is a sequence of F32 arrays (attention, state, K, V, gate, beta).
    for (int step = 0; step < 10; ++step) {
        const int32_t n = step < 5 ? step : (step * 3 + 2) % 5;
        if (step < 5) {
            set_random(s0, -.18f, .18f);
            set_random(pk0, -.12f, .12f);
            set_random(pv0, -.7f, .7f);
            set_random(gb0, -.5f, .5f);
        }
        set_random(w, -.91f, .93f);
        set_random(x, -1.f, 1.f);
        const int rows[] = { n, n + 1, n + 2 };
        ggml_backend_tensor_set(ids, rows, 0, 12);
        const auto init = read_f32(s0);
        ggml_backend_tensor_set(n_rep, &n, 0, sizeof n);
        assert(ggml_backend_graph_compute(be, graph) == GGML_STATUS_SUCCESS);
        const auto output = read_f32(dst);
        const auto attn = read_f32(att), state = read_f32(state_dst), k1 = read_f32(dstk);
        const auto v1 = read_f32(dstv), g1 = read_f32(dstg), b1 = read_f32(dstb);
        assert(identical(state, init) == (n == 0));
        const auto q1 = read_f32(q), cache1 = read_f32(cache);
        for (const auto * data : { &q1, &cache1, &output, &attn, &state, &k1, &v1, &g1, &b1 }) {
            assert(std::fwrite(data->data(), sizeof(float), data->size(), f) == data->size());
        }
    }
    assert(std::fclose(f) == 0);
    for (int32_t n = 0; n <= 4; ++n) {
        ggml_backend_tensor_set(n_rep, &n, 0, sizeof n);
        std::vector<double> times;
        for (int i = 0; i < 11; ++i) {
            const auto start = std::chrono::steady_clock::now();
            for (int j = 0; j < 90; ++j) {
                assert(ggml_backend_graph_compute_async(be, graph) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(be);
            times.push_back(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 90);
        }
        std::sort(times.begin(), times.end());
        std::printf("GDN + 5 writes n_rep=%d median %.2f us\n", n, times[5]);
    }
    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
}
