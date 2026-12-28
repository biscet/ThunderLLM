// Compare stdout from THUNDER_NEMO_ROUTER=0 and =1 in separate processes on
// the same GPU. Check stderr for "parallel 512-expert sigmoid router" in =1.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

static void check(ggml_backend_t backend, int n) {
    constexpr int experts = 512, k = 10;
    constexpr float floor_sum = 6.103515625e-5f, scale = 3.16f;
    ggml_context_ptr ctx(ggml_init({4u << 20, nullptr, true}));
    assert(ctx);
    auto * c = ctx.get();
    auto * graph = ggml_new_graph(c);
    auto * logits = ggml_new_tensor_2d(c, GGML_TYPE_F32, experts, n);
    auto * bias = ggml_new_tensor_1d(c, GGML_TYPE_F32, experts);

    // Nano selects experts with the bias, then gathers unbiased probabilities.
    auto * probs = ggml_sigmoid(c, logits);
    auto * ids = ggml_argsort_top_k(c, ggml_add(c, probs, bias), k);
    auto * gathered = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, experts, n), ids);
    auto * raw = ggml_reshape_2d(c, gathered, k, n);
    auto * sum = ggml_clamp(c, ggml_sum_rows(c, raw), floor_sum, INFINITY);
    auto * weights = ggml_scale(c, ggml_reshape_3d(c, ggml_div(c, raw, sum), 1, k, n), scale);
    ggml_build_forward_expand(graph, weights);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));
    assert(buf && ids->nb[1] == experts*sizeof(int32_t));
    const bool cpu = ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
    std::mt19937 rng(1704);
    std::vector<float> x(n*experts), b(experts), out(k*n);
    std::vector<int32_t> got(k*n), order(experts);
    std::vector<float> p(experts), score(experts);

    for (int rep = 0; rep < 8; ++rep) {
        for (int i = 0; i < experts; ++i) {
            b[i] = (int(rng()%2049) - 1024)/4096.f;
            if (rep == 1 || rep == 2 || rep == 3) b[i] = 0.f;
            if (rep == 4 || rep == 5) b[i] = (i%37)/64.f;
            for (int r = 0; r < n; ++r) {
                float v = (int(rng()%65537) - 32768)/8192.f;
                switch (rep) {
                    case 1: v = float(r - 1); break; // all scores tie
                    case 2: v = (i%32 == 31-r || i%32 == r) ? 2.f : -2.f; break;
                    case 3: v = i%32 == 31-r ? (i/32)/8.f : -3.f; break; // one lane owns all ten
                    case 4: v = -20.f + r; break; // sum below clamp
                    case 5: v = (i+r)%3 ? 32.f : -32.f; break;
                }
                x[r*experts+i] = v;
            }
        }
        ggml_backend_tensor_set(logits, x.data(), 0, ggml_nbytes(logits));
        ggml_backend_tensor_set(bias, b.data(), 0, ggml_nbytes(bias));
        ggml_backend_tensor_memset(ids->src[0], 0xff, 0, ggml_nbytes(ids->src[0]));
        ggml_backend_tensor_memset(weights, 0xff, 0, ggml_nbytes(weights));
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(weights, out.data(), 0, ggml_nbytes(weights));
        for (int r = 0; r < n; ++r) {
            // The IDs are a strided view of argsort. Its unused tail is undefined.
            ggml_backend_tensor_get(ids->src[0], got.data()+r*k, r*ids->nb[1], k*sizeof(int32_t));
            for (int i = 0; i < experts; ++i) {
                p[i] = 1.f/(1.f + std::exp(-x[r*experts+i]));
                score[i] = p[i] + b[i];
            }
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin()+k, order.end(), [&](int a, int b_id) {
                return score[a] == score[b_id] ? a < b_id : score[a] > score[b_id];
            });
            bool seen[experts] = {};
            float total = 0.f;
            for (int j = 0; j < k; ++j) {
                const int id = got[r*k+j];
                assert(id >= 0 && id < experts && !seen[id]);
                seen[id] = true;
                // CPU ggml uses unstable std::sort. CUDA must prefer lower IDs.
                assert(id == order[j] || (cpu && score[id] == score[order[j]]));
                total += p[id];
            }
            for (int j = 0; j < k; ++j) {
                const float ref = scale*p[got[r*k+j]]/std::max(total, floor_sum);
                assert(std::isfinite(out[r*k+j]) && std::abs(out[r*k+j]-ref) < 2e-6f);
            }
        }
        assert(std::fwrite(got.data(), sizeof(int32_t), got.size(), stdout) == got.size());
        assert(std::fwrite(out.data(), sizeof(float), out.size(), stdout) == out.size());
    }
    std::fprintf(stderr, "%s t=%d, 512 experts, biased sigmoid top-10 IDs and normalized weights checked\n",
                 ggml_backend_name(backend), n);
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    ggml_backend_ptr backend(ggml_backend_init_by_name(argv[1], nullptr));
    assert(backend);
    for (int n : { 1, 2, 3, 4 }) check(backend.get(), n);
    assert(std::fflush(stdout) == 0);
}
