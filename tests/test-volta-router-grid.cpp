// Exercise the scheduler and compare the complete F32 logits in both router grid modes.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static void fill(ggml_tensor * t, std::mt19937 & rng, bool sparse) {
    std::vector<float> data(ggml_nelements(t));
    for (size_t i = 0; i < data.size(); ++i) {
        float v = (int(rng() % 8192) - 4096) * 0.00031f;
        data[i] = sparse && (i / 32) % 7 == 0 ? 0.0f : v;
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static void test(ggml_backend_t gpu, ggml_backend_t cpu, int tokens, FILE * raw) {
    std::mt19937 rng(13 + tokens);
    auto ctx = ggml_init({1u << 20, nullptr, true});
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, tokens);
    auto r = ggml_set_name(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 256), "blk.0.ffn_gate_inp.weight");
    auto g = ggml_set_name(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2048), "blk.0.ffn_gate_inp_shexp.weight");
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buf);
    fill(r, rng, false);
    fill(g, rng, false);

    // Preserve the shared gate after the router and its softmax, as in the model.
    auto graph = ggml_new_graph_custom(ctx, 64, false);
    auto input = ggml_scale(ctx, x, 0.75f);
    auto router = ggml_mul_mat(ctx, r, input);
    auto probabilities = ggml_soft_max(ctx, router);
    auto shared = ggml_mul_mat(ctx, g, input);
    ggml_set_output(router);
    ggml_set_output(probabilities);
    ggml_set_output(shared);
    ggml_build_forward_expand(graph, probabilities);
    ggml_build_forward_expand(graph, shared);

    ggml_backend_t backends[] = {gpu, cpu};
    auto sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, true);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
    for (int round = 0; round < 12; ++round) {
        fill(x, rng, round % 2 == 0);
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
        for (auto t : {router, probabilities, shared}) {
            std::vector<float> data(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            for (float v : data) {
                GGML_ASSERT(std::isfinite(v));
            }
            GGML_ASSERT(fwrite(data.data(), sizeof(float), data.size(), raw) == data.size());
        }
    }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 2;
    }
    auto raw = fopen(argv[1], "wb");
    GGML_ASSERT(raw);
    ggml_backend_load_all();
    auto gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(gpu && cpu);
    for (int n = 1; n <= 4; ++n) {
        test(gpu, cpu, n, raw);
    }
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return fclose(raw);
}
