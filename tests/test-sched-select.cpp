#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

int main() {
    ggml_backend_load_all();
    auto gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    auto cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!gpu_dev || !cpu_dev) {
        std::puts("SKIP: CPU and GPU required");
        return 77;
    }
    ggml_backend_t backends[] = {ggml_backend_dev_init(gpu_dev, nullptr), ggml_backend_dev_init(cpu_dev, nullptr)};
    check(backends[0] && backends[1], "backend initialization");
    int n_cases = 0;
    for (int stages : {1, 3}) {
        auto sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, true, false);
        ggml_backend_sched_set_n_stages(sched, stages);
        // Reuse graph metadata addresses, exercising capture/cache invalidation as flags change.
        std::vector<unsigned char> metadata(ggml_graph_overhead() + 64 * ggml_tensor_overhead());
        for (int iteration = 0; iteration < 8; ++iteration) {
            ggml_backend_sched_reset(sched);
            ggml_init_params params{metadata.size(), metadata.data(), true};
            auto ctx = ggml_init(params);
            auto a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
            auto b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
            ggml_set_input(a);
            ggml_set_input(b);
            ggml_tensor * branches[] = {ggml_scale(ctx, a, 2.0f), ggml_scale(ctx, b, 3.0f)};
            auto gf = ggml_new_graph_custom(ctx, 128, false);
            int selected = iteration % 2;
            auto chosen = ggml_build_forward_select(gf, branches, 2, selected);
            auto out = ggml_scale(ctx, chosen, 1.0f);
            ggml_set_output(out);
            ggml_build_forward_expand(gf, out);
            check(!(branches[1-selected]->flags & GGML_TENSOR_FLAG_COMPUTE), "inactive branch flags");
            ggml_backend_sched_set_tensor_backend(sched, a, backends[1]);
            ggml_backend_sched_set_tensor_backend(sched, b, backends[1]);
            for (auto branch : branches) ggml_backend_sched_set_tensor_backend(sched, branch, backends[0]);
            ggml_backend_sched_set_tensor_backend(sched, out, backends[1]);
            if (stages > 1) {
                check(ggml_backend_sched_pipeline_begin(sched, gf, iteration), "pipeline begin");
            } else {
                check(ggml_backend_sched_alloc_graph(sched, gf), "graph allocation");
            }
            float input[32];
            for (int i = 0; i < 32; ++i) input[i] = float(iteration * 32 + i);
            ggml_backend_tensor_set(selected ? b : a, input, 0, sizeof(input));
            if (stages > 1) {
                check(ggml_backend_sched_pipeline_submit(sched, iteration) == GGML_STATUS_SUCCESS, "pipeline submit");
                ggml_backend_sched_pipeline_wait(sched, iteration);
            } else {
                check(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "graph compute");
            }
            float result[32];
            ggml_backend_tensor_get(out, result, 0, sizeof(result));
            for (int i = 0; i < 32; ++i) check(result[i] == input[i] * float(selected + 2), "selected branch output");
            ++n_cases;
            ggml_free(ctx);
        }
        ggml_backend_sched_synchronize(sched);
        ggml_backend_sched_free(sched);
    }
    for (auto backend : backends) ggml_backend_free(backend);
    std::printf("%d scheduler branch-selection cases passed\n", n_cases);
}
