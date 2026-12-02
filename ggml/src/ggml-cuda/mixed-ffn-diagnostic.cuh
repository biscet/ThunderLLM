// Diagnostic build only. Requires direct graph evaluation for the capture and CUDA events.
#include "unary.cuh"
#include <map>
#include <string>
#include <cmath>
#include <cstring>

struct mixed_ffn_hits {
    std::map<std::string, size_t> layers;
    ~mixed_ffn_hits() {
        for (const auto & item : layers)
            std::fprintf(stderr, "MIXED_HITS\t%s\t%zu\n", item.first.c_str(), item.second);
    }
};

static void mixed_ffn_diagnostic(ggml_backend_cuda_context & ctx, const ggml_tensor * gate,
        const ggml_tensor * up, const ggml_tensor * x, ggml_tensor * dst, half * converted) {
    static mixed_ffn_hits hits;
    if (++hits.layers[gate->name] != 1) return;
    GGML_ASSERT(std::getenv("THUNDER_PROFILE_EVENTS") != nullptr);
    const int k = x->ne[0], n = dst->ne[0];
    const auto stream = ctx.stream();
    std::vector<float> activation(k), baseline(n), candidate(n);
    CUDA_CHECK(cudaMemcpyAsync(activation.data(), x->data, k*sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::string path = std::string("raw/activations/") + gate->name + ".f32";
    FILE * captured = std::fopen(path.c_str(), "wb");
    GGML_ASSERT(captured && std::fwrite(activation.data(), sizeof(float), k, captured) == (size_t)k);
    GGML_ASSERT(std::fclose(captured) == 0);
    ggml_cuda_pool_alloc<float> gate_out(ctx.pool(), n), up_out(ctx.pool(), n), result(ctx.pool(), n);
    auto g = *dst->src[0], u = *dst->src[1], y = *dst;
    g.data = gate_out.get(); u.data = up_out.get(); y.data = result.get();
    y.src[0] = &g; y.src[1] = &u;
    const auto convert = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
    auto launch = [&](int mode) {
        if (mode >= 0) {
            convert(x->data, converted, k, stream);
            switch (mode) {
                case 0: mixed_dispatch_schedule<0,0>(gate,up,converted,result.get(),stream); break;
                case 1: mixed_dispatch_schedule<1,1>(gate,up,converted,result.get(),stream); break;
                case 2: mixed_dispatch_schedule<2,2>(gate,up,converted,result.get(),stream); break;
                default: GGML_ABORT("unknown mixed FFN schedule");
            }
        } else {
            GGML_ASSERT(ggml_cuda_q4k_skinny_mul_mat(ctx, gate, x, &g));
            GGML_ASSERT(ggml_cuda_q4k_skinny_mul_mat(ctx, up, x, &u));
            ggml_cuda_op_swiglu(ctx, &y);
        }
    };
    auto copy = [&](std::vector<float> & host) {
        CUDA_CHECK(cudaMemcpyAsync(host.data(), result.get(), n*sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    };
    launch(-1); copy(baseline);
    for (int mode = 0; mode < 3; ++mode) {
    launch(mode); copy(candidate);
    int different = 0, nonfinite = 0;
    float max_abs = 0;
    for (int i = 0; i < n; ++i) {
        different += std::memcmp(&baseline[i], &candidate[i], sizeof(float)) != 0;
        nonfinite += !std::isfinite(baseline[i]) || !std::isfinite(candidate[i]);
        max_abs = std::max(max_abs, std::abs(baseline[i] - candidate[i]));
    }
    std::fprintf(stderr, "MIXED_CHECK\t%s\t%s\t%d\t%d\t%d\t%d\t%.9g\n",
                 gate->name, up->name, mode, n, different, nonfinite, max_abs);
    }
    cudaEvent_t start, end;
    CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&end));
    constexpr int reps = 8;
    for (int sample = 0; sample < 4; ++sample) {
        for (int order = 0; order < 4; ++order) {
            const int fused = (sample + order) % 4 - 1;
            launch(fused); launch(fused);
            CUDA_CHECK(cudaEventRecord(start, stream));
            for (int r = 0; r < reps; ++r) launch(fused);
            CUDA_CHECK(cudaEventRecord(end, stream));
            CUDA_CHECK(cudaEventSynchronize(end));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
            std::fprintf(stderr, "MIXED_TIME\t%s\t%d\t%d\t%d\t%.9g\n",
                         gate->name, sample, int(fused), reps, ms/reps);
        }
    }
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(end));
}
