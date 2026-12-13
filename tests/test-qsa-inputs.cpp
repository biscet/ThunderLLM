// Compare the Qwen4 decode inputs byte for byte without loading model weights.
#include "llama-qsa.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

struct fixture {
    ggml_context_ptr ctx{ggml_init({1u << 20, nullptr, true})};
    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), 64, false);
    ggml_backend_sched_ptr sched;
    std::mt19937 rng{31};

    fixture(ggml_backend_t cpu, ggml_backend_t gpu) {
        ggml_backend_t backends[] = {gpu, cpu};
        sched.reset(ggml_backend_sched_new(gpu ? backends : backends + 1, nullptr, gpu ? 2 : 1, 64, false, true));
    }

    ggml_tensor * input(ggml_type type, int64_t x, int64_t y = 1, int64_t z = 1) {
        auto * t = ggml_new_tensor_3d(ctx.get(), type, x, y, z);
        ggml_set_input(t);
        ggml_build_forward_expand(graph, t);
        return t;
    }

    void output(ggml_tensor * t) {
        if (t->view_src) {
            ggml_set_output(t->view_src);
        }
        ggml_set_output(t);
        ggml_build_forward_expand(graph, t);
    }

    void run() {
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
    }
};

static void compare(ggml_tensor * actual, ggml_tensor * expected) {
    GGML_ASSERT(ggml_are_same_shape(actual, expected));
    std::vector<int32_t> data(ggml_nelements(actual));
    ggml_backend_tensor_get(actual, data.data(), 0, ggml_nbytes(actual));
    GGML_ASSERT(memcmp(data.data(), expected->data, ggml_nbytes(actual)) == 0);
}

static void test_linear(ggml_backend_t cpu, ggml_backend_t gpu, int width, int length, int suffix) {
    fixture f(cpu, gpu);
    const int n = length / width;
    auto * cells = f.input(GGML_TYPE_I32, n + suffix);
    auto * idxs  = f.input(GGML_TYPE_I32, width, n + suffix);
    const auto fallback = llama_qsa_linear_inputs(f.ctx.get(), cells, idxs, 0);
    GGML_ASSERT(fallback.first == cells && fallback.second == idxs);

    auto [slots, members] = llama_qsa_linear_inputs(f.ctx.get(), cells, idxs, n);
    f.output(slots);
    f.output(members);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(f.sched.get(), f.graph));
    if (gpu) {
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(f.sched.get(), slots) == gpu);
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(f.sched.get(), members->view_src) == gpu);
    }
    auto * c = (int32_t *) cells->data;
    auto * m = (int32_t *) idxs->data;
    std::iota(c, c + n, 0);
    std::iota(m, m + length, 0);
    for (int used : {0, suffix - 1, suffix / 2, 0}) {
        for (int i = n; i < n + suffix; ++i) {
            const bool pad = i >= n + used;
            c[i] = pad ? n + suffix : (int32_t) (f.rng() % n);
            for (int j = 0; j < width; ++j) {
                m[i*width + j] = pad ? -1 : (int32_t) (f.rng() % length);
            }
        }
        f.run();
        compare(slots, cells);
        compare(members, idxs);
    }
}

static void test_all(ggml_backend_t cpu, ggml_backend_t gpu, ggml_type type, int width, int pools, int tokens) {
    fixture f(cpu, gpu);
    const int top = std::min(pools, 2048 / width);
    auto * q      = f.input(GGML_TYPE_F32, 128, 4, tokens);
    auto * k      = f.input(type, 128, 1, pools);
    auto * slots  = f.input(GGML_TYPE_I32, pools);
    auto * idxs   = f.input(GGML_TYPE_I32, width, pools);
    auto * tails  = f.input(GGML_TYPE_I32, width - 1, tokens);
    auto * ranges = f.input(GGML_TYPE_I32, 2, tokens);
    auto * ids    = f.input(GGML_TYPE_I32, top*width + width - 1, tokens);
    auto * ref    = ggml_qsa_select(f.ctx.get(), q, k, slots, idxs, tails, ranges, 1.0f/std::sqrt(128.0f), top, -1);
    f.output(ref);
    if (gpu) {
        ggml_backend_sched_set_tensor_backend(f.sched.get(), ref, gpu);
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(f.sched.get(), f.graph));
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(f.sched.get(), ref) == (gpu ? gpu : cpu));

    std::vector<float> raw(ggml_nelements(k));
    std::uniform_real_distribution<float> val(-0.15f, 0.15f);
    auto * p = (int32_t *) slots->data;
    auto * m = (int32_t *) idxs->data;
    std::iota(p, p + pools, 0);
    std::iota(m, m + (pools - 1)*width, 0);
    std::fill(m + (pools - 1)*width, m + pools*width, -1);
    for (int round = 0; round < 24; ++round) {
        std::generate(raw.begin(), raw.end(), [&] { return round % 4 ? val(f.rng) : 0.0f; });
        if (type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(k, raw.data(), 0, ggml_nbytes(k));
        } else {
            GGML_ASSERT(ggml_quantize_chunk(type, raw.data(), k->data, 0, pools, 128, nullptr) == ggml_nbytes(k));
        }
        std::generate_n((float *) q->data, ggml_nelements(q), [&] { return val(f.rng); });
        std::shuffle(p, p + pools - 1, f.rng);
        std::shuffle(m, m + (pools - 1)*width, f.rng);
        for (int i = 0; i < tokens; ++i) {
            auto * r = (int32_t *) ranges->data + 2*i;
            r[0] = round < 4 ? 0 : (int) (f.rng() % pools);
            r[1] = round < 4 ? (round == 0 ? 0 : pools - 1) : r[0] + (int) (f.rng() % (pools - r[0]));
            auto * t = (int32_t *) tails->data + (width - 1)*i;
            const int len = (round + i) % width;
            for (int j = 0; j < width - 1; ++j) {
                t[j] = j < len ? pools*width + len - 1 - j : -1;
            }
            if (round > 10) {
                std::shuffle(t, t + width - 1, f.rng);
            }
        }
        std::fill_n((int32_t *) ids->data, ggml_nelements(ids), -1234);
        llama_qsa_select_all(ranges, idxs, tails, ids);
        f.run();
        compare(ref, ids);
    }
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_ptr gpu;
    GGML_ASSERT(cpu);
    if (argc == 2 && strcmp(argv[1], "--cuda") == 0) {
        gpu.reset(ggml_backend_init_by_name("CUDA0", nullptr));
        GGML_ASSERT(gpu);
    }
    for (int width : {2, 4, 8, 16}) {
        for (int length : {16384, 131072, 262144, 524288}) {
            for (int suffix : {1, 257, 1024, 2057}) {
                test_linear(cpu.get(), gpu.get(), width, length, suffix);
            }
        }
    }
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_Q8_0}) {
        for (int width : {2, 4, 8}) {
            const int budget = 2048 / width;
            for (int pools : {1, 2, 17, 127, budget, budget + 1}) {
                for (int tokens = 1; tokens <= 4; ++tokens) {
                    test_all(cpu.get(), gpu.get(), type, width, pools, tokens);
                }
            }
        }
    }
    std::printf("%s: QSA pool inputs and selected IDs match\n", ggml_backend_name(gpu ? gpu.get() : cpu.get()));
}
