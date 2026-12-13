// Synthetic CUDA graph probes. Each invocation tests one independent runtime toggle.
// CPU prepares synthetic inputs only. All graph computation runs on CUDA0.
#include "ggml-alloc.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static std::mt19937 rng(1731);

static void fill(ggml_tensor * t) {
    // Limit setup cost by tiling a small quantized sample across the expert bank.
    const int64_t columns = t->ne[0];
    const int64_t rows = t->ne[2] == 256 && columns == 512 ? 4096 : ggml_nrows(t);
    std::vector<float> sample(rows*columns);
    for (float & v : sample) {
        v = (int(rng() % 4096) - 2048) / 4096.0f;
    }
    const size_t bytes = rows*ggml_row_size(t->type, columns);
    std::vector<uint8_t> data(bytes);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(data.data(), sample.data(), bytes);
    } else {
        GGML_ASSERT(ggml_quantize_chunk(t->type, sample.data(), data.data(), 0, rows, columns, nullptr) == bytes);
    }
    GGML_ASSERT(ggml_nbytes(t) % bytes == 0);
    for (size_t pos = 0; pos < ggml_nbytes(t); pos += bytes) {
        ggml_backend_tensor_set(t, data.data(), pos, bytes);
    }
}

static void probe(ggml_backend_t gpu, ggml_cgraph * graph, ggml_tensor * dst, const std::string & label,
                  std::ofstream & out, int repeats) {
    auto launch = [&] {
        GGML_ASSERT(ggml_backend_graph_compute_async(gpu, graph) == GGML_STATUS_SUCCESS);
    };
    for (int i = 0; i < 6; ++i) {
        launch();
    }
    ggml_backend_synchronize(gpu);
    std::vector<double> times;
    for (int sample = 0; sample < 11; ++sample) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) {
            launch();
        }
        ggml_backend_synchronize(gpu);
        times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count()/repeats);
    }
    std::sort(times.begin(), times.end());
    std::vector<float> values(ggml_nelements(dst));
    ggml_backend_tensor_get(dst, values.data(), 0, ggml_nbytes(dst));
    double norm = 0;
    for (float v : values) {
        GGML_ASSERT(std::isfinite(v));
        norm += v*v;
    }
    GGML_ASSERT(norm > 0);
    out.write(reinterpret_cast<const char *>(values.data()), ggml_nbytes(dst));
    GGML_ASSERT(out.good());
    std::printf("%s outputs=%zu median_us=%.3f min_us=%.3f max_us=%.3f\n", label.c_str(), values.size(), times[5], times.front(), times.back());
}

static void moe(ggml_backend_t gpu, ggml_type wt, ggml_type activation, int tokens, std::ofstream & out) {
    constexpr int k = 512, m = 2048, slots = 8, experts = 256;
    ggml_context * ctx = ggml_init({8 << 20, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    auto * bank = ggml_new_tensor_3d(ctx, wt, k, m, experts);
    auto * x = ggml_new_tensor_3d(ctx, activation, k, slots, tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, slots, tokens);
    auto * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, slots, tokens);
    auto * down = ggml_mul_mat_id(ctx, bank, x, ids);
    auto * weighted = ggml_mul(ctx, down, weights);
    ggml_build_forward_expand(graph, weighted);
    ggml_tensor * views[slots];
    for (int i = 0; i < slots; ++i) {
        views[i] = ggml_view_2d(ctx, weighted, m, tokens, weighted->nb[2], i*weighted->nb[1]);
        ggml_build_forward_expand(graph, views[i]);
    }
    auto * y = views[0];
    for (int i = 1; i < slots; ++i) {
        y = ggml_add(ctx, y, views[i]);
        ggml_build_forward_expand(graph, y);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buf && ggml_backend_supports_op(gpu, down));
    fill(bank);
    fill(x);
    fill(weights);
    std::vector<int32_t> select(slots*tokens);
    for (int i = 0; i < slots*tokens; ++i) {
        select[i] = (i*37 + 13) % experts;
    }
    if (tokens == 2) {
        select[0] = -1;
        select[3] = select[4];
    }
    ggml_backend_tensor_set(ids, select.data(), 0, ggml_nbytes(ids));
    const std::string label = std::string("moe/") + ggml_type_name(wt) + "/" + ggml_type_name(activation) + "/" + std::to_string(tokens);
    probe(gpu, graph, y, label, out, 100);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void qsa(ggml_backend_t gpu, int tokens, std::ofstream & out) {
    constexpr int n_kv = 8192, selected = 2051;
    auto * ctx = ggml_init({8 << 20, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 16, tokens);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 256, 2, n_kv);
    auto * v = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 256, 2, n_kv);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, selected, tokens);
    auto * y = ggml_qsa_attn(ctx, q, k, v, ids, 1.0f/16);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    GGML_ASSERT(buf && ggml_backend_supports_op(gpu, y));
    fill(q);
    fill(k);
    fill(v);
    std::vector<int32_t> cells(selected*tokens, -1);
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < selected - t % 41; ++c) {
            cells[t*selected + c] = (c*17 + t*31) % n_kv;
        }
    }
    ggml_backend_tensor_set(ids, cells.data(), 0, ggml_nbytes(ids));
    probe(gpu, graph, y, "qsa/" + std::to_string(tokens), out, 4);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc != 3 || (std::strcmp(argv[1], "moe") && std::strcmp(argv[1], "qsa"))) {
        std::fprintf(stderr, "usage: probe {moe|qsa} outputs.bin\n");
        return 2;
    }
    std::ofstream out(argv[2], std::ios::binary);
    GGML_ASSERT(out.good());
    auto gpu = ggml_backend_cuda_init(0);
    GGML_ASSERT(gpu);
    if (!std::strcmp(argv[1], "moe")) {
        for (auto wt : {GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
            for (auto act : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                for (int tokens : {1, 2, 3, 4}) {
                    moe(gpu, wt, act, tokens, out);
                }
            }
        }
    } else {
        for (int tokens : {17, 128, 512}) {
            qsa(gpu, tokens, out);
        }
    }
    ggml_backend_free(gpu);
    out.close();
    return out.good() ? 0 : 1;
}
