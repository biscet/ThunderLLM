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
#include <random>
#include <vector>

// Dump every Q6_K grouped down output. Compare the dumps from v13 and v14.
static std::mt19937 rnd(170959);

static void run(ggml_backend_t be, FILE * file, int nt, int hot) {
    auto * c   = ggml_init({ 8ul << 20, nullptr, true });
    auto * g   = ggml_new_graph(c);
    auto * b   = ggml_new_tensor_3d(c, GGML_TYPE_Q6_K, 512, 2048, 256);
    auto * x   = ggml_new_tensor_3d(c, GGML_TYPE_F32, 512, 8, nt);
    auto * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 8, nt);
    auto * out = ggml_mul_mat_id(c, b, x, ids);
    ggml_set_output(out);
    ggml_build_forward_expand(g, out);
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    std::vector<float>   fp(512 * 2048);
    std::vector<uint8_t> data(ggml_nbytes(b) / 256);
    for (size_t j = 0; j < fp.size(); ++j) {
        const float sc = (j / 256) % 7 == 0 ? 1.f : (j / 256) % 23 == 0 ? 0.f : .021f;
        fp[j]          = std::uniform_real_distribution<float>(-sc, sc)(rnd);
    }
    assert(ggml_quantize_chunk(GGML_TYPE_Q6_K, fp.data(), data.data(), 0, 2048, 512, nullptr) == data.size());
    for (int i = 0; i < 256; ++i) {
        std::rotate(data.begin(), data.begin() + ggml_row_size(GGML_TYPE_Q6_K, 512), data.end());
        ggml_backend_tensor_set(b, data.data(), i * data.size(), data.size());
    }
    std::vector<float> a(ggml_nelements(x)), y(ggml_nelements(out));
    for (size_t j = 0; j < a.size(); ++j) {
        const float sc = (j / 32) % 13 == 0 ? 0.f : (j / 32) % 7 == 0 ? 3.125f : (j / 32) % 9 == 0 ? .0003f : .03f;
        a[j]           = std::uniform_real_distribution<float>(-sc, sc)(rnd);
    }
    ggml_backend_tensor_set(x, a.data(), 0, ggml_nbytes(x));
    std::vector<int32_t> routes(8 * nt);
    for (int i = 0; i < nt; ++i) {
        int32_t * r = routes.data() + 8 * i;
        for (int j = 0; j < 8; ++j) {
            int32_t id = j;
            if (j >= hot) {
                do {
                    id = rnd() % 256;
                } while (std::find(r, r + j, id) != r + j);
            }
            r[j] = id;
        }
        std::shuffle(r, r + 8, rnd);
    }
    ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
    assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
    for (float v : y) {
        assert(std::isfinite(v));
    }
    assert(fwrite(y.data(), sizeof(float), y.size(), file) == y.size());
    std::vector<double> times;
    for (int j = 0; j < 7; ++j) {
        auto t = std::chrono::steady_clock::now();
        assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(be);
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
    std::sort(times.begin(), times.end());
    printf("Q6_K nt=%d hot=%d median %.3f ms\n", nt, hot, times[3]);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    auto be = ggml_backend_cuda_init(0);
    assert(be);
    for (int nt : { 32, 64, 96, 128, 160, 192, 214, 242, 256, 257, 304, 337, 384, 420, 511 }) {
        run(be, f, nt, 0);
    }
    ggml_backend_free(be);
    assert(fclose(f) == 0);
}
