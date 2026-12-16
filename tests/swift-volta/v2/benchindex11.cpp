#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static void bench(ggml_backend_t be, int rows, bool keep, FILE * f) {
    auto * c      = ggml_init({ 8ul << 20, nullptr, true });
    auto * g      = ggml_new_graph(c);
    auto * ring   = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 128, 2059);
    auto * ix     = ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * rows);
    auto * weight = ggml_new_tensor_1d(c, GGML_TYPE_F32, 128);
    auto * get    = ggml_get_rows(c, ring, ix);
    auto * x      = ggml_reshape_3d(c, get, 128, 4, rows);
    auto * a      = ggml_cont(c, ggml_view_2d(c, x, 128, rows, 2048, 0));
    for (int j = 1; j < 4; j++) {
        a = ggml_add(c, a, ggml_view_2d(c, x, 128, rows, 2048, j * 512));
    }
    auto * out = ggml_mul(c, ggml_rms_norm(c, ggml_scale(c, a, .25f), 1.e-6f), weight);
    ggml_set_output(out);
    if (keep) {
        ggml_set_output(get);
    }
    ggml_build_forward_expand(g, out);
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    std::mt19937               rnd(19);
    std::vector<float>         vals(128 * 2059), w(128), result(128 * rows);
    std::vector<unsigned char> packed(ggml_nbytes(ring));
    for (auto & v : vals) {
        v = float(int(rnd() % 8193) - 4096) * .001f;
    }
    std::fill_n(vals.begin(), 128, 0.f);
    assert(ggml_quantize_chunk(GGML_TYPE_Q8_0, vals.data(), packed.data(), 0, 2059, 128, nullptr) == packed.size());
    ggml_backend_tensor_set(ring, packed.data(), 0, packed.size());
    for (int step = 0; step < 64; step++) {
        std::vector<int32_t> ids(rows * 4);
        for (auto & id : ids) {
            id = step == 0 ? 0 : step == 1 ? 2058 : rnd() % 2059;
        }
        for (auto & v : w) {
            v = float(int(rnd() % 4097) - 2048) * .0007f;
        }
        ggml_backend_tensor_set(ix, ids.data(), 0, ggml_nbytes(ix));
        ggml_backend_tensor_set(weight, w.data(), 0, ggml_nbytes(weight));
        assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        for (auto p : result) {
            assert(std::isfinite(p));
        }
        assert(fwrite(result.data(), 4, result.size(), f) == result.size());
        if (keep) {
            std::vector<float> raw(ggml_nelements(get));
            ggml_backend_tensor_get(get, raw.data(), 0, ggml_nbytes(get));
            assert(fwrite(raw.data(), 4, raw.size(), f) == raw.size());
        }
    }
    std::vector<double> times;
    for (int i = 0; i < 7; i++) {
        auto t = std::chrono::steady_clock::now();
        for (int j = 0; j < 320; j++) {
            assert(ggml_backend_graph_compute_async(be, g) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(be);
        times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 320);
    }
    std::sort(times.begin(), times.end());
    printf("pool rows=%d keep=%d median %.3f us\n", rows, int(keep), times[3]);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    auto be = ggml_backend_cuda_init(0);
    assert(be);
    bench(be, 2, false, f);
    bench(be, 1, false, f);
    bench(be, 2, true, f);
    ggml_backend_free(be);
    fclose(f);
}
