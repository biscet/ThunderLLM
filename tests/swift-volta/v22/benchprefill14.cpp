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

// Verify the exact QSA selections (both pool-only and cell rows). Build once,
// run with each library, then cmp the binary output files.
constexpr int       nkeys = 8192;
constexpr int       top   = 512;
static std::mt19937 rnd(170958);

static void run(ggml_backend_t be, FILE * file, int nt, int np, bool only, const std::vector<uint8_t> & packed) {
    auto * c       = ggml_init({ 8ul << 20, nullptr, true });
    auto * g       = ggml_new_graph(c);
    auto * q       = ggml_new_tensor_3d(c, GGML_TYPE_F32, 128, 4, nt);
    auto * k       = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, 128, 1, nkeys);
    auto * cells   = ggml_new_tensor_1d(c, GGML_TYPE_I32, np);
    auto * ranges  = ggml_new_tensor_2d(c, GGML_TYPE_I32, 2, nt);
    auto * members = ggml_new_tensor_2d(c, GGML_TYPE_I32, 4, np);
    auto * tail    = ggml_new_tensor_2d(c, GGML_TYPE_I32, 3, nt);
    auto * out     = only ? ggml_qsa_select_pool(c, q, k, cells, ranges, 1.f / sqrtf(128.f), top, -1) :
                            ggml_qsa_select(c, q, k, cells, members, tail, ranges, 1.f / sqrtf(128.f), top, -1);
    ggml_set_output(out);
    ggml_build_forward_expand(g, out);
    auto buf = ggml_backend_alloc_ctx_tensors(c, be);
    assert(buf);
    assert(ggml_nbytes(k) == packed.size());
    ggml_backend_tensor_set(k, packed.data(), 0, packed.size());
    std::vector<int32_t> idx(np), p(4 * np), t(3 * nt, -1), range(2 * nt), y(ggml_nelements(out));
    std::vector<float>   x(ggml_nelements(q));
    for (auto & v : idx) {
        v = rnd() % nkeys;
    }
    for (int i = 0; i < 4 * np; ++i) {
        p[i] = i;
    }
    for (int i = 0; i < nt; ++i) {
        for (int j = 0; j < i % 4; ++j) {
            t[3 * i + j] = 4 * np + j;
        }
    }
    ggml_backend_tensor_set(cells, idx.data(), 0, ggml_nbytes(cells));
    ggml_backend_tensor_set(members, p.data(), 0, ggml_nbytes(members));
    ggml_backend_tensor_set(tail, t.data(), 0, ggml_nbytes(tail));
    for (int mode = 0; mode < 9; ++mode) {
        for (auto & v : x) {
            v = mode == 8 ? 0.f : float(int(rnd() % 8193) - 4096) * 0.0007f;
        }
        for (int i = 0; i < nt; ++i) {
            int lo = 0, hi = np;
            switch (mode) {
                case 0:
                    hi = i % 2 ? 0 : top;
                    break;  // all scores unused
                case 1:
                    hi = top + 1;
                    break;  // first score-reading length
                case 2:
                    hi = 4096 + i / 4;
                    break;
                case 3:
                    hi = 14080 + i / 4;
                    break;
                case 4:
                    lo = np - 513;
                    break;
                case 5:
                    break;  // full table, last tile partial
                case 6:
                    lo = i % 2 ? 255 : np - 1024;
                    hi = lo + 512 + i % 3;
                    break;
                case 7:
                    lo = rnd() % (np - 1);
                    hi = lo + rnd() % (np - lo + 1);
                    break;
                case 8:
                    lo = i * 7;
                    hi = lo + 2048;
                    break;  // all tied
            }
            range[2 * i]     = lo;
            range[2 * i + 1] = hi;
        }
        ggml_backend_tensor_set(q, x.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(ranges, range.data(), 0, ggml_nbytes(ranges));
        assert(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
        for (int i = 0; i < nt; ++i) {
            const int       lo = range[2 * i], hi = range[2 * i + 1], count = std::min(top, hi - lo);
            const int32_t * r   = y.data() + i * out->ne[0];
            int             pos = 0, last = -1;
            for (int j = 0; j < count; ++j) {
                int pool = only ? r[pos++] : r[pos] / 4;
                assert(pool >= lo && pool < hi && pool > last);
                if (hi - lo <= top || mode == 8) {
                    assert(pool == lo + j);
                }
                if (!only) {
                    for (int h = 0; h < 4; ++h) {
                        assert(r[pos++] == pool * 4 + h);
                    }
                }
                last = pool;
            }
            if (!only) {
                for (int h = 0; h < i % 4; ++h) {
                    assert(r[pos++] == 4 * np + h);
                }
            }
            while (pos < out->ne[0]) {
                assert(r[pos++] == -1);
            }
        }
        assert(fwrite(y.data(), sizeof(y[0]), y.size(), file) == y.size());
        if (!only || np != 131201 || nt != 64 || mode > 5) {
            continue;
        }
        std::vector<double> times;
        for (int rep = -1; rep < 5; ++rep) {
            auto start = std::chrono::steady_clock::now();
            for (int j = 0; j < 20; ++j) {
                assert(ggml_backend_graph_compute_async(be, g) == GGML_STATUS_SUCCESS);
            }
            ggml_backend_synchronize(be);
            auto end = std::chrono::steady_clock::now();
            if (rep >= 0) {
                times.push_back(std::chrono::duration<double, std::micro>(end - start).count() / 20);
            }
        }
        std::sort(times.begin(), times.end());
        printf("QSA pools %d mode %d median %.2f us\n", np, mode, times[2]);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(c);
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    FILE * f = fopen(argv[1], "wb");
    assert(f);
    auto be = ggml_backend_cuda_init(0);
    assert(be);
    std::vector<float> fp(128 * nkeys);
    for (auto & a : fp) {
        a = float(int(rnd() % 8193) - 4096) * .001f;
    }
    std::vector<uint8_t> packed(ggml_row_size(GGML_TYPE_Q8_0, 128) * nkeys);
    assert(ggml_quantize_chunk(GGML_TYPE_Q8_0, fp.data(), packed.data(), 0, nkeys, 128, nullptr) == packed.size());
    for (bool only : { false, true }) {
        for (int nt : { 17, 31, 32, 63, 64, 65, 80, 127 }) {
            run(be, f, nt, 131201, only, packed);
        }
        for (int np : { 24576, 24577, 32768, 65857 }) {
            run(be, f, 49, np, only, packed);
        }
    }
    ggml_backend_free(be);
    assert(fclose(f) == 0);
}
