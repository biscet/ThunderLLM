// Compare the binary outputs of two processes with THUNDER_NEMO_ACT_Q8=0/1.
// Supply optional model shards to substitute real IQ3 down experts for the
// synthetic ones. Only the addressed experts need to be transferred.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

struct bank_file {
    std::string path;
    size_t off = 0;
};

static bank_file find_bank(ggml_type type, int argc, char ** argv) {
    for (int i = 2; i < argc; ++i) {
        ggml_context * raw = nullptr;
        gguf_context_ptr f(gguf_init_from_file(argv[i], {true, &raw}));
        ggml_context_ptr meta(raw);
        assert(f && meta);
        for (int j = 0; j < gguf_get_n_tensors(f.get()); ++j) {
            const char * key = gguf_get_tensor_name(f.get(), j);
            if (!std::strstr(key, ".ffn_down_exps.weight")) continue;
            const auto * a = ggml_get_tensor(meta.get(), key);
            if (a->type == type && a->ne[0] == 4096 && a->ne[1] == 768 && a->ne[2] == 512 && a->ne[3] == 1) {
                std::fprintf(stderr, "%s from %s\n", ggml_type_name(type), key);
                return {argv[i], gguf_get_data_offset(f.get()) + gguf_get_tensor_offset(f.get(), j)};
            }
        }
    }
    std::fprintf(stderr, "%s synthetic\n", ggml_type_name(type));
    return {};
}

static void load(ggml_tensor * w, bank_file file) {
    std::ifstream in;
    if (!file.path.empty()) {
        in.open(file.path, std::ios::binary);
        assert(in);
    }
    std::mt19937 rng(17381);
    std::vector<unsigned char> data(w->nb[2]);
    for (int i = 0; i <= 10; ++i) {
        const size_t off = (i == 10 ? 511 : i) * data.size();
        if (in.is_open()) {
            in.seekg(file.off + off);
            in.read(reinterpret_cast<char *>(data.data()), data.size());
            assert(in);
        } else {
            // Both IQ3 layouts start with a positive FP16 scale per block.
            for (auto & b : data) b = rng() & 255;
            for (size_t j = 0; j < data.size(); j += ggml_type_size(w->type)) {
                const ggml_fp16_t d = ggml_fp32_to_fp16(float(1 + rng()%31)/65536.f);
                std::memcpy(data.data()+j, &d, sizeof(d));
            }
        }
        ggml_backend_tensor_set(w, data.data(), off, data.size());
    }
}

static void capture(ggml_tensor * t) {
    std::vector<float> data(ggml_nelements(t));
    ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
    assert(std::all_of(data.begin(), data.end(), [](float v) { return std::isfinite(v); }));
    assert(std::any_of(data.begin(), data.end(), [](float v) { return v != 0.f; }));
    assert(std::fwrite(data.data(), sizeof(float), data.size(), stdout) == data.size());
}

static void run(ggml_backend_t backend, ggml_tensor * w, int n, int stride, bool keep) {
    ggml_context_ptr ctx(ggml_init({4u << 20, nullptr, true}));
    auto * c = ctx.get();
    auto * raw = ggml_new_tensor_2d(c, GGML_TYPE_I32, stride, n);
    auto * ids = stride == 10 ? raw : ggml_view_2d(c, raw, 10, n, raw->nb[1], 0);
    auto * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, 4096, 10, n);
    auto * capped = ggml_scale(c, ggml_tanh(c, ggml_scale(c, x, 1.f/7.f)), 7.f);
    auto * act = ggml_sqr(c, ggml_relu(c, capped));
    if (keep) ggml_set_output(act);
    auto * out = ggml_mul_mat_id(c, w, act, ids);
    auto * g = ggml_new_graph(c);
    // In the model the same view has already been consumed by routed up.
    ggml_build_forward_expand(g, ids);
    ggml_build_forward_expand(g, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));
    assert(buf);
    std::mt19937 rng(9167);
    std::vector<float> values(ggml_nelements(x));
    std::vector<int32_t> route(stride*n, 0);
    for (int rep = 0; rep < 3; ++rep) {
        for (int t = 0; t < n; ++t) {
            for (int j = 0; j < 10; ++j) {
                int k = (j + t + rep)%11;
                if (rep == 2 && j%3 == 0) k = 0;
                route[t*stride + j] = k == 10 ? 511 : k;
            }
        }
        for (size_t i = 0; i < values.size(); ++i) {
            const float v = float(int(rng()%65535) - 32767)/1024.f;
            const int block = (i/32)%13;
            values[i] = block == 0 ? -std::fabs(v) : block == 1 ? 0.f :
                        block == 2 ? v*0.001f : block == 3 ? v*100.f : v;
        }
        ggml_backend_tensor_set(raw, route.data(), 0, ggml_nbytes(raw));
        ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_memset(act, 0xff, 0, ggml_nbytes(act));
        ggml_backend_tensor_memset(out, 0xff, 0, ggml_nbytes(out));
        assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
        capture(out);
        if (keep) capture(act);
    }
    std::fprintf(stderr, "PASS %s t=%d stride=%d keep=%d\n", ggml_type_name(w->type), n, stride, int(keep));
}

int main(int argc, char ** argv) {
    if (argc < 2) return 2;
    ggml_backend_ptr backend(ggml_backend_init_by_name(argv[1], nullptr));
    assert(backend);
    for (auto type : {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S}) {
        ggml_context_ptr ctx(ggml_init({1u << 20, nullptr, true}));
        auto * w = ggml_new_tensor_3d(ctx.get(), type, 4096, 768, 512);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        assert(buf);
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        load(w, find_bank(type, argc, argv));
        for (int t : {2,3}) {
            run(backend.get(), w, t, 10, false);
            run(backend.get(), w, t, 512, false);
        }
        run(backend.get(), w, 1, 10, false);
        run(backend.get(), w, 2, 20, false);
        run(backend.get(), w, 3, 512, true);
    }
    assert(std::fflush(stdout) == 0);
}
