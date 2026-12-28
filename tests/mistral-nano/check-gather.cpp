// Compare stdout across THUNDER_NEMO_INDEX_GATHER=0 and =1 on each GPU.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ggml-cpp.h"
#include "ggml-nemo.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    assert(argc == 2);
    ggml_backend_ptr backend(ggml_backend_init_by_name(argv[1], nullptr));
    assert(backend);
    ggml_context_ptr ctx(ggml_init({4u << 20, nullptr, true}));
    auto * c = ctx.get();
    auto * g = ggml_new_graph(c);
    constexpr int n = 65536;
    auto * table = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 256, n);
    auto * ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    std::vector<ggml_tensor *> outputs;
    auto add = [&](int start, int count) {
        auto * view = ggml_view_1d(c, ids, count, start*sizeof(int32_t));
        outputs.push_back(ggml_nemo_get_rows_f16(c, table, view));
        ggml_build_forward_expand(g, outputs.back());
    };
    for (int i = 0; i < 30; i += 6) {
        add(i*2048, 2048);
        add((i+1)*2048, 4096);
        add((i+3)*2048, 6144);
    }
    add(30*2048, 4096);
    add(1, 2049); // odd count uses the generic path
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend.get()));
    assert(buf);
    std::vector<uint8_t> bytes(ggml_nbytes(table));
    std::vector<int32_t> order(n);
    assert(bytes.size() == n*8*34);
    for (int row = 0; row < n; ++row) {
        order[row] = (row*509 + 17) % n;
        // Each int8 value is multiplied by every finite FP16 scale.
        for (int ib = 0; ib < 8; ++ib) {
            uint16_t scale = uint16_t(row + 1451*ib);
            if ((scale & 0x7c00) == 0x7c00) scale = 0x3c00;
            auto * p = bytes.data() + (row*8 + ib)*34;
            std::memcpy(p, &scale, sizeof(scale));
            for (int i = 0; i < 32; ++i) p[2+i] = uint8_t(ib*32+i);
        }
    }
    ggml_backend_tensor_set(table, bytes.data(), 0, ggml_nbytes(table));
    ggml_backend_tensor_set(ids, order.data(), 0, ggml_nbytes(ids));
    assert(ggml_backend_graph_compute(backend.get(), g) == GGML_STATUS_SUCCESS);
    for (auto * t : outputs) {
        std::vector<uint16_t> result(ggml_nelements(t));
        ggml_backend_tensor_get(t, result.data(), 0, ggml_nbytes(t));
        assert(std::fwrite(result.data(), 1, ggml_nbytes(t), stdout) == ggml_nbytes(t));
    }
}
