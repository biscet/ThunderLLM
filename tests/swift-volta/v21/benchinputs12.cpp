// Compare the Swift batched metadata path with synchronous writes and a CPU oracle.
#ifdef NDEBUG
#    undef NDEBUG
#endif
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

extern "C" void ggml_cuda_swift_inputs12(bool begin) __attribute__((weak));

int main(int argc, char ** argv) {
    assert(argc == 3);
    const std::string_view mode = argv[2];
    assert(mode == "synchronous" || mode == "batched");
    FILE * out = std::fopen(argv[1], "wb");
    assert(out);
    auto * backend = ggml_backend_cuda_init(0);
    auto * ctx     = ggml_init({ 1u << 20, nullptr, true });
    assert(backend && ctx);
    constexpr size_t bytes = 512;
    using Block            = std::array<unsigned char, bytes>;
    std::array<Block, 3> ref{};
    ggml_tensor *        t[3];
    for (auto & tensor : t) {
        tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, bytes / 4);
    }
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buf);
    for (int i = 0; i < 3; ++i) {
        ggml_backend_tensor_set(t[i], ref[i].data(), 0, bytes);
    }
    auto batch = [mode](bool begin) {
        if (mode == "batched") {
            assert(ggml_cuda_swift_inputs12);
            ggml_cuda_swift_inputs12(begin);
        }
    };
    unsigned salt = 0;
    Block    scratch{};
    auto     put = [&](int i, size_t offset, size_t size) {
        assert(offset + size <= bytes && size < bytes);
        ++salt;
        for (size_t j = 0; j < size; ++j) {
            scratch[j + 1] = (salt * 29 + j * 13) & 255;
        }
        // The API accepts unaligned host pointers with short lifetimes.
        ggml_backend_tensor_set(t[i], scratch.data() + 1, offset, size);
        std::memcpy(ref[i].data() + offset, scratch.data() + 1, size);
        scratch.fill(0xa5);
    };
    auto verify = [&]() {
        for (int i = 0; i < 3; ++i) {
            Block got{};
            ggml_backend_tensor_get(t[i], got.data(), 0, bytes);
            assert(got == ref[i]);
            assert(std::fwrite(got.data(), 1, bytes, out) == bytes);
        }
    };
    batch(true);
    for (size_t j = 0; j < 41; ++j) {
        put(j % 3, 32 * (j / 3), 4 * (1 + j % 8));
    }
    verify();  // Read before end, including the last partial packet.
    put(2, 0, 128);
    put(2, 128, 128);
    put(2, 112, 48);  // Overlap both previous destinations.
    put(2, 120, 4);
    put(2, 120, 4);
    batch(true);
    put(0, 0, 64);
    batch(false);
    put(1, 0, 80);
    batch(false);
    verify();

    batch(true);
    for (size_t n = 4; n <= 128; n += 4) {
        put(n / 4 % 3, 64, n);
    }
    put(0, 72, 132);  // Larger than one packet item.
    put(1, 72, 32);
    put(1, 73, 4);    // Unaligned destination.
    put(2, 16, 16);
    put(2, 16, 7);    // Partial words.
    put(0, 128, 16);
    put(0, 128, 0);
    ggml_backend_tensor_memset(t[0], 0x37, 132, 8);
    std::memset(ref[0].data() + 132, 0x37, 8);
    verify();

    put(1, 0, 128);
    Block host{};
    ggml_backend_tensor_get_2d(t[1], host.data(), 0, 16, 4, 32, 16);
    for (int j = 0; j < 4; ++j) {
        assert(!std::memcmp(host.data() + 16 * j, ref[1].data() + 32 * j, 16));
    }
    put(0, 0, 128);
    ggml_backend_tensor_set_2d(t[0], host.data(), 0, 16, 4, 32, 16);
    for (int j = 0; j < 4; ++j) {
        std::memcpy(ref[0].data() + 32 * j, host.data() + 16 * j, 16);
    }
    put(0, 256, 64);
    put(2, 128, 64);
    const size_t off[] = { 256, 16, 136 }, size[] = { 16, 8, 24 }, src[] = { 0, 16, 24 };
    ggml_backend_tensor_set_n(t, host.data(), off, size, src, 3);
    for (int i = 0; i < 3; ++i) {
        std::memcpy(ref[i].data() + off[i], host.data() + src[i], size[i]);
    }
    verify();
    put(2, 384, 128);
    batch(false);
    put(2, 388, 4);  // This must happen after the end-of-batch flush.
    verify();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    assert(std::fclose(out) == 0);
}
