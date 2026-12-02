#include "ggml.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>

static bool supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0: case GGML_TYPE_Q2_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4: case GGML_TYPE_NVFP4: case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_TQ1_0: case GGML_TYPE_TQ2_0: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
            return true;
        default: return false;
    }
}

static void convert(const int64_t (&header)[3]) {
    const auto type_id = header[0], rows = header[1], cols = header[2];
    if (type_id < 0 || type_id >= GGML_TYPE_COUNT || rows <= 0 || cols <= 0 ||
            cols > std::numeric_limits<int64_t>::max() / rows) {
        throw std::runtime_error("invalid tensor header");
    }
    const auto type = static_cast<ggml_type>(type_id);
    if (!supported(type) || cols % ggml_blck_size(type) != 0) {
        throw std::runtime_error("unsupported GGML type or row width");
    }
    if (uint64_t(cols) > std::vector<float>().max_size() ||
            uint64_t(cols) > std::numeric_limits<size_t>::max() / ggml_type_size(type)) {
        throw std::runtime_error("row is too large");
    }
    const size_t row_size = ggml_row_size(type, cols);
    if (uint64_t(rows) > std::numeric_limits<uint64_t>::max() / row_size) {
        throw std::runtime_error("tensor byte count overflow");
    }
    const uint64_t size = row_size * uint64_t(rows);
    if (size > std::vector<uint8_t>().max_size()) { throw std::runtime_error("tensor is too large"); }
    const int64_t batch = std::min<int64_t>({256, rows, int64_t(std::vector<float>().max_size() / cols),
                                            int64_t(std::vector<uint8_t>().max_size() / row_size)});
    if (batch == 0) { throw std::runtime_error("tensor row too large"); }
    std::vector<float> input(batch * cols);
    std::vector<uint8_t> output(size);
    for (int64_t first = 0; first < rows;) {
        const auto count = std::min(batch, rows - first);
        if (std::fread(input.data(), sizeof(float), count * cols, stdin) != size_t(count * cols)) {
            throw std::runtime_error("truncated FP32 tensor");
        }
        const size_t n = ggml_quantize_chunk(type, input.data(), output.data() + first * row_size, 0, count, cols, nullptr);
        if (n != count * row_size) {
            throw std::runtime_error("quantized output failed");
        }
        first += count;
    }
    if (std::fwrite(&size, sizeof(size), 1, stdout) != 1 ||
            std::fwrite(output.data(), 1, size, stdout) != size || std::fflush(stdout) != 0) { throw std::runtime_error("output flush failed"); }
}

int main() {
    try {
        int64_t header[3];
        size_t n;
        while ((n = std::fread(header, 1, sizeof(header), stdin)) != 0) {
            if (n != sizeof(header)) { throw std::runtime_error("truncated tensor header"); }
            convert(header);
        }
        return std::ferror(stdin) ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
