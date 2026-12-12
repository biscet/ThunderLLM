// Qwen3VL projector loading adapted from mistrjirka/llama.cpp 704c099 and 9af35ec.
// MIT license in licenses/LICENSE-llama.cpp.

#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <istream>
#include <stdexcept>
#include <vector>

namespace mtmd_vision {

// Optional backend entry points. A missing query or a non-CUDA device
// always selects the original implementation.
inline int device_query(ggml_backend_dev_t dev, const char * name) {
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg || std::strcmp(ggml_backend_reg_name(reg), "CUDA") != 0) {
        return 0;
    }
    using query_t = int (*)(ggml_backend_dev_t);
    auto query = reinterpret_cast<query_t>(ggml_backend_reg_get_proc_address(reg, name));
    return query ? query(dev) : 0;
}

// First validate before allocating the model, then upload to an F16
// destination in bounded chunks. Never modify the mapped file or text model.
inline bool convert_matrix(std::istream & in, size_t count, ggml_tensor * dst = nullptr) {
    const size_t chunk = std::min<size_t>(count, 65536);
    std::vector<ggml_bf16_t> src(chunk);
    std::vector<ggml_fp16_t> converted(chunk);
    std::vector<float> fp32(chunk), roundtrip(chunk);
    double norm = 0.0, err = 0.0;
    for (size_t off = 0; off < count; off += chunk) {
        const size_t n = std::min(count - off, chunk);
        if (!in.read(reinterpret_cast<char *>(src.data()), n*sizeof(ggml_bf16_t))) {
            throw std::runtime_error("failed to read BF16 projector matrix");
        }
        ggml_bf16_to_fp32_row(src.data(), fp32.data(), n);
        ggml_fp32_to_fp16_row(fp32.data(), converted.data(), n);
        if (dst) {
            ggml_backend_tensor_set(dst, converted.data(), off*sizeof(ggml_fp16_t), n*sizeof(ggml_fp16_t));
            continue;
        }
        ggml_fp16_to_fp32_row(converted.data(), roundtrip.data(), n);
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(fp32[i]) || !std::isfinite(roundtrip[i])) {
                return false;
            }
            const double x = fp32[i], diff = x - roundtrip[i];
            norm += x*x;
            err += diff*diff;
        }
    }
    return err <= norm * 1e-12;
}

} // namespace mtmd_vision
