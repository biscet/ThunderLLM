// D72 vision dispatch adapted from mistrjirka/llama.cpp ab514de and 9af35ec.
// MIT license in licenses/LICENSE-llama.cpp.

#pragma once

#include "common.cuh"
#include <cstdlib>
#include <cstring>

// The Volta D72 MMA reduction may round differently from TILE. Keep this
// switch shared between the device query at load time and actual dispatch.
static inline int ggml_cuda_vision_d72_mode(int cc) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_CUDA_FA_FP32_ACC) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (cc == GGML_CUDA_CC_VOLTA && volta_mma_available(cc)) {
        const char * mode = std::getenv("GGML_CUDA_VOLTA_D72_FA");
        if (mode && std::strcmp(mode, "1") == 0) {
            return 1;
        }
        if (mode && std::strcmp(mode, "2") == 0) {
            return 2;
        }
    }
#else
    GGML_UNUSED(cc);
#endif
    return 0;
}
