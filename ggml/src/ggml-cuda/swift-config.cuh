#pragma once
#include <cstdlib>
#include <cstring>

// Individual switches override the preset, including an explicit "0".
static inline const char * swift_cuda_setting(const char * name, const char * preset) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) name;
    (void) preset;
    return nullptr;
#else
    if (const char * value = std::getenv(name)) {
        return value;
    }
    const char * mode = std::getenv("THUNDER_SWIFT_VOLTA");
    return mode && std::strcmp(mode, "1") == 0 ? preset : nullptr;
#endif
}
