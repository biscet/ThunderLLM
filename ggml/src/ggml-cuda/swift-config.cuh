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

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#    define GGML_SWIFT_CUDA
#endif

// Keep the original Volta preset available for comparisons. The master
// opt-out takes precedence over all individual v2 kernel settings.
static inline const char * swift_cuda_v2_setting(const char * name, const char * preset) {
    const char * enabled = std::getenv("THUNDER_SWIFT_VOLTA_V2");
    if (enabled && std::strcmp(enabled, "0") == 0) {
        return nullptr;
    }
    return swift_cuda_setting(name, preset);
}

// v2.1 layers the v12/v13 paths on top of v2.0. Both opt-outs take priority.
static inline const char * swift_cuda_v21_setting(const char * name, const char * preset) {
    const char * enabled = std::getenv("THUNDER_SWIFT_VOLTA_V21");
    if (enabled && std::strcmp(enabled, "0") == 0) {
        return nullptr;
    }
    return swift_cuda_v2_setting(name, preset);
}

// v14 uses the v2.1 paths. Only the Fast profile changes projection precision.
static inline const char * swift_cuda_v22_setting(const char * name, const char * preset, bool fast = false) {
    const char * enabled = std::getenv("THUNDER_SWIFT_VOLTA_V22");
    if (enabled && std::strcmp(enabled, "0") == 0) {
        return nullptr;
    }
    const char * mode = std::getenv("THUNDER_SWIFT_FAST");
    if (fast && (!mode || std::strcmp(mode, "1") != 0)) {
        return nullptr;
    }
    return swift_cuda_v21_setting(name, preset);
}
