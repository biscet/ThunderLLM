#pragma once

#include <cstdlib>
#include <cstring>
#include <string>

static inline bool llama_swift_model_name(const std::string & name) {
    return name.find("Swift-Qwen4") != std::string::npos || name == "Qwen4-35B-A3B-Q4-VOLTA";
}

// Keep graph and scheduler selection consistent with swift_cuda_v21_setting.
static inline bool llama_swift_v21_enabled(const char * name) {
    const char * v2 = std::getenv("THUNDER_SWIFT_VOLTA_V2");
    const char * v21 = std::getenv("THUNDER_SWIFT_VOLTA_V21");
    if ((v2 && std::strcmp(v2, "0") == 0) || (v21 && std::strcmp(v21, "0") == 0)) {
        return false;
    }
    const char * flag = std::getenv(name);
    if (!flag) {
        flag = std::getenv("THUNDER_SWIFT_VOLTA");
    }
    return flag && std::strcmp(flag, "1") == 0;
}

static inline bool llama_swift_v22_enabled() {
    return llama_swift_v21_enabled("THUNDER_SWIFT_VOLTA_V22");
}

static inline bool llama_swift_fast_enabled() {
    const char * fast = std::getenv("THUNDER_SWIFT_FAST");
    return fast && std::strcmp(fast, "1") == 0 && llama_swift_v22_enabled();
}
