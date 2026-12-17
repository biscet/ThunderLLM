// Host-only checks for the GGUF name and the v2.1 preset switches.
#ifdef NDEBUG
#    undef NDEBUG
#endif
#include "../../../ggml/src/ggml-cuda/swift-config.cuh"
#include "../../../src/llama-swift.h"

#include <cassert>
#include <cstdio>

static void set_flag(const char * name, const char * value) {
    const int rc = value ? setenv(name, value, 1) : unsetenv(name);
    assert(rc == 0);
}

int main() {
    assert(llama_swift_model_name("Qwen4-35B-A3B-Q4-VOLTA"));
    assert(llama_swift_model_name("Swift-Qwen4-35B-A3B"));
    assert(llama_swift_model_name("Qwen4-35B-A3B-Q4-VOLTA (Swift-Qwen4)"));
    assert(!llama_swift_model_name("Qwen4-35B-A3B"));
    assert(!llama_swift_model_name("Qwen4-35B-A3B-Q4-VOLTA | BF16 vision projector"));
    assert(!llama_swift_model_name(""));

    const char * values[] = { nullptr, "0", "1" };
    int          cases    = 0;
    for (const char * preset : values) {
        set_flag("THUNDER_SWIFT_VOLTA", preset);
        for (const char * v2 : values) {
            set_flag("THUNDER_SWIFT_VOLTA_V2", v2);
            for (const char * v21 : values) {
                set_flag("THUNDER_SWIFT_VOLTA_V21", v21);
                for (const char * flag : values) {
                    const bool allow  = (!v2 || *v2 != '0') && (!v21 || *v21 != '0');
                    const bool enable = flag ? *flag == '1' : preset && *preset == '1';
                    for (const char * name : { "THUNDER_SWIFT_INPUTS12", "THUNDER_SWIFT_KVIN13" }) {
                        set_flag(name, flag);
                        assert(llama_swift_v21_enabled(name) == (allow && enable));
                    }
                    set_flag("THUNDER_SWIFT_GDN12", flag);
                    const char * setting = swift_cuda_v21_setting("THUNDER_SWIFT_GDN12", "1");
                    assert((setting && std::strcmp(setting, "1") == 0) == (allow && enable));
                    ++cases;
                }
            }
        }
    }
    std::printf("Swift model names and %d preset combinations passed.\n", cases);
}
