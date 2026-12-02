#pragma once

#include "ggml-backend.h"
#include "llama-cpp.h"

#include <cstdlib>
#include <stdexcept>
#include <string>

inline llama_model_ptr load_eval_model(const char * path) {
    ggml_backend_load_all();
    llama_backend_init();
    const char * selection = std::getenv("THUNDER_EVAL_DEVICE");
    const std::string name = selection ? selection : "CUDA0";
    if (name != "CUDA0" && name != "CPU") { throw std::runtime_error("select CUDA0 or CPU"); }
    const auto device = ggml_backend_dev_by_name(name.c_str());
    if (!device) { throw std::runtime_error(name + " is unavailable"); }
    ggml_backend_dev_t devices[] = {name == "CPU" ? nullptr : device, nullptr};
    const llama_model_tensor_buft_override overrides[] = {
        {"^token_embd\\.weight$", ggml_backend_dev_buffer_type(device)}, {nullptr, nullptr},
    };
    auto params = llama_model_default_params();
    params.devices = devices;
    params.n_gpu_layers = name == "CPU" ? 0 : 999;
    params.main_gpu = 0;
    params.no_host = name != "CPU";
    params.load_mtp = false;
    params.split_mode = LLAMA_SPLIT_MODE_NONE;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.tensor_buft_overrides = name == "CPU" ? nullptr : overrides;
    llama_model_ptr model(llama_model_load_from_file(path, params));
    if (!model) { throw std::runtime_error("model load failed"); }
    return model;
}
