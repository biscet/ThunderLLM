// Teacher-forced logits, recurrent state and greedy trajectory across two
// resets.
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
static void write_u32(FILE *f, uint32_t v) {
  require(fwrite(&v, sizeof v, 1, f) == 1, "write header");
}
static void sync_file(FILE *f) {
  require(fflush(f) == 0 && fsync(fileno(f)) == 0, "sync output");
}

int main(int argc, char **argv) {
  try {
    bool logits_only = argc == 5 && std::string(argv[4]) == "--logits-only";
    require(argc == 4 || logits_only,
            "usage: model_correctness MODEL.gguf token-ids.txt NEW_OUTPUT_DIR "
            "[--logits-only]");
    require(ggml_backend_cuda_get_device_count() == 1,
            "expose exactly one CUDA device");
    require(std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == nullptr,
            "unified memory variable must be absent");
    const uint32_t prefix = 128, rows = 32, passes = 2, n_ctx = 2048;
    std::ifstream in(argv[2]);
    require(bool(in), "read fixed token IDs");
    std::vector<llama_token> ids;
    int64_t id;
    while (in >> id) {
      require(id >= 0 && id <= INT32_MAX, "invalid token ID");
      ids.push_back((llama_token)id);
    }
    require(in.eof(), "token IDs must be whitespace-separated integers");
    require(ids.size() >= prefix + rows, "at least 160 IDs required");
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t device = ggml_backend_dev_by_name("CUDA0");
    require(device &&
                ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU,
            "CUDA0 GPU backend required");
    ggml_backend_dev_t devices[] = {device, nullptr};
    llama_model_tensor_buft_override overrides[] = {
        {".*", ggml_backend_cuda_buffer_type(0)}, {nullptr, nullptr}};
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.tensor_buft_overrides = overrides;
    mp.n_gpu_layers = -1;
    mp.main_gpu = 0;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.no_host = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.load_mtp = false;
    mp.no_expert_store = true;
    auto *model = llama_model_load_from_file(argv[1], mp);
    require(model, "model load failed");
    const uint32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (auto t : ids)
      require(uint32_t(t) < vocab, "token ID outside exact model vocabulary");
    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 256;
    cp.n_ubatch = 128;
    cp.n_seq_max = 1;
    cp.n_rs_seq = 1;
    cp.n_threads = 8;
    cp.n_threads_batch = 8;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = true;
    cp.op_offload = true;
    cp.no_perf = true;
    cp.moe_cache_size = 0;
    cp.moe_cache_cpu_share = 0;
    auto *ctx = llama_init_from_model(model, cp);
    require(ctx, "context initialization failed");
    require(mkdir(argv[3], 0700) == 0, "create a new private output directory");
    std::string path = std::string(argv[3]) + "/logits.bin";
    FILE *out = fopen(path.c_str(), "wb");
    require(out, "create output");
    const char magic[8] = {'T', 'L', 'M', 'C', 'O', 'R', '1', '\0'};
    require(fwrite(magic, 1, 8, out) == 8, "write magic");
    for (uint32_t v : {passes, rows, vocab, prefix, n_ctx})
      write_u32(out, v);
    auto *batch = llama_batch_ext_init(ctx);
    require(batch, "allocate batch");
    for (uint32_t pass = 0; pass < passes; ++pass) {
      llama_memory_clear(llama_get_memory(ctx), true);
      llama_batch_ext_clear(batch);
      for (uint32_t p = 0; p < prefix; ++p) {
        int j = llama_batch_ext_add_token(batch, 0, ids[p]);
        require(j >= 0, "add prefix token");
        llama_pos pos = (llama_pos)p;
        require(llama_batch_ext_set_pos(batch, j, &pos), "prefix position");
        require(llama_batch_ext_set_output_logits(batch, j, p + 1 == prefix),
                "prefix logits flag");
      }
      require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0,
              "prefix decode failed");
      double nll = 0;
      for (uint32_t r = 0; r < rows; ++r) {
        uint32_t pos = prefix - 1 + r;
        llama_token target = ids[pos + 1];
        const float *logits = llama_get_logits_ith(ctx, -1);
        require(logits, "full logits missing");
        double maxlog = -INFINITY;
        for (uint32_t j = 0; j < vocab; ++j) {
          require(std::isfinite(logits[j]), "NaN/Inf logits; reject runtime");
          if (logits[j] > maxlog) {
            maxlog = logits[j];
          }
        }
        double sum = 0;
        for (uint32_t j = 0; j < vocab; ++j)
          sum += std::exp(double(logits[j]) - maxlog);
        double loss = maxlog + std::log(sum) - logits[target];
        nll += loss;
        write_u32(out, pass);
        write_u32(out, pos);
        write_u32(out, uint32_t(target));
        require(fwrite(logits, sizeof(float), vocab, out) == vocab,
                "write full logits");
        sync_file(out);
        if (r + 1 < rows) {
          llama_batch_ext_clear(batch);
          int j = llama_batch_ext_add_token(batch, 0, target);
          require(j == 0, "add continuation token");
          llama_pos next = (llama_pos)pos + 1;
          require(llama_batch_ext_set_pos(batch, j, &next), "decode position");
          require(llama_batch_ext_set_output_logits(batch, j, true),
                  "decode logits flag");
          require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0,
                  "continuation decode failed");
        }
      }
      if (!logits_only) {
        const size_t bytes = llama_state_seq_get_size_ext(
            ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        require(bytes > 4096, "missing recurrent state payload");
        std::vector<uint8_t> state(bytes);
        require(llama_state_seq_get_data_ext(
                    ctx, state.data(), bytes, 0,
                    LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == bytes,
                "incomplete recurrent state capture");
        const std::string prefix_name = path + ".pass" + std::to_string(pass);
        std::ofstream state_file(prefix_name + ".state", std::ios::binary);
        state_file.write(reinterpret_cast<const char *>(state.data()), bytes);
        state_file.close();
        require(bool(state_file), "write recurrent state");
        std::ofstream greedy(prefix_name + ".greedy");
        for (int step = 0; step < 16; ++step) {
          const float *logits = llama_get_logits_ith(ctx, -1);
          require(logits != nullptr, "missing greedy logits");
          for (uint32_t j = 0; j < vocab; ++j)
            require(std::isfinite(logits[j]), "nonfinite greedy logits");
          llama_token token = std::max_element(logits, logits + vocab) - logits;
          greedy << token << '\n';
          if (step == 15)
            break;
          llama_batch_ext_clear(batch);
          int j = llama_batch_ext_add_token(batch, 0, token);
          llama_pos next = prefix + rows - 1 + step;
          require(j == 0 && llama_batch_ext_set_pos(batch, j, &next) &&
                      llama_batch_ext_set_output_logits(batch, j, true),
                  "set greedy token");
          require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0,
                  "greedy decode");
        }
        greedy.close();
        require(bool(greedy), "write greedy trajectory");
      }
      printf("{\"pass\":%u,\"rows\":%u,\"vocab\":%u,\"mean_nll\":%.17g,"
             "\"perplexity\":%.17g}\n",
             pass, rows, vocab, nll / rows, std::exp(nll / rows));
      fflush(stdout);
    }
    sync_file(out);
    require(fclose(out) == 0, "close output");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
  } catch (const std::exception &e) {
    fprintf(stderr, "correctness gate failed: %s\n", e.what());
    return 1;
  }
}
