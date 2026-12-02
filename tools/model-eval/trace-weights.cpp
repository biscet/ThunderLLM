#include "eval-model.h"
#include "common.h"

#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

struct trace_data {
    std::set<std::string> names;
    std::unordered_set<const ggml_tensor *> visited;
};

static bool trace(ggml_tensor * tensor, bool ask, void * context) {
    if (!ask) { return false; }
    auto & data = *static_cast<trace_data *>(context);
    std::vector<const ggml_tensor *> pending{tensor};
    while (!pending.empty()) {
        auto * node = pending.back();
        pending.pop_back();
        if (!node || !data.visited.insert(node).second) { continue; }
        if (node->name[0]) { data.names.emplace(node->name); }
        for (const auto * src : node->src) { if (src) { pending.push_back(src); } }
    }
    return false;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::cerr << "usage: thunder-trace-weights MODEL.gguf OUTPUT.txt [TOKEN_ID ...]\n";
        return 2;
    }
    try {
        auto model = load_eval_model(argv[1]);
        trace_data data;
        auto params = llama_context_default_params();
        params.n_ctx = 128;
        params.n_batch = params.n_ubatch = 32;
        params.n_seq_max = 1;
        params.n_threads = params.n_threads_batch = 4;
        params.cb_eval = trace;
        params.cb_eval_user_data = &data;
        llama_context_ptr ctx(llama_init_from_model(model.get(), params));
        if (!ctx) { throw std::runtime_error("context initialization failed"); }
        std::vector<llama_token> ids;
        if (argc == 3) { ids = {154822, 154824, 154827, 1000, 154828}; }
        for (int i = 3; i < argc; ++i) {
            size_t end = 0;
            const int id = std::stoi(argv[i], &end);
            if (argv[i][end] != '\0') { throw std::runtime_error("invalid token ID"); }
            ids.push_back(id);
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        for (auto t : ids) {
            if (t < 0 || t >= n_vocab) { throw std::runtime_error("supply token IDs from this vocabulary"); }
        }
        if (ids.size() > params.n_batch) { throw std::runtime_error("expected at most 32 token IDs"); }
        data.visited.clear();
        data.names.clear();
        auto batch = common_batch_get_one(ctx.get(), ids);
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) { throw std::runtime_error("decode failed"); }
        std::ofstream output(argv[2]);
        for (const auto & name : data.names) { output << name << '\n'; }
        output.close();
        if (!output) { throw std::runtime_error("writing the tensor names failed"); }
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
