#include "eval-model.h"
#include "common.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using json = nlohmann::json;

static json score(llama_context * ctx, const llama_vocab * vocab, const json & row,
                  const std::vector<llama_token> & stops) {
    llama_memory_clear(llama_get_memory(ctx), true);
    auto ids = common_tokenize(vocab, row.at("prompt").get<std::string>(), false, true);
    auto answer = common_tokenize(vocab, row.at("answer").get<std::string>(), false, true);
    answer.push_back(stops.front());
    const size_t prompt_n = ids.size();
    ids.insert(ids.end(), answer.begin(), answer.end());
    if (prompt_n == 0 || ids.size() > 512) { throw std::runtime_error("expected a nonempty prompt and at most 512 tokens"); }
    common_batch batch(ctx);
    for (size_t i = 0; i < ids.size(); ++i) {
        batch.add(ids[i], i, 0, i + 1 >= prompt_n && i + 1 < ids.size());
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (rc) { throw std::runtime_error("decode failed"); }
    const int n_vocab = llama_vocab_n_tokens(vocab);
    double nll = 0, stop_nll = 0;
    int correct = 0;
    for (size_t j = 0; j < answer.size(); ++j) {
        const auto * logits = llama_get_logits_ith(ctx, prompt_n - 1 + j);
        if (!logits) { throw std::runtime_error("missing logits for answer token"); }
        const auto * top = std::max_element(logits, logits + n_vocab);
        double z = 0;
        for (int t = 0; t < n_vocab; ++t) { z += std::exp(double(logits[t]) - *top); }
        if (j + 1 == answer.size()) {
            double maximum = logits[stops.front()];
            for (auto t : stops) { maximum = std::max(maximum, double(logits[t])); }
            double mass = 0;
            for (auto t : stops) { mass += std::exp(double(logits[t]) - maximum); }
            stop_nll = *top - maximum + std::log(z) - std::log(mass);
            nll += stop_nll;
        } else {
            nll += *top - double(logits[answer[j]]) + std::log(z);
            correct += top - logits == answer[j];
        }
    }
    if (!std::isfinite(nll)) { throw std::runtime_error("nonfinite target likelihood"); }
    return {{"id", row.at("id")}, {"domain", row.at("domain")}, {"prompt_tokens", prompt_n},
            {"answer_tokens", answer.size()}, {"sum_nll", nll}, {"mean_nll", nll / answer.size()},
            {"stop_nll", stop_nll}, {"teacher_forced_argmax_matches", correct}};
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::cerr << "usage: thunder-score-gold MODEL.gguf SUITE.json OUTPUT.json [STOP_ID ...]\n";
        return 2;
    }
    try {
        std::ifstream input(argv[2]);
        const auto rows = json::parse(input);
        if (!rows.is_array()) { throw std::runtime_error("expected a JSON array"); }
        auto model = load_eval_model(argv[1]);
        const auto * vocab = llama_model_get_vocab(model.get());
        std::vector<llama_token> stops;
        if (argc == 4) { stops = {154820, 154827, 154829}; }
        for (int i = 4; i < argc; ++i) {
            size_t end = 0;
            int id = std::stoi(argv[i], &end);
            if (argv[i][end] != '\0') { throw std::runtime_error("invalid stop ID"); }
            stops.push_back(id);
        }
        std::set<llama_token> seen;
        for (auto t : stops) {
            if (t < 0 || t >= llama_vocab_n_tokens(vocab) || !seen.insert(t).second) {
                throw std::runtime_error("supply distinct stop IDs from this vocabulary");
            }
        }
        auto params = llama_context_default_params();
        params.n_ctx = 1024;
        params.n_batch = 512;
        params.n_ubatch = 64;
        params.n_seq_max = 1;
        params.n_threads = params.n_threads_batch = 4;
        params.type_k = params.type_v = GGML_TYPE_F16;
        llama_context_ptr ctx(llama_init_from_model(model.get(), params));
        if (!ctx) { throw std::runtime_error("context initialization failed"); }
        auto results = json::array();
        for (const auto & row : rows) { results.push_back(score(ctx.get(), vocab, row, stops)); }
        std::ofstream output(argv[3]);
        output << results.dump(2) << '\n';
        output.close();
        if (!output) { throw std::runtime_error("writing results failed"); }
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
