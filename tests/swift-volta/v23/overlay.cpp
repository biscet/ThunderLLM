// Index a local split pair with and without a dense draft. Read back the
// external weights through the production loader. No GPU is required.
#include "llama-model-loader.h"
#include <cassert>
#include <cstdlib>
#include <fstream>
#include <iostream>

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::cerr << "usage: overlay MODEL-00001-of-00002.gguf DRAFT.gguf\n";
        return 2;
    }
    try {
        unsetenv("THUNDER_SWIFT_FAST");
        unsetenv("THUNDER_SWIFT_MTP_GGUF");
        std::vector<std::string> files;
        llama_model_loader base(nullptr, nullptr, nullptr, argv[1], files, nullptr, LLAMA_LOAD_MODE_DIRECT_IO, true,
                                true, true, true, nullptr, nullptr);
        setenv("THUNDER_SWIFT_MTP_GGUF", argv[2], 1);
        files.clear();
        llama_model_loader tuned(nullptr, nullptr, nullptr, argv[1], files, nullptr, LLAMA_LOAD_MODE_DIRECT_IO, true,
                                 true, true, true, nullptr, nullptr);
        std::ifstream input(argv[2], std::ios::binary);
        int replaced = 0, q8 = 0;
        assert(base.weights_map.size() == tuned.weights_map.size());
        for (const auto & item : base.weights_map) {
            const auto & src = item.second;
            const auto & dst = tuned.require_weight(item.first.c_str());
            assert(ggml_are_same_shape(src.tensor, dst.tensor));
            if (dst.idx < 2) {
                assert(src.idx == dst.idx && src.offs == dst.offs && src.tensor->type == dst.tensor->type);
                continue;
            }
            assert(dst.idx == 2 && item.first.compare(0, 7, "blk.40.") == 0);
            std::vector<char> buf(ggml_nbytes(dst.tensor)), expected(buf.size());
            input.seekg(dst.offs);
            assert(input.read(expected.data(), expected.size()));
            tuned.load_data_range(dst, 0, buf.size(), buf.data());
            assert(buf == expected);
            ++replaced;
            q8 += dst.tensor->type == GGML_TYPE_Q8_0;
        }
        assert(replaced == 22 && q8 == 14);
        std::cout << replaced << " draft tensors checked, " << base.weights_map.size() - replaced
                  << " original entries retained. Tensor byte delta " << tuned.n_bytes - base.n_bytes << '\n';
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
