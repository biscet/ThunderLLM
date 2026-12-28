// Feed identical GGUF weights, input rows and routing IDs to both dispatch paths.
// Run in separate processes so the compiled backend samples the option anew.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <fstream>

#include <random>
#include <set>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s CUDA0 40 <shards...> >capture.bin\n", argv[0]);
        return 2;
    }
    const int reps = std::atoi(argv[2]);
    assert(reps > 0 && reps <= 10000);
    using Clock = std::chrono::steady_clock;
    auto backend = ggml_backend_init_by_name(argv[1], nullptr);
    assert(backend);
    std::set<std::string> need{
        "blk.3.ffn_down_exps.weight", "blk.3.ffn_up_exps.weight", "blk.13.ffn_up_exps.weight",
        "blk.40.ffn_down_exps.weight", "blk.40.ffn_up_exps.weight"};
    std::mt19937 rng(3921);
    for (int i=3;i<argc;++i) {
        ggml_context * meta = nullptr;
        gguf_context * f = gguf_init_from_file(argv[i], {true, &meta});
        assert(f && meta);
        std::ifstream input(argv[i], std::ios::binary);
        for (int j=0; j<gguf_get_n_tensors(f); ++j) {
            const char * key = gguf_get_tensor_name(f, j);
            if (!need.erase(key)) continue;
            const auto * a = ggml_get_tensor(meta, key);
            assert(a && a->ne[2] == 512 && a->ne[3] == 1);
            const int64_t k = a->ne[0], m = a->ne[1];
            assert((k==768 && m==4096) || (k==4096 && m==768));
            auto * weights = ggml_init({1u<<20, nullptr, true});
            auto * w = ggml_new_tensor_3d(weights, a->type, k, m, 512);
            auto * buf = ggml_backend_alloc_ctx_tensors(weights, backend);
            assert(buf);
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            input.seekg(gguf_get_data_offset(f) + gguf_get_tensor_offset(f,j));
            std::vector<char> chunk(8u<<20);
            for (size_t off=0;off<ggml_nbytes(w);off+=chunk.size()) {
                const auto n = std::min(chunk.size(),ggml_nbytes(w)-off);
                input.read(chunk.data(), n);
                assert(input.good());
                ggml_backend_tensor_set(w, chunk.data(), off, n);
            }
            for (int n : {2, 3}) {
                auto * ctx = ggml_init({4u<<20, nullptr, true});
                auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, k==768 ? 1 : 10, n);
                auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 10, n);
                auto * out = ggml_mul_mat_id(ctx, w, x, ids);
                auto * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                auto * tmp = ggml_backend_alloc_ctx_tensors(ctx, backend);
                assert(tmp);
                std::vector<float> rows(ggml_nelements(x));
                for (auto & v:rows) v=float(int(rng()%2049)-1024)/512;
                std::vector<int> route(10*n);
                for (int t=0;t<n;t++) {
                    const int first = t%3==0 ? 502 : (rng()%512);
                    for (int r=0;r<10;r++) route[10*t+r]=(first+(t%3==0 ? r : r*53))%512;
                }
                std::vector<float> result(ggml_nelements(out), NAN);
                ggml_backend_tensor_set(x, rows.data(), 0, ggml_nbytes(x));
                ggml_backend_tensor_set(ids, route.data(), 0, ggml_nbytes(ids));
                ggml_backend_tensor_set(out, result.data(), 0, ggml_nbytes(out));
                assert(ggml_backend_graph_compute(backend,gf) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(out,result.data(),0,ggml_nbytes(out));
                assert(std::all_of(result.begin(),result.end(),[](float v){return std::isfinite(v);}));
                assert(std::any_of(result.begin(),result.end(),[](float v){return v!=0.f;}));
                fprintf(stderr,"%s %s %s %d %zu\n",argv[1],key,ggml_type_name(a->type),n,result.size());
                assert(fwrite(result.data(),sizeof(float),result.size(),stdout)==result.size());
                for (int repeat=0; repeat<8; repeat++) {
                    assert(ggml_backend_graph_compute_async(backend,gf) == GGML_STATUS_SUCCESS);
                }
                ggml_backend_synchronize(backend);
                std::vector<double> samples;
                for (int batch=0; batch<5; batch++) {
                    const auto begin = Clock::now();
                    for (int repeat=0; repeat<reps; repeat++) {
                        assert(ggml_backend_graph_compute_async(backend,gf) == GGML_STATUS_SUCCESS);
                    }
                    ggml_backend_synchronize(backend);
                    samples.push_back(std::chrono::duration<double, std::micro>(Clock::now()-begin).count()/reps);
                }
                std::sort(samples.begin(),samples.end());
                fprintf(stderr, "%s %s %.2f us per graph (median of 5 batches)\n",argv[1],key,samples[2]);
                // Test repeated IDs, negative IDs and a route to expert zero outside the timed region.
                for (int j=0; j<10*n; ++j) route[j] = j%6==0 ? -1 : (j%10)*37;
                route[1] = 0;
                ggml_backend_tensor_set(ids, route.data(), 0, ggml_nbytes(ids));
                assert(ggml_backend_graph_compute(backend,gf) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(out,result.data(),0,ggml_nbytes(out));
                for (int j=0; j<10*n; ++j) {
                    for (int r=0; r<m; ++r) {
                        assert(std::isfinite(result[j*m+r]));
                        if (route[j] < 0) assert(result[j*m+r]==0.0f);
                    }
                }
                assert(fwrite(result.data(),sizeof(float),result.size(),stdout)==result.size());
                ggml_backend_buffer_free(tmp);
                ggml_free(ctx);
            }
            ggml_backend_buffer_free(buf);
            ggml_free(weights);
        }
        ggml_free(meta);
        gguf_free(f);
    }
    assert(need.empty());
    ggml_backend_free(backend);
}
