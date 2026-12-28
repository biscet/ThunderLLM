// Run in separate processes with THUNDER_NEMO_INDEX_TILE and THUNDER_NEMO_INDEX_TOPK = 0 or 1.
// The two masks are explicit GGML inputs, independent of the model's THUNDER_NEMO_RANGE flag.
#include "ggml-cpp.h"
#include "ggml-nemo.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static bool check(ggml_backend_t backend, int kv, int nt, bool random_decode = false) {
    constexpr int d = 128, heads = 4, top = 2048;
    const bool cuda = std::strncmp(ggml_backend_name(backend), "CUDA", 4) == 0;
    auto fail = [&](const char * what, int row = -1, int col = -1) {
        std::fprintf(stderr, "FAIL %s kv=%d nt=%d row=%d col=%d\n", what, kv, nt, row, col);
        return false;
    };
    ggml_context_ptr ctx(ggml_init({4u << 20, nullptr, true}));
    if (!ctx) return fail("context");
    auto * c = ctx.get();
    auto * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, d, heads, nt);
    auto * k = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, d, 1, kv);
    auto * w = ggml_new_tensor_2d(c, GGML_TYPE_F32, heads, nt);
    auto * dense = ggml_new_tensor_2d(c, GGML_TYPE_F16, kv, nt);
    auto * range = ggml_new_tensor_2d(c, GGML_TYPE_I32, 4, nt);
    auto * a = ggml_lightning_indexer(c, q, k, w, dense);
    auto * b = ggml_lightning_indexer(c, q, k, w, range);
    auto * ia = ggml_top_k(c, a, top);
    auto * ib = ggml_top_k(c, b, top);
    auto * ma = ggml_nemo_compact_mask(c, dense, ia);
    auto * mb = ggml_top_k_mask(c, range, ib, nullptr, nullptr, nullptr);
    auto * graph = ggml_new_graph(c);
    ggml_build_forward_expand(graph, ma);
    ggml_build_forward_expand(graph, mb);
    std::vector<ggml_tensor *> slices;
    if (nt == 256) {
        const int half = nt/2;
        for (auto * mask : { dense, range }) {
            auto * part = ggml_nemo_index_slice(c, q, k, w, mask, half, half);
            slices.push_back(part);
            ggml_build_forward_expand(graph, part);
        }
    }
    for (auto * op : {a, b, ia, ib, ma, mb}) {
        if (!ggml_backend_supports_op(backend, op)) return fail(ggml_op_name(op->op));
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));
    if (!buf) return fail("allocation");

    std::mt19937 rng(4381);
    std::vector<float> qv(d*heads*nt), kvs(d*kv), wv(heads*nt);
    if (random_decode) {
        // The F16 mask uses the original vector kernel. Compare it bit
        // for bit with interval decode, including nonuniform Q8 scales.
        std::uniform_real_distribution<float> val(-1.0f, 1.0f);
        for (auto & v : qv) v = val(rng);
        for (auto & v : kvs) v = val(rng);
        for (auto & v : wv) v = val(rng);
    } else {
        // Small dyadic factors and a Q8 scale of 1/64 keep every FP32
        // product and sum exact even for a serial CPU reference.
        for (float & v : qv) v = (int(rng()%31) - 15)/16.f;
        for (float & v : kvs) v = (int(rng()%127) - 63)/64.f;
        for (size_t j = 0; j < kvs.size(); j += 32) kvs[j] = 127/64.f;
        for (float & v : wv) v = (int(rng()%7) - 3)/8.f;
        if (nt > 4) {
            std::fill_n(wv.begin() + 4*heads, heads, 0.f); // tie across every block
        }
    }
    std::vector<uint8_t> packed(ggml_nbytes(k));
    if (ggml_quantize_chunk(k->type, kvs.data(), packed.data(), 0, kv, d, nullptr) != packed.size()) {
        return fail("Q8_0");
    }
    const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);
    std::vector<ggml_fp16_t> mask(kv*nt, drop);
    std::vector<int32_t> spans(4*nt);
    const int ends[] = {1, top-1, top, top+1, kv};
    for (int i = 0; i < nt; ++i) {
        const int begin = nt == 1 ? 17 : 0;
        const int end = nt == 1 ? kv - 13 : nt >= 5 && i < 5 ? ends[i] : kv - nt + i + 1;
        spans[4*i] = begin;
        spans[4*i+1] = end;
        std::fill_n(mask.begin() + i*kv + begin, end - begin, ggml_fp32_to_fp16(0.f));
    }
    uint64_t input_tag = 14695981039346656037ULL;
    auto upload = [&](ggml_tensor * t, const auto & data) {
        const size_t n = ggml_nbytes(t);
        GGML_ASSERT(n == data.size()*sizeof(data[0]));
        const auto * bytes = reinterpret_cast<const unsigned char *>(data.data());
        for (size_t j = 0; j < n; ++j) input_tag = (input_tag ^ bytes[j])*1099511628211ULL;
        ggml_backend_tensor_set(t, bytes, 0, n);
    };
    upload(q, qv);
    upload(k, packed);
    upload(w, wv);
    upload(dense, mask);
    upload(range, spans);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return fail("compute");
    std::vector<float> sa(kv*nt), sb(kv*nt);
    std::vector<int32_t> xa(top*nt), xb(top*nt);
    std::vector<ggml_fp16_t> ya(top*nt), yb(top*nt);
    ggml_backend_tensor_get(a, sa.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_get(b, sb.data(), 0, ggml_nbytes(b));
    if (random_decode && std::memcmp(sa.data(), sb.data(), ggml_nbytes(a)) != 0) {
        return fail("FP32 score mismatch");
    }
    ggml_backend_tensor_get(ia, xa.data(), 0, ggml_nbytes(ia));
    ggml_backend_tensor_get(ib, xb.data(), 0, ggml_nbytes(ib));
    ggml_backend_tensor_get(ma, ya.data(), 0, ggml_nbytes(ma));
    ggml_backend_tensor_get(mb, yb.data(), 0, ggml_nbytes(mb));
    for (auto * slice : slices) {
        std::vector<float> vals(ggml_nelements(slice));
        ggml_backend_tensor_get(slice, vals.data(), 0, ggml_nbytes(slice));
        if (!std::equal(vals.begin(), vals.end(), sa.begin() + kv*(nt/2))) return fail("mask offset");
    }

    for (int i = 0; i < nt; ++i) {
        const float * row = sa.data() + i*kv;
        for (int j = 0; j < kv; ++j) {
            float ref = 0.f;
            if (j < spans[4*i] || j >= spans[4*i+1]) {
                ref = -INFINITY;
            } else if (random_decode) {
                if (!std::isfinite(row[j])) return fail("invalid score", i, j);
                continue;
            } else {
                for (int h = i*heads; h < (i+1)*heads; ++h) {
                    const float * query = qv.data() + h*d;
                    const float dot = std::inner_product(query, query + d, kvs.data() + j*d, 0.f);
                    ref += std::max(0.f, dot)*wv[h];
                }
            }
            if (row[j] != ref || sb[i*kv+j] != ref) return fail("indexer", i, j);
        }
        // Radix gather uses atomics. Check each mask against its original ID
        // before comparing the two unordered sets of selected positions.
        for (int j = i*top; j < (i+1)*top; ++j) {
            if (xa[j] < 0 || xa[j] >= kv || xb[j] < 0 || xb[j] >= kv) return fail("ID bounds", i, j%top);
            if (ya[j] != mask[i*kv+xa[j]] || yb[j] != mask[i*kv+xb[j]]) return fail("gather", i, j%top);
        }
        auto * p = xa.data() + i*top;
        auto * r = xb.data() + i*top;
        std::sort(p, p+top);
        std::sort(r, r+top);
        if (!std::equal(p, p+top, r) || std::adjacent_find(p, p+top) != p+top) return fail("top-k set", i);
        // CUDA takes lower IDs at the threshold. CPU partial_sort permits any tie.
        auto better = [&](int x, int y) { return row[x] == row[y] ? cuda && x < y : row[x] > row[y]; };
        const int worst = *std::max_element(p, p+top, better);
        for (int j = 0, t = 0; j < kv; ++j) {
            if (t < top && p[t] == j) ++t;
            else if (better(j, worst)) return fail("missing winner", i, j);
        }
    }
    std::printf("PASS kv=%d nt=%d scores=%d selected=%d inputs=%016llx\n",
                kv, nt, kv*nt, top*nt, (unsigned long long) input_tag);
    return true;
}

int main(int argc, char ** argv) {
    const char * dev = argc > 1 ? argv[1] : "CUDA1";
    ggml_backend_ptr backend(ggml_backend_init_by_name(dev, nullptr));
    if (!backend) {
        std::fprintf(stderr, "Cannot open backend %s\n", dev);
        return 2;
    }
    auto flag = [](const char * key) { const char * v = std::getenv(key); return v ? v : "unset"; };
    std::printf("%s tile=%s topk=%s pair=%s fast=%s stride=%s\n", ggml_backend_name(backend.get()),
                flag("THUNDER_NEMO_INDEX_TILE"), flag("THUNDER_NEMO_INDEX_TOPK"),
                flag("THUNDER_NEMO_INDEX_PAIR"), flag("THUNDER_NEMO_INDEX_FAST"), flag("THUNDER_NEMO_INDEX_STRIDE"));
    if (std::strncmp(dev, "CUDA", 4) == 0) {
        // The last radix tile contains exactly one float4.
        if (!check(backend.get(), 8196, 3, true)) return 1;
        for (int nt : { 1, 2, 3 }) {
            if (std::strcmp(flag("THUNDER_NEMO_INDEX_STRIDE"), "1") == 0 && !check(backend.get(), 261888, nt, true)) return 1;
            if (!check(backend.get(), 8449, nt, true) || !check(backend.get(), 262144, nt, true)) return 1;
        }
    }
    return check(backend.get(), 8192, 1) && check(backend.get(), 262144, 2) &&
           check(backend.get(), 8449, 3) && check(backend.get(), 8449, 7) && check(backend.get(), 8449, 8) &&
           check(backend.get(), 8192, 17) && check(backend.get(), 8449, 256) && check(backend.get(), 262144, 16) ? 0 : 1;
}
