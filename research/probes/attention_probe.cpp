// Operator-level bitwise and timing comparison for Qwen's SM70 D256 graph.
// Run different binaries in separate processes so opt-in dispatch is latched
// correctly.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static uint32_t next(uint32_t &value) {
  value ^= value << 13;
  value ^= value >> 17;
  value ^= value << 5;
  return value;
}

static void fill_f16(ggml_tensor *tensor, uint32_t seed) {
  std::vector<uint16_t> chunk(1 << 20);
  const size_t count = ggml_nelements(tensor);
  for (size_t offset = 0; offset < count; offset += chunk.size()) {
    const size_t n = std::min(chunk.size(), count - offset);
    for (size_t i = 0; i < n; ++i) {
      const uint32_t x = next(seed);
      // Uniform exponent from [11,14], random sign and all 10 mantissa bits.
      chunk[i] = (x & 0x8000) | ((11 + ((x >> 16) & 3)) << 10) | (x & 1023);
    }
    ggml_backend_tensor_set(tensor, chunk.data(), offset * sizeof(uint16_t),
                            n * sizeof(uint16_t));
  }
}

struct Case {
  int rows;
  ggml_tensor *q_storage;
  ggml_tensor *mask;
  ggml_tensor *out;
  ggml_cgraph *graph;
};

static void initialize_case(const Case &c, int kv) {
  uint32_t seed = 0xf031d37u;
  std::vector<float> q(ggml_nelements(c.q_storage));
  for (float &x : q) {
    x = (int(next(seed) & 0xffff) - 32768) / 8192.0f;
  }
  ggml_backend_tensor_set(c.q_storage, q.data(), 0, q.size() * sizeof(float));
  std::vector<int32_t> mask(4 * c.rows);
  for (int i = 0; i < c.rows; ++i) {
    // Different causal limits and an excluded middle span exercise per-row
    // addressing.
    mask[4 * i + 0] = 0;
    mask[4 * i + 1] = kv - 1024;
    mask[4 * i + 2] = kv - 767;
    mask[4 * i + 3] = kv - c.rows + 1 + i;
  }
  if (c.mask->type == GGML_TYPE_I32) {
    ggml_backend_tensor_set(c.mask, mask.data(), 0,
                            mask.size() * sizeof(int32_t));
  } else {
    std::vector<uint16_t> dense(kv);
    for (int i = 0; i < c.rows; ++i) {
      for (int key = 0; key < kv; ++key) {
        const bool visible = key < mask[4 * i + 1] ||
                             (key >= mask[4 * i + 2] && key < mask[4 * i + 3]);
        dense[key] = visible ? 0 : 0xfc00u;
      }
      ggml_backend_tensor_set(c.mask, dense.data(),
                              size_t(i) * kv * sizeof(uint16_t),
                              kv * sizeof(uint16_t));
    }
  }
}

static void evaluate(ggml_backend_t backend, const Case &c,
                     const std::filesystem::path &dest, int reps) {
  std::vector<double> samples;
  for (int i = -1; i < reps; ++i) {
    const auto start = std::chrono::steady_clock::now();
    if (ggml_backend_graph_compute(backend, c.graph) != GGML_STATUS_SUCCESS) {
      throw std::runtime_error("CUDA graph failed");
    }
    ggml_backend_synchronize(backend);
    const auto stop = std::chrono::steady_clock::now();
    if (i >= 0)
      samples.push_back(
          std::chrono::duration<double, std::milli>(stop - start).count());
  }
  std::vector<float> value(ggml_nelements(c.out));
  ggml_backend_tensor_get(c.out, value.data(), 0, value.size() * sizeof(float));
  const size_t nonfinite = std::count_if(
      value.begin(), value.end(), [](float x) { return !std::isfinite(x); });
  if (nonfinite)
    throw std::runtime_error("nonfinite attention output");
  std::ofstream out(dest / ("rows-" + std::to_string(c.rows) + ".f32"),
                    std::ios::binary);
  out.write(reinterpret_cast<const char *>(value.data()),
            value.size() * sizeof(float));
  out.close();
  if (!out)
    throw std::runtime_error("failed to save output");
  std::cout << "{\"rows\":" << c.rows << ",\"elements\":" << value.size()
            << ",\"nonfinite\":" << nonfinite << ",\"milliseconds\":[";
  for (size_t i = 0; i < samples.size(); ++i)
    std::cout << (i > 0 ? "," : "") << std::fixed << std::setprecision(4)
              << samples[i];
  std::cout << "]}" << std::endl;
}

int main(int argc, char **argv) try {
  if (argc != 3 && argc != 4) {
    std::cerr << "attention-probe KV_PADDED OUTPUT_DIR "
                 "[prefill|dense|wide|wide-dense]\n";
    return 2;
  }
  size_t used = 0;
  const int kv = std::stoi(argv[1], &used);
  if (argv[1][used])
    return 2;
  if (kv < 2048 || kv > 131072 || kv % 256 != 0)
    return 2;
  const bool prefill = argc == 4 && std::string(argv[3]) == "prefill";
  const std::string mode = argc == 4 ? argv[3] : "";
  const bool wide = mode == "wide" || mode == "wide-dense";
  const bool dense = mode == "dense" || mode == "wide-dense";
  if (argc == 4 && !prefill && !dense && !wide)
    return 2;
  const std::filesystem::path dest(argv[2]);
  if (ggml_backend_cuda_get_device_count() != 1)
    throw std::runtime_error("expose exactly one CUDA device");
  if (!std::filesystem::create_directory(dest))
    throw std::runtime_error("use a new output directory");
  ggml_backend_t backend = ggml_backend_cuda_init(0);
  if (!backend)
    throw std::runtime_error("cannot initialize CUDA backend");
  ggml_context *ctx = ggml_init({4 << 20, nullptr, true});
  constexpr int d = 256, heads = 24, kv_heads = 4;
  auto storage = [&](ggml_type type, int nhead, int ntoken) {
    return ggml_new_tensor_4d(ctx, type, d, nhead, ntoken, 1);
  };
  auto *ks = storage(GGML_TYPE_F16, kv_heads, kv);
  auto *vs = storage(GGML_TYPE_F16, kv_heads, kv);
  auto *k = ggml_permute(ctx, ks, 0, 2, 1, 3);
  auto *v = ggml_permute(ctx, vs, 0, 2, 1, 3);
  const std::vector<int> shapes = prefill
                                      ? std::vector<int>{128, 256, 512}
                                      : (wide ? std::vector<int>{5, 6, 7, 8}
                                              : std::vector<int>{1, 2, 3, 4});
  std::vector<Case> cases;
  for (const int rows : shapes) {
    auto *qs = storage(GGML_TYPE_F32, heads, rows);
    auto *q = ggml_permute(ctx, qs, 0, 2, 1, 3);
    auto *mask = ggml_new_tensor_2d(ctx, dense ? GGML_TYPE_F16 : GGML_TYPE_I32,
                                    dense ? kv : 4, rows);
    auto *out = ggml_flash_attn_ext(ctx, q, k, v, mask,
                                    1.0f / std::sqrt(float(d)), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    auto *graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, out);
    cases.push_back({rows, qs, mask, out, graph});
  }
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  if (!buffer)
    throw std::runtime_error("cannot allocate attention tensors");
  fill_f16(ks, 0x1d5e3457u);
  fill_f16(vs, 0x531f9423u);
  for (const Case &c : cases) {
    initialize_case(c, kv);
    evaluate(backend, c, dest, prefill ? 2 : 5);
  }
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  ggml_backend_free(backend);
} catch (const std::exception &e) {
  std::cerr << "attention probe failed: " << e.what() << std::endl;
  return 1;
}
