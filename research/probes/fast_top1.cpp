#include "server-fast-top1.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct token_data {
  int id;
  float logit;
  float probability;
};

static void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

static uint32_t bits(float value) {
  uint32_t raw;
  std::memcpy(&raw, &value, sizeof raw);
  return raw;
}

// This reproduces the reference get_token_probabilities(raw logits, 1) and its
// caller's sampled-token lookup, including the allocation and both float loops.
static server_raw_top1_probs reference(const std::vector<float> &logits,
                                       int sampled) {
  std::vector<token_data> cur(logits.size());
  for (size_t i = 0; i < cur.size(); ++i)
    cur[i] = {static_cast<int>(i), logits[i], 0.0f};
  std::partial_sort(cur.begin(), cur.begin() + 1, cur.end(),
                    [](const token_data &a, const token_data &b) {
                      return a.logit > b.logit;
                    });
  const float max_l = cur[0].logit;
  float sum = 0.0f;
  for (auto &t : cur) {
    t.probability = expf(t.logit - max_l);
    sum += t.probability;
  }
  for (auto &t : cur)
    t.probability /= sum;
  const auto sampled_row =
      std::find_if(cur.begin(), cur.end(), [sampled](const token_data &row) {
        return row.id == sampled;
      });
  return {cur.front().id, cur.front().probability, sampled_row->probability};
}

static int compare(const std::vector<float> &logits,
                   const std::vector<int> &sampled) {
  for (int id : sampled) {
    const auto a = reference(logits, id);
    server_raw_top1_probs b;
    require(
        server_raw_top1(logits.data(), static_cast<int>(logits.size()), id, b),
        "fast path unexpectedly declined");
    require(a.top_id == b.top_id, "top1 ID mismatch");
    require(bits(a.top_prob) == bits(b.top_prob),
            "top1 probability bit mismatch");
    require(bits(a.sampled_prob) == bits(b.sampled_prob),
            "sampled probability bit mismatch");
  }
  return static_cast<int>(sampled.size());
}

using rows_type = std::vector<std::vector<float>>;

static void load_rows(const std::string &path, rows_type &rows) {
  std::ifstream in(path, std::ios::binary);
  auto read = [&in](void *data, size_t size) {
    in.read(static_cast<char *>(data), static_cast<std::streamsize>(size));
    require(static_cast<bool>(in), "short TLMCOR1 record");
  };
  char magic[8];
  read(magic, sizeof magic);
  require(std::memcmp(magic, "TLMCOR1\0", 8) == 0,
          "incorrect logits file magic");
  int32_t hdr[5];
  read(hdr, sizeof hdr);
  require(hdr[0] == 2 && hdr[1] == 32 && hdr[2] == 248320,
          "wrong dataset dimensions");
  for (int i = 0; i < hdr[0] * hdr[1]; ++i) {
    int32_t meta[3];
    read(meta, sizeof meta);
    rows.emplace_back(hdr[2]);
    read(rows.back().data(), rows.back().size() * sizeof(float));
  }
  require(in.peek() == std::char_traits<char>::eof(), "unparsed data");
}

static volatile uint64_t sink = 0;

static double time_rows(const rows_type &rows, bool use_fast) {
  const auto begin = std::chrono::steady_clock::now();
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto &row = rows[i];
    const int sampled = static_cast<int>((i * 4999) % row.size());
    server_raw_top1_probs result;
    if (use_fast) {
      require(server_raw_top1(row.data(), static_cast<int>(row.size()), sampled,
                              result),
              "benchmark unexpectedly declined");
    } else {
      result = reference(row, sampled);
    }
    sink += bits(result.sampled_prob) + static_cast<uint64_t>(result.top_id) +
            bits(result.top_prob);
  }
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now() - begin)
             .count() /
         rows.size();
}

int main(int argc, char **argv) {
  try {
    server_raw_top1_probs probe;
    float zero = 0;
    if (!server_raw_top1(&zero, 1, 0, probe)) {
      std::cerr << "Fast top-1 unsupported on this build" << std::endl;
      return 77;
    }
    int synthetic_checks = 0, real_checks = 0;
    const std::vector<std::vector<float>> small = {
        {0},
        {-0.0f, +0.0f, -0.0f},
        {0, 4, 2, 4, -1, 6, 6, 3, 9},
        {4, 3, 2, 1, -30},
        {-40, -20, -3, 0, 1, 7, 12},
        {-1000, 1000, 0, 1000},
        {-std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
         0},
        {1, std::nextafter(1.0f, 2.0f), 1, std::nextafter(1.0f, 2.0f)}};
    for (const auto &row : small) {
      std::vector<int> choices(row.size());
      std::iota(choices.begin(), choices.end(), 0);
      synthetic_checks += compare(row, choices);
    }
    for (float edge : {-17.0f, -16.635532333f, -16.0f}) {
      std::vector<float> row(248320, edge);
      row[0] = 0.0f;
      for (size_t i = 1; i < row.size(); i += 2)
        row[i] = std::nextafter(edge, 0.0f);
      synthetic_checks += compare(row, {0, 1, 2, 2461, 248319});
    }
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> val(-60, 50);
    for (int size : {2, 3, 13, 127, 1003, 248320}) {
      std::vector<float> row(size);
      for (float &x : row)
        x = val(rng) * 0.1375f;
      synthetic_checks += compare(row, {0, size / 4, size / 2, size - 1});
    }
    server_raw_top1_probs ignored;
    const float ordinary = 0.0f;
    const std::vector<float> invalid = {
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()};
    int fallback_checks = 0;
    for (float x : invalid) {
      const float row[] = {0.0f, x, 1.0f};
      require(!server_raw_top1(row, 3, 0, ignored),
              "nonfinite path should use generic operation");
      ++fallback_checks;
    }
    for (int chosen : {-1, 1}) {
      require(!server_raw_top1(&ordinary, 1, chosen, ignored),
              "invalid sampled ID");
      ++fallback_checks;
    }
    require(!server_raw_top1(nullptr, 1, 0, ignored), "null row");
    ++fallback_checks;
    require(!server_raw_top1(&ordinary, 0, 0, ignored), "empty row");
    ++fallback_checks;

    const int saved_round = std::fegetround();
    require(std::fesetround(FE_UPWARD) == 0, "could not change rounding mode");
    require(!server_raw_top1(&ordinary, 1, 0, ignored),
            "other rounding mode should use the generic path");
    require(std::fesetround(saved_round) == 0,
            "could not restore rounding mode");
    ++fallback_checks;

    rows_type rows;
    for (int i = 1; i < argc; ++i)
      load_rows(argv[i], rows);
    for (size_t k = 0; k < rows.size(); ++k) {
      const auto &row = rows[k];
      const int best = static_cast<int>(
          std::max_element(row.begin(), row.end()) - row.begin());
      real_checks +=
          compare(row, {0, 1, best, (best + 1) % 248320,
                        static_cast<int>((k * 7919) % 248320), 248319});
    }

    std::cout
        << std::fixed << std::setprecision(4)
        << "{\"real_rows\":" << rows.size()
        << ",\"vocab\":248320,\"real_comparisons\":" << real_checks
        << ",\"synthetic_comparisons\":" << synthetic_checks
        << ",\"fallback_checks\":" << fallback_checks
        << ",\"id_mismatches\":0,\"probability_bit_mismatches\":0,\"blocks\":[";
    for (int block = 0; block < 4 && !rows.empty(); ++block) {
      double ref, fast;
      if (block == 0 || block == 3) {
        ref = time_rows(rows, false);
        fast = time_rows(rows, true);
      } else {
        fast = time_rows(rows, true);
        ref = time_rows(rows, false);
      }
      if (block)
        std::cout << ",";
      std::cout << "{\"order\":\""
                << ((block == 0 || block == 3) ? "reference-fast"
                                               : "fast-reference")
                << "\",\"reference_us_per_row\":" << ref
                << ",\"fast_us_per_row\":" << fast
                << ",\"speed_ratio\":" << ref / fast << "}";
    }
    std::cout << "],\"sink\":" << sink << "}\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
