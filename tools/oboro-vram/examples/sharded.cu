// Usage: sharded <dev_a> <dev_b> [total_MiB [first_MiB]]
// CUDA ordinals follow CUDA_VISIBLE_DEVICES. The default is 80 + 48 MiB.
// With only total_MiB specified, the second device takes any odd MiB.
#include "ovr.h"
#include <cuda_runtime.h>

#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using Word = unsigned long long;
static_assert(sizeof(Word) == 8 && sizeof(size_t) == 8, "Requires 64-bit CUDA");
constexpr size_t MiB = size_t(1) << 20;
constexpr size_t reserve = 1024 * MiB;
constexpr size_t left_words = 3;
constexpr size_t probe_words = 8;
constexpr unsigned blocks = 512;
constexpr unsigned threads = 256;

struct Counts {
    Word checked;
    Word wrong;
};

// Use absolute word indices: even the part beyond 32 GiB has distinct values.
__host__ __device__ Word pattern(size_t index) {
    return 0x9e3779b97f4a7c15ULL ^ static_cast<Word>(index);
}

__global__ void fill_shard(Word *data, size_t start, size_t words) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < words; i += stride) {
        data[i] = pattern(start + i);
    }
}

__global__ void check_shard(const Word *data, size_t start, size_t words,
                            size_t probe_start, Counts *result) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    Word checked = 0, wrong = 0;
    for (size_t i = tid; i < words; i += stride) {
        const size_t global = start + i;
        Word expected = pattern(global);
        if (global >= probe_start && global - probe_start < probe_words) {
            expected = ~expected;
        }
        wrong += data[i] != expected;
        ++checked;
    }
    atomicAdd(&result->checked, checked);
    if (wrong) atomicAdd(&result->wrong, wrong);
}

void check_cuda(cudaError_t status, const char *op) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(op) + " failed: " + cudaGetErrorString(status));
    }
}

void check_ovr(int status, const char *op) {
    if (status != 0) {
        const char *message = ovr_error();
        throw std::runtime_error(std::string(op) + " failed: " + (message ? message : "unknown error"));
    }
}

#define CUDA_CALL(expr) check_cuda((expr), #expr)
#define OVR_CALL(expr) check_ovr((expr), #expr)

size_t decimal(const char *text, size_t limit) {
    if (!text || !*text) throw std::invalid_argument("Empty numeric argument");
    size_t value = 0;
    for (const char *p = text; *p; ++p) {
        if (*p < '0' || *p > '9') throw std::invalid_argument("Expected unsigned decimal integers");
        const unsigned digit = unsigned(*p - '0');
        if (value > limit / 10 || (value == limit / 10 && digit > limit % 10)) {
            throw std::invalid_argument("Numeric argument out of range");
        }
        value = value * 10 + digit;
    }
    return value;
}

struct Shard {
    int device = -1;
    cudaStream_t stream = nullptr;
    Counts *counts = nullptr;
    Word *data = nullptr;
    size_t start = 0, words = 0;

    void prepare(int id, size_t needed) {
        device = id;
        CUDA_CALL(cudaSetDevice(device));
        CUDA_CALL(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CALL(cudaMalloc(reinterpret_cast<void **>(&counts), sizeof(Counts)));
        CUDA_CALL(cudaMemsetAsync(counts, 0, sizeof(Counts), stream));
        size_t available = 0, capacity = 0;
        CUDA_CALL(cudaMemGetInfo(&available, &capacity));
        if (available < reserve || needed > available - reserve) {
            throw std::runtime_error("CUDA " + std::to_string(id) + " has " +
                                     std::to_string(available / MiB) + " MiB free, needs " +
                                     std::to_string(needed / MiB) + " MiB plus 1024 MiB reserved");
        }
    }

    void bind(ovr_buffer *buffer, unsigned index, size_t expected_offset, size_t expected_bytes) {
        int id = -1;
        size_t offset = 0, bytes = 0;
        void *ptr = nullptr;
        OVR_CALL(ovr_shard(buffer, index, &id, &ptr, &offset, &bytes));
        if (id != device || !ptr || offset != expected_offset || bytes != expected_bytes) {
            throw std::runtime_error("Unexpected shard layout");
        }
        data = static_cast<Word *>(ptr);
        start = offset / sizeof(Word);
        words = bytes / sizeof(Word);
        std::printf("CUDA %d: offset %zu MiB, length %zu MiB\n", device, offset / MiB, bytes / MiB);
    }
};

void exercise(ovr_buffer *buffer, Shard (&gpu)[2], size_t first_bytes) {
    // Both independent streams receive work before the host waits on either.
    // Bridge calls stay on the submitting thread and outside the kernels.
    for (auto &g : gpu) {
        CUDA_CALL(cudaSetDevice(g.device));
        fill_shard<<<blocks, threads, 0, g.stream>>>(g.data, g.start, g.words);
        CUDA_CALL(cudaGetLastError());
    }
    for (auto &g : gpu) {
        CUDA_CALL(cudaSetDevice(g.device));
        CUDA_CALL(cudaStreamSynchronize(g.stream));
    }

    // A single logical read and write span 24 bytes on A and 40 on B.
    // Both shards contain at least one MiB, so the probe stays inside.
    const size_t probe = first_bytes / sizeof(Word) - left_words;
    const size_t offset = probe * sizeof(Word);
    std::array<Word, probe_words> values{}, after{};
    const size_t length = values.size() * sizeof(Word);
    OVR_CALL(ovr_read(buffer, offset, values.data(), length));
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i] != pattern(probe + i)) throw std::runtime_error("Boundary read mismatch");
        values[i] = ~values[i];
    }
    OVR_CALL(ovr_write(buffer, offset, values.data(), length));
    OVR_CALL(ovr_read(buffer, offset, after.data(), length));
    if (after != values) throw std::runtime_error("Boundary write mismatch");

    for (auto &g : gpu) {
        CUDA_CALL(cudaSetDevice(g.device));
        check_shard<<<blocks, threads, 0, g.stream>>>(g.data, g.start, g.words, probe, g.counts);
        CUDA_CALL(cudaGetLastError());
    }
    bool valid = true;
    for (auto &g : gpu) {
        CUDA_CALL(cudaSetDevice(g.device));
        CUDA_CALL(cudaStreamSynchronize(g.stream));
        Counts result{};
        CUDA_CALL(cudaMemcpy(&result, g.counts, sizeof(result), cudaMemcpyDeviceToHost));
        std::printf("CUDA %d: %llu words checked, %llu mismatches\n",
                    g.device, result.checked, result.wrong);
        if (result.checked != g.words || result.wrong) valid = false;
    }
    if (!valid) throw std::runtime_error("Full-buffer verification failed");
}
} // namespace

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5) {
        std::fprintf(stderr, "Usage: %s <dev_a> <dev_b> [total_MiB [first_MiB]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    ovr_bridge *bridge = nullptr;
    ovr_buffer *buffer = nullptr;
    Shard gpu[2];
    bool ok = false;
    try {
        const int a = static_cast<int>(decimal(argv[1], INT_MAX));
        const int b = static_cast<int>(decimal(argv[2], INT_MAX));
        constexpr size_t max_mib = std::numeric_limits<size_t>::max() / MiB;
        const size_t total = argc >= 4 ? decimal(argv[3], max_mib) : 128;
        const size_t first = argc == 5 ? decimal(argv[4], max_mib) : (argc == 4 ? total / 2 : 80);
        if (a == b) throw std::invalid_argument("Two different CUDA devices are required");
        if (first == 0 || first >= total) throw std::invalid_argument("Require 0 < first_MiB < total_MiB");
        const size_t bytes = total * MiB;
        const size_t split = first * MiB;
        int count = 0;
        CUDA_CALL(cudaGetDeviceCount(&count));
        if (a >= count || b >= count) throw std::invalid_argument("CUDA ordinal is not visible");
        OVR_CALL(ovr_create(&bridge, a, b, 0, 0, OVR_AUTO));
        // Allocate the streams and counters before the bridge checks free space.
        gpu[0].prepare(a, split);
        gpu[1].prepare(b, bytes - split);
        OVR_CALL(ovr_alloc(bridge, &buffer, bytes, split, reserve));
        if (ovr_size(buffer) != bytes) throw std::runtime_error("Unexpected logical buffer size");
        gpu[0].bind(buffer, 0, 0, split);
        gpu[1].bind(buffer, 1, split, bytes - split);
        exercise(buffer, gpu, split);
        ok = true;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "sharded: %s\n", error.what());
    }

    // Also drain a partially submitted pair if a launch on the other GPU failed.
    for (auto &g : gpu) {
        if (!g.stream) continue;
        if (cudaSetDevice(g.device) != cudaSuccess) {
            ok = false;
            continue;
        }
        if (cudaStreamSynchronize(g.stream) != cudaSuccess) ok = false;
        if (g.counts && cudaFree(g.counts) != cudaSuccess) ok = false;
        if (cudaStreamDestroy(g.stream) != cudaSuccess) ok = false;
    }
    if (buffer && ovr_free(buffer) != 0) ok = false;
    if (bridge && ovr_destroy(bridge) != 0) ok = false;
    if (!ok) return EXIT_FAILURE;
    std::puts("PASS: verified the boundary and every word on both GPUs");
    return EXIT_SUCCESS;
}
