#include "ovr.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <stdexcept>
#include <vector>
#include <cstdint>
#include <cstdlib>

using Clock = std::chrono::steady_clock;
constexpr size_t MiB = 1ull << 20;
using u8 = unsigned char;
static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
static void ok(int e) {
    if (e) throw std::runtime_error(ovr_error());
}
struct Gpu {
    int dev = -1;
    u8 *src = nullptr, *dst = nullptr;
    cudaStream_t stream = nullptr;
    void init(int id, size_t n, const std::vector<u8> &v) {
        dev = id;
        check(cudaSetDevice(dev));
        size_t free = 0, all = 0;
        check(cudaMemGetInfo(&free, &all));
        if (free < 2 * n + 768 * MiB) throw std::runtime_error("Need 768 MiB headroom per GPU");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaMalloc((void **)&src, n));
        check(cudaMalloc((void **)&dst, n));
        check(cudaMemcpyAsync(src, v.data(), n, cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
    }
    void clear(size_t n) {
        check(cudaSetDevice(dev));
        check(cudaMemsetAsync(dst, 0x3c, n, stream));
        check(cudaStreamSynchronize(stream));
    }
    void verify(const std::vector<u8> &expected, size_t n) {
        check(cudaSetDevice(dev));
        std::vector<u8> host(n);
        check(cudaMemcpyAsync(host.data(), dst, n, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        if (memcmp(expected.data(), host.data(), n)) throw std::runtime_error("Transfer mismatch");
    }
    ~Gpu() {
        if (dev >= 0) {
            cudaSetDevice(dev);
            if (stream) cudaStreamSynchronize(stream);
            if (src) cudaFree(src);
            if (dst) cudaFree(dst);
            if (stream) cudaStreamDestroy(stream);
        }
    }
};
struct Bridge {
    ovr_bridge *b = nullptr;
    ~Bridge() {
        if (b) ovr_destroy(b);
    }
};
struct Pinned {
    void *p = nullptr;
    ~Pinned() {
        if (p) cudaFreeHost(p);
    }
};
struct Config {
    const char *name;
    int route;
    size_t chunk;
    unsigned depth;
};
int main(int argc, char **argv) try {
    if (argc != 4) throw std::runtime_error("usage: ovr-bench DEV_A DEV_B sweep|full|quick");
    const int a = std::stoi(argv[1]), b = std::stoi(argv[2]);
    const std::string mode = argv[3];
    if (a < 0 || b < 0 || a == b || (mode != "sweep" && mode != "full" && mode != "quick"))
        throw std::runtime_error("Invalid arguments");
    const bool sweep = mode == "sweep";
    const size_t max = mode == "quick" ? 32 * MiB : (sweep ? 64 * MiB : 256 * MiB);
    std::vector<size_t> sizes = {4096, 65536, MiB, 8 * MiB, max};
    if (sweep) sizes = {max};
    if (mode == "full") sizes.insert(sizes.end() - 1, 64 * MiB);
    std::vector<Config> configs;
    if (sweep) {
        for (unsigned depth : {2u, 3u, 4u})
            for (size_t kb : {64, 128, 256, 512, 1024, 2048, 4096, 8192})
                configs.push_back({"pipeline", OVR_PIPELINE, kb * 1024, depth});
    } else {
        configs = {{"serial", -1, 0, 0},
                   {"cuda_peer_async", -2, 0, 0},
                   {"auto", OVR_AUTO, 0, 0},
                   {"pipeline", OVR_PIPELINE, 0, 0},
                   {"duplex", OVR_AUTO, 0, 0}};
    }
    Gpu g[2];
    std::vector<u8> host[2];
    for (int i = 0; i < 2; ++i) {
        host[i].resize(max);
        uint32_t x = 333 + i;
        for (auto &c : host[i]) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            c = static_cast<u8>(x);
        }
        g[i].init(i ? b : a, max, host[i]);
    }
    for (int i = 0; i < 2; i++) {
        int flag = 0;
        check(cudaDeviceCanAccessPeer(&flag, g[i].dev, g[1 - i].dev));
        fprintf(stderr, "%d -> %d peer_access=%d\n", g[i].dev, g[1 - i].dev, flag);
    }
    puts("mode,source,destination,bytes_per_direction,chunk_bytes,slots,pinned_bytes,repetitions,"
         "median_us,p10_us,p90_us,GB_s,verified");
    for (auto cfg : configs) {
        Bridge br;
        Pinned pin;
        if (cfg.route >= 0) ok(ovr_create(&br.b, a, b, cfg.chunk, cfg.depth, cfg.route));
        if (cfg.route == -1) check(cudaHostAlloc(&pin.p, max, cudaHostAllocPortable));
        const bool both = std::string(cfg.name) == "duplex";
        for (size_t n : sizes)
            for (int i = 0; i < (both ? 1 : 2); ++i) {
                auto &s = g[i];
                auto &d = g[1 - i];
                auto run = [&]() {
                    if (cfg.route == -1) {
                        check(cudaSetDevice(s.dev));
                        check(cudaMemcpyAsync(pin.p, s.src, n, cudaMemcpyDeviceToHost, s.stream));
                        check(cudaStreamSynchronize(s.stream));
                        check(cudaSetDevice(d.dev));
                        check(cudaMemcpyAsync(d.dst, pin.p, n, cudaMemcpyHostToDevice, d.stream));
                        check(cudaStreamSynchronize(d.stream));
                    } else if (cfg.route == -2) {
                        check(cudaSetDevice(d.dev));
                        check(cudaMemcpyPeerAsync(d.dst, d.dev, s.src, s.dev, n, d.stream));
                        check(cudaStreamSynchronize(d.stream));
                    } else if (both) {
                        // Independent streams: writes to d.dst must not serialize reads of d.src.
                        ok(ovr_submit(br.b, d.dst, s.src, n, s.stream, nullptr));
                        ok(ovr_submit(br.b, s.dst, d.src, n, d.stream, nullptr));
                        ok(ovr_sync(br.b));
                    } else
                        ok(ovr_copy(br.b, d.dst, s.src, n));
                };
                run();
                run();
                d.clear(n);
                if (both) s.clear(n);
                const int reps = sweep ? 5
                                       : (n >= 128 * MiB  ? 5
                                          : n >= 16 * MiB ? 7
                                          : n >= MiB      ? 15
                                                          : 101);
                std::vector<double> samples;
                for (int j = 0; j < reps; ++j) {
                    auto t = Clock::now();
                    run();
                    samples.push_back(
                        std::chrono::duration<double, std::micro>(Clock::now() - t).count());
                }
                d.verify(host[i], n);
                if (both) s.verify(host[1 - i], n);
                std::sort(samples.begin(), samples.end());
                const double us = samples[reps / 2];
                std::printf("%s,%d,%d,%zu,%zu,%u,%zu,%d,%.3f,%.3f,%.3f,%.5f,1\n", cfg.name, s.dev,
                            d.dev, n, cfg.chunk, cfg.depth,
                            br.b    ? ovr_pinned_bytes(br.b)
                            : pin.p ? max
                                    : 0,
                            reps, us, samples[reps / 10], samples[9 * reps / 10],
                            (both ? 2. : 1.) * n / (1000. * us));
                std::fflush(stdout);
            }
        if (br.b) {
            auto *h = br.b;
            br.b = nullptr;
            ok(ovr_destroy(h));
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "benchmark failed: %s\n", e.what());
    return 1;
}
