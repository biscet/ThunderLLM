#include "ovr.h"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using Byte = unsigned char;
using Bytes = std::vector<Byte>;
constexpr size_t chunk = 32771;
constexpr size_t MiB = 1024 * 1024;
unsigned checks = 0;

[[noreturn]] void fail(int line, const std::string &message) {
    throw std::runtime_error("transport.cpp:" + std::to_string(line) + " " + message);
}
#define REQUIRE(x) do { if (!(x)) fail(__LINE__, #x); } while (0)
#define CUDA(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) \
    fail(__LINE__, std::string(#x) + " " + cudaGetErrorString(e_)); } while (0)

int current() {
    int dev = -1;
    CUDA(cudaGetDevice(&dev));
    return dev;
}

template<class Fn>
void status(Fn call, bool success, int line, const char *what) {
    const int before = current();
    const int rc = call();
    const char *why = rc ? ovr_error() : nullptr;
    std::string message = why ? why : "";
    if (current() != before) fail(line, std::string(what) + " changed current device");
    if (success && rc) fail(line, std::string(what) + " failed: " + message);
    if (!success && !rc) fail(line, std::string(what) + " unexpectedly succeeded");
    if (rc && message.empty()) fail(line, std::string(what) + " returned no diagnostic");
    ++checks;
}
#define OK(x) status([&] { return (x); }, true, __LINE__, #x)
#define REJECT(x) status([&] { return (x); }, false, __LINE__, #x)

struct Device {
    int saved = current();
    explicit Device(int d) { CUDA(cudaSetDevice(d)); }
    ~Device() { cudaSetDevice(saved); }
};

struct GPU {
    int dev;
    Byte *p = nullptr;
    size_t n;
    GPU(int d, size_t count) : dev(d), n(count) {
        Device use(d);
        CUDA(cudaMalloc(reinterpret_cast<void **>(&p), n));
    }
    GPU(const GPU &) = delete;
    ~GPU() {
        int old = -1;
        cudaGetDevice(&old);
        cudaSetDevice(dev);
        cudaFree(p);
        cudaSetDevice(old);
    }
    void put(const Bytes &src) {
        REQUIRE(src.size() == n);
        Device use(dev);
        CUDA(cudaMemcpy(p, src.data(), n, cudaMemcpyHostToDevice));
        CUDA(cudaStreamSynchronize(nullptr));
    }
    void check(const Bytes &expected) const {
        REQUIRE(expected.size() == n);
        Device use(dev);
        Bytes actual(n);
        CUDA(cudaMemcpy(actual.data(), p, n, cudaMemcpyDeviceToHost));
        auto bad = std::mismatch(expected.begin(), expected.end(), actual.begin());
        if (bad.first != expected.end())
            fail(__LINE__, "GPU " + std::to_string(dev) + " mismatch at byte " +
                 std::to_string(bad.first - expected.begin()));
    }
};

struct Pinned {
    Byte *p = nullptr;
    explicit Pinned(size_t n) {
        CUDA(cudaHostAlloc(reinterpret_cast<void **>(&p), n, cudaHostAllocPortable));
        std::memset(p, 0, n);
    }
    Pinned(const Pinned &) = delete;
    ~Pinned() { cudaFreeHost(p); }
};

struct Stream {
    int dev;
    cudaStream_t s = nullptr;
    explicit Stream(int d) : dev(d) {
        Device use(d);
        CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    }
    Stream(const Stream &) = delete;
    void wait() const {
        Device use(dev);
        CUDA(cudaStreamSynchronize(s));
    }
    ~Stream() {
        int old = -1;
        cudaGetDevice(&old);
        cudaSetDevice(dev);
        cudaStreamSynchronize(s);
        cudaStreamDestroy(s);
        cudaSetDevice(old);
    }
};

Bytes pattern(size_t n, unsigned seed) {
    Bytes result(n);
    for (Byte &v : result) {
        seed = 1664525u * seed + 1013904223u;
        v = Byte(seed >> 24);
    }
    return result;
}

void invalid_configs(int a, int b) {
    ovr_bridge *br = nullptr;
    REJECT(ovr_create(&br, a, a, chunk, 2, OVR_AUTO));
    REJECT(ovr_create(&br, -1, b, chunk, 2, OVR_AUTO));
    REJECT(ovr_create(&br, a, b, chunk, 2, 99));
    REJECT(ovr_create(&br, a, b, 32 * MiB + 1, 1, OVR_PIPELINE));
    REJECT(ovr_create(&br, a, b, chunk, 9, OVR_PIPELINE));
    REQUIRE(br == nullptr);
}

void blocking(ovr_bridge *br, int from, int to) {
    Device caller(to);
    int can = -1, actual = -1;
    CUDA(cudaDeviceCanAccessPeer(&actual, from, to));
    OK(ovr_peer(br, from, to, &can));
    REQUIRE(can == actual);
    constexpr size_t n = 9 * chunk + 97;
    GPU src(from, n), dst(to, n);
    const Bytes data = pattern(n, 101 + from);
    src.put(data);
    const size_t sizes[] = {1, 3, 31, 32, 33, chunk - 1, chunk, chunk + 1,
                            3 * chunk + 1, 9 * chunk + 5};
    for (const size_t len : sizes) {
        Bytes expected(n, 0xaf);
        dst.put(expected);
        std::copy_n(data.data() + 17, len, expected.data() + 43);
        OK(ovr_copy(br, dst.p + 43, src.p + 17, len));
        dst.check(expected);
    }
    src.check(data);
    OK(ovr_copy(br, nullptr, nullptr, 0));
    OK(ovr_submit(br, nullptr, nullptr, 0, nullptr, nullptr));
    REJECT(ovr_copy(br, dst.p, nullptr, 1));
    REJECT(ovr_submit(br, nullptr, src.p, 1, nullptr, nullptr));
    Device other(from);
    OK(ovr_submit(br, dst.p, src.p, n, nullptr, nullptr));
    OK(ovr_sync(br));
    OK(ovr_sync(br));
    dst.check(data);
}

struct Probe {
    const Byte *expected = nullptr;
    Byte *input = nullptr;
    Byte *output = nullptr;
    size_t n = 0;
    bool delay = false;
    std::atomic<int> stage{0};
};

// Host functions never use the CUDA API or wait on another callback.
void CUDART_CB prepare(void *arg) {
    auto &p = *static_cast<Probe *>(arg);
    if (p.delay) std::this_thread::sleep_for(std::chrono::milliseconds(15));
    std::memcpy(p.input, p.expected, p.n);
    p.stage.store(1);
}
void CUDART_CB inspect(void *arg) {
    auto &p = *static_cast<Probe *>(arg);
    const bool ready = p.stage.load() == 1;
    p.stage.store(ready && std::memcmp(p.output, p.expected, p.n) == 0 ? 2 : -1);
}

void burst(ovr_bridge *br, int a, int b) {
    // Alternate directions, use disjoint ranges and four independent stream
    // pairs. A source range stays immutable for the entire burst.
    constexpr size_t count = 36, pitch = 5 * chunk + 113, n = count * pitch;
    const Bytes data = pattern(n, 777);
    Bytes want_a(n, 0x9d), want_b(n, 0x9d);
    GPU ga(a, n), gb(b, n);
    ga.put(want_a);
    gb.put(want_b);
    Pinned inputs(n), outputs(n);
    std::array<Probe, count> probes;
    Stream producers[] = {Stream(a), Stream(b), Stream(a), Stream(b)};
    Stream consumers[] = {Stream(b), Stream(a), Stream(b), Stream(a)};
    for (size_t i = 0; i < count; ++i) {
        auto &prod = producers[i % 4];
        auto &cons = consumers[i % 4];
        const size_t off = pitch * i + 13;
        const size_t len = i % 5 == 4 ? 1 : (2 + i % 4) * chunk + i + 1;
        REQUIRE(off + len <= (i + 1) * pitch);
        auto &p = probes[i];
        p.expected = data.data() + off;
        p.input = inputs.p + off;
        p.output = outputs.p + off;
        p.n = len;
        p.delay = i < 2;
        std::copy_n(p.expected, len, want_a.data() + off);
        std::copy_n(p.expected, len, want_b.data() + off);
        Byte *src = (i % 2 ? gb.p : ga.p) + off;
        Byte *dst = (i % 2 ? ga.p : gb.p) + off;
        {
            Device use(prod.dev);
            CUDA(cudaLaunchHostFunc(prod.s, prepare, &p));
            CUDA(cudaMemcpyAsync(src, p.input, len, cudaMemcpyHostToDevice, prod.s));
        }
        {
            Device caller((i / 2) % 2 ? prod.dev : cons.dev);
            OK(ovr_submit(br, dst, src, len, prod.s, cons.s));
        }
        {
            Device use(cons.dev);
            CUDA(cudaMemcpyAsync(p.output, dst, len, cudaMemcpyDeviceToHost, cons.s));
            CUDA(cudaLaunchHostFunc(cons.s, inspect, &p));
        }
        // Check a delayed producer before a subsequent submission can mask
        // a missing consumer dependency. Later iterations wrap the ring.
        if (i == 0) {
            cons.wait();
            REQUIRE(p.stage.load() == 2);
        }
    }
    for (int stream : {3, 1, 2, 0}) {
        consumers[stream].wait();
        for (size_t i = stream; i < count; i += 4) {
            if (probes[i].stage.load() != 2)
                fail(__LINE__, "stream dependency or payload mismatch at submit " + std::to_string(i));
        }
    }
    OK(ovr_sync(br));
    ga.check(want_a);
    gb.check(want_b);
}

void logical(ovr_bridge *br, int a, int b, size_t split) {
    constexpr size_t n = 5 * chunk + 23;
    ovr_buffer *buf = nullptr;
    OK(ovr_alloc(br, &buf, n, split, 0));
    const int caller = current();
    REQUIRE(ovr_size(buf) == n && current() == caller);
    size_t boundary = 0;
    for (unsigned j = 0; j < 2; ++j) {
        int dev = -1;
        void *ptr = &dev;
        size_t off = SIZE_MAX, len = SIZE_MAX;
        OK(ovr_shard(buf, j, &dev, &ptr, &off, &len));
        REQUIRE(dev == (j ? b : a));
        REQUIRE(off == boundary && len <= n - off);
        REQUIRE((ptr == nullptr) == (len == 0));
        if (ptr) {
            cudaPointerAttributes attr{};
            CUDA(cudaPointerGetAttributes(&attr, ptr));
            REQUIRE(attr.device == dev && attr.type == cudaMemoryTypeDevice);
        }
        boundary += len;
        if (!j) {
            if (split != SIZE_MAX) REQUIRE(len == split);
            split = len;
        }
    }
    REQUIRE(boundary == n);
    int dev;
    void *ptr;
    size_t off, len;
    REJECT(ovr_shard(buf, 2, &dev, &ptr, &off, &len));
    OK(ovr_write(buf, n, nullptr, 0));
    OK(ovr_read(buf, n, nullptr, 0));
    OK(ovr_gather(buf, n, nullptr, 0));
    OK(ovr_scatter(buf, n, nullptr, 0));
    Bytes expected = pattern(n, 211), readback(n);
    OK(ovr_write(buf, 0, expected.data(), n));
    const size_t start = split ? split - 1 : 0;
    const size_t count = std::min(n - start, size_t(3));
    const Bytes edit = pattern(count, 323);
    OK(ovr_write(buf, start, edit.data(), count));
    std::copy_n(edit.data(), count, expected.data() + start);
    // Assemble the result out of order, reading the middle last.
    OK(ovr_read(buf, n - 13, readback.data() + n - 13, 13));
    OK(ovr_read(buf, 0, readback.data(), 3));
    OK(ovr_read(buf, 3, readback.data() + 3, n - 16));
    REQUIRE(readback == expected);
    for (int d : {a, b}) {
        Device opposite(d == a ? b : a);
        GPU scratch(d, n + 34);
        Bytes gpu(scratch.n, 0xdb);
        scratch.put(gpu);
        OK(ovr_gather(buf, 0, scratch.p + 11, n));
        std::copy(expected.begin(), expected.end(), gpu.begin() + 11);
        scratch.check(gpu);
        gpu = pattern(scratch.n, 81 + d);
        scratch.put(gpu);
        OK(ovr_scatter(buf, 1, scratch.p + 7, n - 2));
        std::copy_n(gpu.data() + 7, n - 2, expected.data() + 1);
        OK(ovr_read(buf, 0, readback.data(), n));
        REQUIRE(readback == expected);
        OK(ovr_gather(buf, start, scratch.p + 5, count));
        std::copy_n(expected.data() + start, count, gpu.data() + 5);
        scratch.check(gpu);
        REJECT(ovr_gather(buf, n, scratch.p, 1));
        REJECT(ovr_scatter(buf, n - 1, scratch.p, 2));
        REJECT(ovr_read(buf, n - 1, readback.data(), 2));
        REJECT(ovr_write(buf, n + 1, expected.data(), 1));
        REJECT(ovr_read(buf, SIZE_MAX, readback.data(), 2));
        REJECT(ovr_write(buf, 2, expected.data(), SIZE_MAX));
        REJECT(ovr_gather(buf, 1, nullptr, 1));
        REJECT(ovr_scatter(buf, 1, nullptr, 1));
        REJECT(ovr_write(buf, 1, nullptr, 1));
        REJECT(ovr_read(buf, 1, nullptr, 1));
        OK(ovr_read(buf, 0, readback.data(), n));
        REQUIRE(readback == expected);
        scratch.check(gpu);
    }
    REJECT(ovr_destroy(br));
    OK(ovr_read(buf, 0, readback.data(), n));
    REQUIRE(readback == expected);
    OK(ovr_free(buf));
}

void drain_on_destroy(ovr_bridge *br, int a, int b) {
    constexpr size_t n = chunk - 5;
    const Bytes data = pattern(n, 405);
    GPU src(a, n), dst(b, n);
    src.put(Bytes(n, 0));
    dst.put(Bytes(n, 0));
    Pinned input(n), result(n);
    Probe p;
    p.input = input.p;
    p.expected = data.data();
    p.n = n;
    p.delay = true;
    Stream producer(a), consumer(b), independent(b);
    {
        Device use(a);
        CUDA(cudaLaunchHostFunc(producer.s, prepare, &p));
        CUDA(cudaMemcpyAsync(src.p, input.p, n, cudaMemcpyHostToDevice, producer.s));
    }
    OK(ovr_submit(br, dst.p, src.p, n, producer.s, consumer.s));
    OK(ovr_destroy(br));
    REQUIRE(p.stage.load() == 1);
    // No implicit wait on consumer here. The bridge must already have drained.
    {
        Device use(b);
        CUDA(cudaMemcpyAsync(result.p, dst.p, n, cudaMemcpyDeviceToHost, independent.s));
    }
    independent.wait();
    REQUIRE(std::memcmp(result.p, data.data(), n) == 0);
    consumer.wait();
}

void exercise(int a, int b, int route, unsigned slots) {
    Device caller(b);
    ovr_bridge *br = nullptr;
    OK(ovr_create(&br, a, b, slots ? chunk : 0, slots, route));
    REQUIRE(br != nullptr);
    OK(ovr_sync(br));
    blocking(br, a, b);
    blocking(br, b, a);
    burst(br, a, b);
    const size_t pinned = ovr_pinned_bytes(br);
    REQUIRE(current() == b && pinned <= 256 * MiB);
    if (route == OVR_PIPELINE) REQUIRE(pinned > 0);
    ovr_buffer *bad = nullptr;
    REJECT(ovr_alloc(br, &bad, 0, 0, 0));
    REJECT(ovr_alloc(br, &bad, 1, 2, 0));
    REJECT(ovr_alloc(br, &bad, 1, 1, SIZE_MAX));
    REQUIRE(!bad);
    constexpr size_t n = 5 * chunk + 23;
    const size_t splits[] = {0, 1, 2 * chunk + 7, n - 1, n, SIZE_MAX};
    for (size_t split : splits) logical(br, a, b, split);
    OK(ovr_sync(br));
    drain_on_destroy(br, a, b);
    std::printf("PASS route=%d slots=%u pinned=%zu cumulative_status_checks=%u\n",
                route, slots, pinned, checks);
}

int ordinal(const char *arg, int count) {
    char *end = nullptr;
    const long d = std::strtol(arg, &end, 10);
    REQUIRE(end != arg && !*end && d >= 0 && d < count);
    return int(d);
}
}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 3) fail(__LINE__, "usage: transport <CUDA ordinal A> <CUDA ordinal B>");
        int count = 0;
        CUDA(cudaGetDeviceCount(&count));
        const int a = ordinal(argv[1], count), b = ordinal(argv[2], count);
        REQUIRE(a != b);
        const int original = current();
        REQUIRE(ovr_version() && *ovr_version());
        std::printf("OVR %s, CUDA devices %d and %d\n", ovr_version(), a, b);
        invalid_configs(a, b);
        exercise(a, b, OVR_PIPELINE, 1);
        exercise(a, b, OVR_PIPELINE, 3);
        exercise(a, b, OVR_RUNTIME, 2);
        exercise(a, b, OVR_AUTO, 0);
        REQUIRE(current() == original);
        std::printf("PASS transport, %u API status checks\n", checks);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
