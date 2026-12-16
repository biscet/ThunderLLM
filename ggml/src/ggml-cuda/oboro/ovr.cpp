#include "ovr.h"
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

using byte = unsigned char;
namespace {
constexpr size_t MiB = 1u << 20;
thread_local char message[512];
struct fail {
    int code;
};
void require(bool ok, const char *why) {
    if (!ok) {
        std::snprintf(message, sizeof message, "%s", why);
        throw fail{-1};
    }
}
void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        std::snprintf(message, sizeof message, "%s: %s (%d)", what, cudaGetErrorString(e), int(e));
        throw fail{int(e)};
    }
}
#define CUDA(x) check((x), #x)
struct Device {
    int orig = -1, active = -1;
    Device() {
        CUDA(cudaGetDevice(&orig));
        active = orig;
    }
    void use(int next) {
        if (next != active) {
            CUDA(cudaSetDevice(next));
            active = next;
        }
    }
    void restore() { use(orig); }
    ~Device() {
        if (active != orig && orig >= 0) (void)cudaSetDevice(orig);
    }
};
template <class F> int guarded(F &&fn) noexcept {
    message[0] = 0;
    try {
        fn();
        return 0;
    } catch (fail f) {
        return f.code;
    } catch (const std::exception &e) {
        std::snprintf(message, sizeof message, "%s", e.what());
        return -2;
    } catch (...) {
        std::snprintf(message, sizeof message, "Unexpected host error");
        return -2;
    }
}
template <class F> int invoke(F &&fn) noexcept {
    return guarded([&] {
        Device guard;
        fn(guard);
        guard.restore();
    });
}
struct Slot {
    void *mem = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    bool used = false;
};
struct Side {
    int id = -1;
    bool peer = false;
    cudaStream_t tx = nullptr, rx = nullptr;
    cudaEvent_t readable = nullptr, writable = nullptr, complete = nullptr;
    std::vector<Slot> slots;
    size_t cursor = 0;
};
void event(cudaEvent_t &e) {
    CUDA(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
}
void mark(cudaEvent_t e, cudaStream_t s) {
    CUDA(cudaEventRecord(e, s));
}
void wait(cudaStream_t s, cudaEvent_t e) {
    CUDA(cudaStreamWaitEvent(s, e, 0));
}
bool overlap(const void *p, const void *q, size_t n) {
    auto x = uintptr_t(p), y = uintptr_t(q);
    return x > y ? x - y < n : y - x < n;
}
} // namespace
struct ovr_bridge {
    Side side[2];
    size_t chunk = 0, pinned = 0, buffers = 0;
    bool pending = false;
    int route = 0;
    int idx(int dev) const {
        if (dev == side[0].id) return 0;
        require(dev == side[1].id, "Device outside selected pair");
        return 1;
    }
    int gpu(const void *p, size_t n, Device &g) const {
        require(p && n <= UINTPTR_MAX - uintptr_t(p), "Invalid device address or length");
        cudaPointerAttributes a{};
        CUDA(cudaPointerGetAttributes(&a, p));
        require(a.type == cudaMemoryTypeDevice, "Expected a CUDA device pointer");
        const int i = idx(a.device);
        g.use(a.device);
        CUdeviceptr base = 0;
        size_t len = 0;
        const auto addr = CUdeviceptr(uintptr_t(p));
        // Some VMM / stream-ordered allocators do not expose a range. Fail
        // closed instead of probing with a transfer or assuming the size.
        require(cuMemGetAddressRange(&base, &len, addr) == CUDA_SUCCESS,
                "Unqueryable device allocation. Use cudaMalloc or a default CUDA tensor allocation");
        require(addr >= base && addr - base <= len && n <= len - (addr - base),
                "Range exceeds device allocation");
        return i;
    }
    cudaError_t drain() noexcept {
        if (!pending) return cudaSuccess;
        cudaError_t first = cudaSuccess;
        auto remember = [&](cudaError_t e) {
            if (first == cudaSuccess) first = e;
        };
        int prev = -1;
        remember(cudaGetDevice(&prev));
        for (auto &s : side)
            if (s.tx || s.rx) {
                auto e = cudaSetDevice(s.id);
                remember(e);
                if (e != cudaSuccess) continue;
                if (s.tx) remember(cudaStreamSynchronize(s.tx));
                if (s.rx) remember(cudaStreamSynchronize(s.rx));
            }
        if (prev >= 0) remember(cudaSetDevice(prev));
        if (first == cudaSuccess) pending = false;
        return first;
    }
    cudaError_t release() noexcept {
        cudaError_t first = drain();
        auto remember = [&](cudaError_t e) {
            if (first == cudaSuccess) first = e;
        };
        int prev = -1;
        remember(cudaGetDevice(&prev));
        for (int i = 0; i < 2; ++i) {
            auto &s = side[i];
            if (s.id < 0) continue;
            remember(cudaSetDevice(s.id));
            for (auto &b : s.slots) {
                if (b.ready) remember(cudaEventDestroy(b.ready));
                if (b.mem) remember(cudaFreeHost(b.mem));
            }
            for (auto &b : side[1 - i].slots)
                if (b.done) remember(cudaEventDestroy(b.done));
            for (auto e : {s.readable, s.writable, s.complete})
                if (e) remember(cudaEventDestroy(e));
            for (auto st : {s.tx, s.rx})
                if (st) remember(cudaStreamDestroy(st));
        }
        if (prev >= 0) remember(cudaSetDevice(prev));
        return first;
    }
    void init(Device &g, int a, int b, size_t bytes, unsigned depth, int mode) {
        int count = 0;
        CUDA(cudaGetDeviceCount(&count));
        require(a >= 0 && b >= 0 && a < count && b < count && a != b,
                "Expected two distinct visible CUDA ordinals");
        require(mode >= OVR_AUTO && mode <= OVR_RUNTIME, "Unknown transfer route");
        chunk = bytes ? bytes : MiB;
        if (!depth) depth = 3;
        require(chunk <= 32 * MiB && depth <= 8 && chunk * depth <= 128 * MiB,
                "Staging limit exceeded");
        route = mode;
        side[0].id = a;
        side[1].id = b;
        for (int i = 0; i < 2; ++i) {
            auto &s = side[i];
            auto &d = side[1 - i];
            g.use(s.id);
            int supported = 0;
            CUDA(cudaDeviceCanAccessPeer(&supported, s.id, d.id));
            s.peer = supported != 0;
            CUDA(cudaStreamCreateWithFlags(&s.tx, cudaStreamNonBlocking));
            CUDA(cudaStreamCreateWithFlags(&s.rx, cudaStreamNonBlocking));
            event(s.readable);
            event(s.writable);
            event(s.complete);
            if (mode == OVR_PIPELINE || (mode == OVR_AUTO && !s.peer)) {
                s.slots.resize(depth);
                for (auto &slot : s.slots) {
                    CUDA(cudaHostAlloc(&slot.mem, chunk, cudaHostAllocPortable));
                    pinned += chunk;
                    event(slot.ready);
                }
                g.use(d.id);
                for (auto &slot : s.slots)
                    event(slot.done);
            }
        }
    }
    void enqueue(Device &g, void *dst, int di, const void *src, int si, size_t n, bool async = false,
                 cudaStream_t producer = nullptr, cudaStream_t consumer = nullptr) {
        auto &s = side[si];
        auto &d = side[di];
        if (si == di) require(dst == src || !overlap(dst, src, n), "Overlapping device ranges");
        try {
            pending = true;
            if (async) {
                g.use(s.id);
                mark(s.readable, producer);
                g.use(d.id);
                mark(d.writable, consumer);
                wait(d.rx, d.writable);
            }
            if (si == di || s.slots.empty()) {
                g.use(d.id);
                if (async) wait(d.rx, s.readable);
                if (si != di)
                    CUDA(cudaMemcpyPeerAsync(dst, d.id, src, s.id, n, d.rx));
                else if (dst != src)
                    CUDA(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, d.rx));
            } else if (!async && n <= std::min(chunk, size_t(128 * 1024))) {
                // The caller already drained the bridge. A short blocking
                // transfer can bypass both inter-device event handshakes.
                auto &slot = s.slots[s.cursor];
                g.use(s.id);
                CUDA(cudaMemcpyAsync(slot.mem, src, n, cudaMemcpyDeviceToHost, s.tx));
                CUDA(cudaStreamSynchronize(s.tx));
                g.use(d.id);
                CUDA(cudaMemcpyAsync(dst, slot.mem, n, cudaMemcpyHostToDevice, d.rx));
            } else {
                g.use(s.id);
                if (async) wait(s.tx, s.readable);
                // Split medium requests as well, but avoid tiny DMA packets.
                const size_t step =
                    std::min(chunk, std::max(size_t(128 * 1024), ((n / 6 + 4095) / 4096) * 4096));
                // ready belongs to the source device. done belongs to the
                // destination. No slot can be overwritten before H2D completes.
                for (size_t off = 0; off < n;) {
                    Slot &slot = s.slots[s.cursor];
                    const size_t part = std::min(step, n - off);
                    g.use(s.id);
                    if (slot.used && (async || off / step >= s.slots.size())) wait(s.tx, slot.done);
                    CUDA(cudaMemcpyAsync(slot.mem, static_cast<const byte *>(src) + off, part,
                                         cudaMemcpyDeviceToHost, s.tx));
                    mark(slot.ready, s.tx);
                    g.use(d.id);
                    wait(d.rx, slot.ready);
                    CUDA(cudaMemcpyAsync(static_cast<byte *>(dst) + off, slot.mem, part,
                                         cudaMemcpyHostToDevice, d.rx));
                    mark(slot.done, d.rx);
                    slot.used = true;
                    s.cursor = (s.cursor + 1) % s.slots.size();
                    off += part;
                }
            }
            g.use(d.id);
            if (async) {
                mark(d.complete, d.rx);
                wait(consumer, d.complete);
            } else {
                CUDA(cudaStreamSynchronize(d.rx));
                pending = false;
            }
        } catch (...) {
            (void)drain();
            throw;
        }
    }
};
struct ovr_buffer {
    ovr_bridge *bridge = nullptr;
    byte *ptr[2] = {nullptr, nullptr};
    size_t len[2] = {0, 0};
    size_t total() const { return len[0] + len[1]; }
    cudaError_t release() noexcept {
        int old = -1;
        auto first = cudaGetDevice(&old);
        for (int i = 0; i < 2; ++i)
            if (ptr[i]) {
                auto err = cudaSetDevice(bridge->side[i].id);
                if (err == cudaSuccess) err = cudaFree(ptr[i]);
                if (first == cudaSuccess) first = err;
            }
        if (old >= 0) {
            auto err = cudaSetDevice(old);
            if (first == cudaSuccess) first = err;
        }
        return first;
    }
    void range(Device &g, size_t off, void *p, size_t n, bool write, bool device) {
        require(off <= total() && n <= total() - off, "Logical range outside buffer");
        if (!n) return;
        require(p != nullptr && n <= UINTPTR_MAX - uintptr_t(p), "Invalid transfer address");
        auto *b = bridge;
        int ext = -1;
        if (device) {
            ext = b->gpu(p, n, g);
            if (ptr[ext]) {
                auto a = uintptr_t(p), z = uintptr_t(ptr[ext]);
                require(a >= z + len[ext] || z >= a + n,
                        "Use separate staging space for gather/scatter");
            }
        } else {
            cudaPointerAttributes attr{};
            CUDA(cudaPointerGetAttributes(&attr, p));
            require(attr.type != cudaMemoryTypeDevice, "Expected host pointer");
        }
        check(b->drain(), "drain before logical transfer");
        for (int i = 0; i < 2; ++i) {
            const size_t first = i ? len[0] : 0;
            const size_t lo = std::max(off, first), hi = std::min(off + n, first + len[i]);
            if (hi <= lo) continue;
            byte *local = ptr[i] + (lo - first), *other = static_cast<byte *>(p) + (lo - off);
            if (device) {
                if (write)
                    b->enqueue(g, local, i, other, ext, hi - lo);
                else
                    b->enqueue(g, other, ext, local, i, hi - lo);
            } else {
                auto &s = b->side[i];
                g.use(s.id);
                if (write)
                    CUDA(cudaMemcpyAsync(local, other, hi - lo, cudaMemcpyHostToDevice, s.rx));
                else
                    CUDA(cudaMemcpyAsync(other, local, hi - lo, cudaMemcpyDeviceToHost, s.rx));
                CUDA(cudaStreamSynchronize(s.rx));
            }
        }
    }
};

extern "C" {
const char *ovr_version() {
    return "0.1.0";
}
const char *ovr_error() {
    return message;
}
int ovr_create(ovr_bridge **out, int a, int b, size_t chunk, unsigned slots, int route) {
    if (out) *out = nullptr;
    return invoke([&](Device &g) {
        require(out, "Missing bridge output");
        auto h = std::make_unique<ovr_bridge>();
        try {
            h->init(g, a, b, chunk, slots, route);
            g.restore();
        } catch (...) {
            (void)h->release();
            throw;
        }
        *out = h.release();
    });
}
int ovr_destroy(ovr_bridge *b) {
    return guarded([&] {
        if (!b) return;
        require(!b->buffers, "Release all logical buffers first");
        const auto e = b->release();
        delete b;
        check(e, "bridge cleanup");
    });
}
int ovr_sync(ovr_bridge *b) {
    return invoke([&](Device &) {
        require(b, "Null bridge");
        check(b->drain(), "bridge synchronization");
    });
}
int ovr_peer(ovr_bridge *b, int from, int to, int *cap) {
    return invoke([&](Device &) {
        require(b && cap && from != to, "Invalid peer query");
        const int i = b->idx(from);
        b->idx(to);
        *cap = b->side[i].peer;
    });
}
size_t ovr_pinned_bytes(ovr_bridge *b) {
    return b ? b->pinned : 0;
}
static int transfer(ovr_bridge *b, void *dst, const void *src, size_t n, bool async, void *producer,
                    void *consumer) {
    return invoke([&](Device &g) {
        require(b, "Null bridge");
        if (!n) return;
        int si = b->gpu(src, n, g), di = b->gpu(dst, n, g);
        if (!async) check(b->drain(), "drain before copy");
        b->enqueue(g, dst, di, src, si, n, async, (cudaStream_t)producer, (cudaStream_t)consumer);
    });
}
int ovr_copy(ovr_bridge *b, void *dst, const void *src, size_t n) {
    return transfer(b, dst, src, n, false, nullptr, nullptr);
}
int ovr_submit(ovr_bridge *b, void *dst, const void *src, size_t n, void *producer, void *consumer) {
    return transfer(b, dst, src, n, true, producer, consumer);
}
int ovr_alloc(ovr_bridge *b, ovr_buffer **out, size_t bytes, size_t first, size_t reserve) {
    if (out) *out = nullptr;
    return invoke([&](Device &g) {
        require(b && out && bytes, "Expected bridge, output and non-empty size");
        auto h = std::make_unique<ovr_buffer>();
        h->bridge = b;
        size_t cap[2];
        for (int i = 0; i < 2; ++i) {
            g.use(b->side[i].id);
            size_t avail = 0, total = 0;
            CUDA(cudaMemGetInfo(&avail, &total));
            cap[i] = avail > reserve ? avail - reserve : 0;
        }
        if (first == SIZE_MAX) {
            first = bytes <= cap[0] ? bytes : cap[0] / (2 * MiB) * (2 * MiB);
            if (bytes - first > cap[1]) first = bytes - cap[1];
        }
        require(first <= bytes && first <= cap[0] && bytes - first <= cap[1],
                "Split exceeds available VRAM or requested reserve");
        h->len[0] = first;
        h->len[1] = bytes - first;
        try {
            for (int i = 0; i < 2; ++i)
                if (h->len[i]) {
                    g.use(b->side[i].id);
                    CUDA(cudaMalloc((void **)&h->ptr[i], h->len[i]));
                    size_t free_now, total;
                    CUDA(cudaMemGetInfo(&free_now, &total));
                    require(free_now >= reserve,
                            "CUDA allocation left less than the requested reserve");
                }
            g.restore();
        } catch (...) {
            (void)h->release();
            throw;
        }
        ++b->buffers;
        *out = h.release();
    });
}
int ovr_free(ovr_buffer *h) {
    return guarded([&] {
        if (!h) return;
        auto *b = h->bridge;
        const auto e = b->drain(), e2 = h->release();
        --b->buffers;
        delete h;
        check(e, "drain before free");
        check(e2, "buffer cleanup");
    });
}
size_t ovr_size(const ovr_buffer *h) {
    return h ? h->total() : 0;
}
int ovr_shard(ovr_buffer *h, unsigned i, int *dev, void **p, size_t *off, size_t *n) {
    return invoke([&](Device &) {
        require(h && i < 2 && dev && p && off && n, "Invalid segment or output");
        *dev = h->bridge->side[i].id;
        *p = h->ptr[i];
        *off = i ? h->len[0] : 0;
        *n = h->len[i];
    });
}
static int region(ovr_buffer *h, size_t off, void *p, size_t n, bool write, bool gpu) {
    return invoke([&](Device &g) {
        require(h, "Null buffer");
        h->range(g, off, p, n, write, gpu);
    });
}
int ovr_read(ovr_buffer *h, size_t o, void *p, size_t n) {
    return region(h, o, p, n, false, false);
}
int ovr_write(ovr_buffer *h, size_t o, const void *p, size_t n) {
    return region(h, o, const_cast<void *>(p), n, true, false);
}
int ovr_gather(ovr_buffer *h, size_t o, void *p, size_t n) {
    return region(h, o, p, n, false, true);
}
int ovr_scatter(ovr_buffer *h, size_t o, const void *p, size_t n) {
    return region(h, o, const_cast<void *>(p), n, true, true);
}
}
