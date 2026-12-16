#pragma once
#include "oboro/ovr.h"
// Only server-owned prompt checkpoints may opt in. All generic state,
// speculative rollback, file serialization and other tensors keep their ABI.
#include <array>
#include <mutex>

namespace {
constexpr size_t swift_cap5 = 80ull << 20;

struct swift_snap_request {
    void * owner;
    bool (*inside)(void *, void *, size_t);
    void * slot;
};

static thread_local swift_snap_request * swift_recording = nullptr;

struct swift_set_gpu {
    int prev;

    explicit swift_set_gpu(int dev) {
        CUDA_CHECK(cudaGetDevice(&prev));
        if (dev != prev) {
            CUDA_CHECK(cudaSetDevice(dev));
        }
    }

    ~swift_set_gpu() { CUDA_CHECK(cudaSetDevice(prev)); }
};

struct swift_snap_slot {
    ovr_bridge *   bridge = nullptr;
    unsigned char *stage = nullptr, *remote = nullptr;
    cudaStream_t   make = nullptr, recv = nullptr;
    bool           live = false, filled = false;

    struct span {
        void * host;
        size_t off, n;
    };

    span   records[256] = {};
    size_t count        = 0;

    bool init() {
        if (bridge) {
            return true;
        }
        int ndev = 0;
        CUDA_CHECK(cudaGetDeviceCount(&ndev));
        if (ndev != 2) {
            return false;
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 7 || prop.minor != 0) {
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            swift_set_gpu guard(i);
            size_t        avail = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&avail, &total));
            if (avail < swift_cap5 + (i ? 1024ull : 512ull) * (1ull << 20)) {
                return false;
            }
        }
        if (ovr_create(&bridge, 0, 1, 0, 0, OVR_PIPELINE)) {
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            swift_set_gpu guard(i);
            cudaError_t   e = cudaMalloc((void **) (i ? &remote : &stage), swift_cap5);
            if (e == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                clear();
                return false;
            }
            CUDA_CHECK(e);
            CUDA_CHECK(cudaStreamCreateWithFlags(i ? &recv : &make, cudaStreamNonBlocking));
        }
        return true;
    }

    void clear() {
        if (!bridge) {
            return;
        }
        (void) ovr_destroy(bridge);
        bridge   = nullptr;
        int orig = 0;
        if (cudaGetDevice(&orig) != cudaSuccess) {
            return;
        }
        for (int i = 0; i < 2; ++i) {
            if (cudaSetDevice(i) != cudaSuccess) {
                continue;
            }
            auto & st  = i ? recv : make;
            auto & mem = i ? remote : stage;
            if (st) {
                cudaStreamDestroy(st);
            }
            if (mem) {
                cudaFree(mem);
            }
            st  = nullptr;
            mem = nullptr;
        }
        cudaSetDevice(orig);
    }

    ~swift_snap_slot() { clear(); }

    void sync() {
        if (ovr_sync(bridge)) {
            GGML_ABORT("Oboro VRAM snapshot wait: %s", ovr_error());
        }
    }

    void fetch() {
        if (filled) {
            return;
        }
        sync();
        swift_set_gpu guard(1);
        for (size_t i = 0; i < count; ++i) {
            auto & r = records[i];
            CUDA_CHECK(cudaMemcpyAsync(r.host, remote + r.off, r.n, cudaMemcpyDeviceToHost, recv));
        }
        CUDA_CHECK(cudaStreamSynchronize(recv));
        filled = true;
    }
};

static std::mutex swift_snap_lock;

static swift_snap_slot * swift_snap_pool() {
    // Two entries, never shared across live checkpoints.
    static swift_snap_slot slots[2];
    return slots;
}

static bool swift_store_checkpoint(int                         physical,
                                   const ggml_tensor * const * ts,
                                   void * const *              data,
                                   const size_t *              off,
                                   const size_t *              sizes,
                                   size_t                      count) {
    auto * req = swift_recording;
    if (!req || req->slot || physical != 0 || !count || count > 256) {
        return false;
    }
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!sizes[i] || sizes[i] > swift_cap5 - total || !req->inside(req->owner, data[i], sizes[i])) {
            return false;
        }
        total += sizes[i];
    }
    if (total < (32ull << 20)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(swift_snap_lock);
    auto *                      s = swift_snap_pool();
    if (s->live) {
        ++s;
    }
    if (s->live || !s->init()) {
        return false;
    }
    s->sync();
    s->count   = count;
    s->filled  = false;
    size_t cur = 0;
    for (size_t i = 0; i < count; ++i) {
        s->records[i] = { data[i], cur, sizes[i] };
        CUDA_CHECK(cudaMemcpyAsync(s->stage + cur, (const char *) ts[i]->data + off[i], sizes[i],
                                   cudaMemcpyDeviceToDevice, s->make));
        cur += sizes[i];
    }
    // llama_state_seq_get_data_ext already synchronized the model. Finish
    // capturing the immutable snapshot before allowing model writes to resume.
    CUDA_CHECK(cudaStreamSynchronize(s->make));
    if (ovr_submit(s->bridge, s->remote, s->stage, total, s->make, s->recv)) {
        GGML_LOG_WARN("Oboro VRAM: snapshot declined, using host buffer: %s\n", ovr_error());
        return false;
    }
    static const bool logged = [&]() {
        GGML_LOG_WARN("Oboro VRAM: async checkpoint CUDA0 -> CUDA1, %zu bytes, %zu tensors\n", total, count);
        return true;
    }();
    GGML_UNUSED(logged);
    if (const char * verify = std::getenv("THUNDER_SWIFT_SNAP5_VERIFY"); verify && !strcmp(verify, "1")) {
        // Check the full payload before any model tensor can be changed.
        s->fetch();
        std::vector<unsigned char> original;
        for (size_t i = 0; i < count; ++i) {
            original.resize(sizes[i]);
            CUDA_CHECK(
                cudaMemcpy(original.data(), (const char *) ts[i]->data + off[i], sizes[i], cudaMemcpyDeviceToHost));
            if (memcmp(original.data(), data[i], sizes[i])) {
                GGML_ABORT("Oboro VRAM snapshot mismatch");
            }
        }
        GGML_LOG_WARN("Oboro VRAM: verified %zu checkpoint bytes\n", total);
        s->filled = false;
    }
    req->slot = s;
    s->live   = true;
    return true;
}
}  // namespace

static void swift5_begin(void * owner, bool (*inside)(void *, void *, size_t)) {
    static thread_local swift_snap_request req;
    GGML_ASSERT(!swift_recording);
    req             = { owner, inside, nullptr };
    swift_recording = &req;
}

static void * swift5_end() {
    GGML_ASSERT(swift_recording);
    void * h        = swift_recording->slot;
    swift_recording = nullptr;
    return h;
}

static void swift5_load(void * h) {
    if (!h) {
        return;
    }
    std::lock_guard<std::mutex> lock(swift_snap_lock);
    auto *                      s = (swift_snap_slot *) h;
    GGML_ASSERT(s->live);
    s->fetch();
    static const bool used = []() {
        GGML_LOG_WARN("Oboro VRAM: restored prompt checkpoint payload from CUDA1\n");
        return true;
    }();
    GGML_UNUSED(used);
}

static void swift5_drop(void * h) {
    if (!h) {
        return;
    }
    std::lock_guard<std::mutex> lock(swift_snap_lock);
    auto *                      s = (swift_snap_slot *) h;
    GGML_ASSERT(s->live);
    // No writes into host storage are pending, only stage -> remote. The
    // next user of this slot waits before writing stage again.
    s->count = 0;
    s->live  = false;
}

// Same-device operations and graph capture stay on the original code path.
// A host submission thread owns one ring for this pair of CUDA ordinals.
struct swift_copy_bridge {
    ovr_bridge * link        = nullptr;
    cudaEvent_t  returned[2] = {};
    bool         attempted   = false;

    bool enabled() {
        if (!attempted) {
            attempted         = true;
            const char * flag = swift_cuda_setting("THUNDER_SWIFT_VRAM5", "1");
            if (!flag || strcmp(flag, "1")) {
                return false;
            }
            int a = 0, b = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&a, 0, 1));
            CUDA_CHECK(cudaDeviceCanAccessPeer(&b, 1, 0));
            if (a || b) {
                return false;
            }
            if (ovr_create(&link, 0, 1, 0, 0, OVR_PIPELINE)) {
                GGML_LOG_WARN("Oboro VRAM unavailable, keeping CUDA copies: %s\n", ovr_error());
                return false;
            }
            GGML_LOG_WARN("Oboro VRAM %s initialized: %zu pinned bytes\n", ovr_version(), ovr_pinned_bytes(link));
        }
        return link != nullptr;
    }

    ~swift_copy_bridge() {
        if (link) {
            (void) ovr_destroy(link);
        }
        for (auto e : returned) {
            if (e) {
                (void) cudaEventDestroy(e);
            }
        }
    }
};

static bool swift_copy_vram5(void *       dst,
                             int          d,
                             const void * src,
                             int          s,
                             size_t       n,
                             cudaStream_t prod = nullptr,
                             cudaStream_t cons = nullptr) {
    if (n < 262144 || !((d == 1 && s == 0) || (d == 0 && s == 1))) {
        return false;
    }
    static const bool configured = []() {
        const char * f = swift_cuda_setting("THUNDER_SWIFT_VRAM5", "1");
        return f && !strcmp(f, "1");
    }();
    if (!configured) {
        return false;
    }
    const bool async = prod && cons;
    int        orig;
    CUDA_CHECK(cudaGetDevice(&orig));
    if (async) {
        cudaStreamCaptureStatus a, b;
        CUDA_CHECK(cudaSetDevice(s));
        CUDA_CHECK(cudaStreamIsCapturing(prod, &a));
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaStreamIsCapturing(cons, &b));
        CUDA_CHECK(cudaSetDevice(orig));
        if (a != cudaStreamCaptureStatusNone || b != cudaStreamCaptureStatusNone) {
            return false;
        }
    } else {
        // Preserve the ordering of a mixed batch on cudaStreamPerThread.
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    thread_local swift_copy_bridge bridge;
    if (!bridge.enabled()) {
        return false;
    }
    int rc = async ? ovr_submit(bridge.link, dst, src, n, prod, cons) : ovr_copy(bridge.link, dst, src, n);
    if (rc == -1) {
        return false;  // e.g. VMM ranges that cannot be inspected
    }
    if (rc) {
        GGML_ABORT("Oboro VRAM transfer failed: %s", ovr_error());
    }
    if (async) {
        // ovr_submit already orders the consumer after H2D. Also fence the
        // source stream to protect the producer's storage against early reuse.
        CUDA_CHECK(cudaSetDevice(d));
        if (!bridge.returned[d]) {
            CUDA_CHECK(cudaEventCreateWithFlags(&bridge.returned[d], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(bridge.returned[d], cons));
        CUDA_CHECK(cudaSetDevice(s));
        CUDA_CHECK(cudaStreamWaitEvent(prod, bridge.returned[d], 0));
        CUDA_CHECK(cudaSetDevice(orig));
        static const bool once = []() {
            GGML_LOG_WARN("Oboro VRAM: async tensor copy active\n");
            return true;
        }();
        GGML_UNUSED(once);
    } else {
        static const bool once = []() {
            GGML_LOG_WARN("Oboro VRAM: blocking tensor copy active\n");
            return true;
        }();
        GGML_UNUSED(once);
    }
    return true;
}
