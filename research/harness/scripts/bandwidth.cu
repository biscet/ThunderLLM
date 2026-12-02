// Standalone transfer measurements. No model weights, kernels, or managed memory.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>

static constexpr size_t BYTES = 256ULL * 1024 * 1024;
static constexpr int COPIES = 8;
static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
static double unix_time() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}
static bool all_equal(const void *ptr, unsigned char value) {
    const auto *p = static_cast<const unsigned char *>(ptr);
    for (size_t i = 0; i < BYTES; ++i) if (p[i] != value) return false;
    return true;
}

int main() {
    void *src[2] = {}, *dst[2] = {}, *h_up = nullptr, *h_down = nullptr, *stage = nullptr, *verify = nullptr;
    cudaStream_t first[2] = {}, second[2] = {};
    int failures = 0;
    try {
        int count; check(cudaGetDeviceCount(&count));
        if (count != 2) throw std::runtime_error("Exactly two UUID-filtered study GPUs are required");
        for (int d = 0; d < 2; ++d) {
            check(cudaSetDevice(d));
            check(cudaMalloc(&src[d], BYTES)); check(cudaMalloc(&dst[d], BYTES));
            check(cudaMemset(src[d], 0x33, BYTES));
            check(cudaStreamCreate(&first[d])); check(cudaStreamCreate(&second[d]));
            cudaDeviceProp p; check(cudaGetDeviceProperties(&p, d));
            char bus[64]; check(cudaDeviceGetPCIBusId(bus, sizeof(bus), d));
            std::printf("{\"event\":\"device\",\"ordinal\":%d,\"name\":\"%s\",\"pci_bus_id\":\"%s\"}\n", d, p.name, bus);
        }
        check(cudaHostAlloc(&h_up, BYTES, cudaHostAllocPortable));
        check(cudaHostAlloc(&h_down, BYTES, cudaHostAllocPortable));
        check(cudaHostAlloc(&stage, BYTES, cudaHostAllocPortable));
        check(cudaHostAlloc(&verify, BYTES, cudaHostAllocPortable));
        std::memset(h_up, 0x5a, BYTES);
        std::printf("{\"event\":\"ready\",\"pid\":%d,\"buffer_bytes\":%zu,\"copies\":%d}\n", int(getpid()), BYTES, COPIES);
        std::fflush(stdout);
        std::string command; std::getline(std::cin, command);
        if (command != "go") throw std::runtime_error("Missing start authorization from wrapper");

        auto run = [&](const char *mode, int a, int b) {
            for (int repeat = -1; repeat < 5; ++repeat) {
                try {
                    check(cudaSetDevice(a)); check(cudaDeviceSynchronize());
                    if (b != a) { check(cudaSetDevice(b)); check(cudaDeviceSynchronize()); }
                    std::memset(h_down, 0, BYTES);
                    check(cudaSetDevice(b)); check(cudaMemset(dst[b], 0, BYTES)); check(cudaDeviceSynchronize());
                    const double started = unix_time();
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int copy = 0; copy < COPIES; ++copy) {
                        if (std::strcmp(mode,"h2d") == 0) {
                            check(cudaSetDevice(a)); check(cudaMemcpyAsync(dst[a], h_up, BYTES, cudaMemcpyHostToDevice, first[a]));
                        } else if (std::strcmp(mode,"d2h") == 0) {
                            check(cudaSetDevice(a)); check(cudaMemcpyAsync(h_down, src[a], BYTES, cudaMemcpyDeviceToHost, first[a]));
                        } else if (std::strcmp(mode,"bidirectional") == 0) {
                            check(cudaSetDevice(a));
                            check(cudaMemcpyAsync(dst[a], h_up, BYTES, cudaMemcpyHostToDevice, first[a]));
                            check(cudaMemcpyAsync(h_down, src[a], BYTES, cudaMemcpyDeviceToHost, second[a]));
                        } else if (std::strcmp(mode,"host_staged") == 0) {
                            check(cudaSetDevice(a)); check(cudaMemcpyAsync(stage, src[a], BYTES, cudaMemcpyDeviceToHost, first[a]));
                            check(cudaStreamSynchronize(first[a]));
                            check(cudaSetDevice(b)); check(cudaMemcpyAsync(dst[b], stage, BYTES, cudaMemcpyHostToDevice, first[b]));
                            check(cudaStreamSynchronize(first[b]));
                        } else {
                            check(cudaSetDevice(b)); check(cudaMemcpyPeerAsync(dst[b], b, src[a], a, BYTES, first[b]));
                        }
                    }
                    check(cudaSetDevice(a)); check(cudaDeviceSynchronize());
                    if (b != a) { check(cudaSetDevice(b)); check(cudaDeviceSynchronize()); }
                    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
                    const double finished = unix_time();
                    bool valid = true;
                    if (std::strcmp(mode,"h2d") == 0 || std::strcmp(mode,"bidirectional") == 0) {
                        check(cudaSetDevice(a)); check(cudaMemcpy(verify, dst[a], BYTES, cudaMemcpyDeviceToHost));
                        valid = all_equal(verify, 0x5a);
                    }
                    if (std::strcmp(mode,"d2h") == 0 || std::strcmp(mode,"bidirectional") == 0) valid = valid && all_equal(h_down, 0x33);
                    if (b != a) {
                        check(cudaSetDevice(b)); check(cudaMemcpy(verify, dst[b], BYTES, cudaMemcpyDeviceToHost));
                        valid = valid && all_equal(verify, 0x33);
                    }
                    const size_t logical = BYTES * COPIES * (std::strcmp(mode,"bidirectional") == 0 ? 2 : 1);
                    if (!valid) ++failures;
                    std::printf("{\"event\":\"sample\",\"mode\":\"%s\",\"source\":%d,\"destination\":%d,\"repeat\":%d,\"warmup\":%s,\"logical_bytes\":%zu,\"elapsed_seconds\":%.9f,\"gb_per_second\":%.9f,\"started_unix\":%.6f,\"finished_unix\":%.6f,\"data_valid\":%s,\"status\":\"%s\"}\n",
                        mode,a,b,repeat,repeat<0?"true":"false",logical,elapsed,logical/elapsed/1e9,started,finished,valid?"true":"false",valid?"completed":"failed");
                    std::fflush(stdout);
                } catch (const std::exception &e) {
                    ++failures;
                    std::printf("{\"event\":\"sample\",\"mode\":\"%s\",\"source\":%d,\"destination\":%d,\"repeat\":%d,\"status\":\"failed\",\"error\":\"%s\"}\n",mode,a,b,repeat,e.what());
                    std::fflush(stdout);
                    break;
                }
            }
        };
        for (int d = 0; d < 2; ++d) {
            run("h2d",d,d); run("d2h",d,d); run("bidirectional",d,d);
        }
        for (int a = 0; a < 2; ++a) {
            const int b = 1-a;
            int available = 0; const auto rc = cudaDeviceCanAccessPeer(&available,b,a);
            std::printf("{\"event\":\"peer_capability\",\"source\":%d,\"destination\":%d,\"can_access\":%s,\"cuda_error\":%d}\n",a,b,available?"true":"false",int(rc));
            if (rc == cudaSuccess && available) {
                check(cudaSetDevice(b));
                const auto enabled = cudaDeviceEnablePeerAccess(a,0);
                if (enabled == cudaSuccess || enabled == cudaErrorPeerAccessAlreadyEnabled) run("direct_peer",a,b);
                else std::printf("{\"event\":\"mode_status\",\"mode\":\"direct_peer\",\"source\":%d,\"destination\":%d,\"status\":\"failed\",\"cuda_error\":%d}\n",a,b,int(enabled));
            } else std::printf("{\"event\":\"mode_status\",\"mode\":\"direct_peer\",\"source\":%d,\"destination\":%d,\"status\":\"unsupported\"}\n",a,b);
        }
        // Declared distinct path, never substituted for the direct-peer result.
        run("host_staged",0,1); run("host_staged",1,0);
        std::printf("{\"event\":\"finished\",\"failures\":%d}\n",failures); std::fflush(stdout);
        std::getline(std::cin,command);  // Keep mapped-library evidence available to the wrapper.
        for (int d = 0; d < 2; ++d) {
            cudaSetDevice(d); cudaStreamDestroy(first[d]); cudaStreamDestroy(second[d]);
            cudaFree(src[d]); cudaFree(dst[d]);
        }
        cudaFreeHost(h_up);cudaFreeHost(h_down);cudaFreeHost(stage);cudaFreeHost(verify);
        return failures ? 2 : 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr,"bandwidth setup failed: %s\n",e.what());
        return 2;
    }
}
