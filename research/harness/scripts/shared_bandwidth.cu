// Two concurrent CUDA workers sharing the Thunderbolt upstream. No model loading.
#include <cuda_runtime.h>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

using Clock=std::chrono::steady_clock;
static constexpr size_t MAX_BYTES=256ULL*1024*1024;
static constexpr int COPIES=8;
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static double unix_now(){return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();}
static bool equal(const void*p,size_t n,unsigned char v){auto q=(const unsigned char*)p;for(size_t i=0;i<n;i++)if(q[i]!=v)return false;return true;}

int main(){
    void *src[2]={},*dst[2]={},*up[2]={},*down[2]={},*stage[2]={},*verify[2]={};
    cudaStream_t streams[2][2]={};
    const unsigned char patterns[2]={0x35,0x63};
    int failures=0;
    try{
        int count;check(cudaGetDeviceCount(&count));if(count!=2)throw std::runtime_error("Exactly two UUID-filtered GPUs required");
        for(int d=0;d<2;d++){
            check(cudaSetDevice(d));check(cudaMalloc(&src[d],MAX_BYTES));check(cudaMalloc(&dst[d],MAX_BYTES));
            check(cudaMemset(src[d],patterns[d],MAX_BYTES));check(cudaMemset(dst[d],0,MAX_BYTES));
            for(int s=0;s<2;s++)check(cudaStreamCreate(&streams[d][s]));
            check(cudaHostAlloc(&up[d],MAX_BYTES,cudaHostAllocPortable));
            check(cudaHostAlloc(&down[d],MAX_BYTES,cudaHostAllocPortable));
            check(cudaHostAlloc(&stage[d],MAX_BYTES,cudaHostAllocPortable));
            check(cudaHostAlloc(&verify[d],MAX_BYTES,cudaHostAllocPortable));
            std::memset(up[d],patterns[d],MAX_BYTES);check(cudaDeviceSynchronize());
            cudaDeviceProp prop;check(cudaGetDeviceProperties(&prop,d));char bus[64];check(cudaDeviceGetPCIBusId(bus,64,d));
            std::printf("{\"event\":\"device\",\"ordinal\":%d,\"name\":\"%s\",\"pci_bus_id\":\"%s\"}\n",d,prop.name,bus);
        }
        for(int d=0;d<2;d++){
            int can=0;auto rc=cudaDeviceCanAccessPeer(&can,d,1-d);
            std::printf("{\"event\":\"peer_capability\",\"source\":%d,\"destination\":%d,\"can_access\":%s,\"cuda_error\":%d,\"direct_p2p_status\":\"unsupported_until_direct_measurement\"}\n",d,1-d,can?"true":"false",int(rc));
        }
        std::printf("{\"event\":\"ready\",\"pid\":%d,\"copies\":8}\n",int(getpid()));std::fflush(stdout);
        std::string command;std::getline(std::cin,command);if(command!="go")throw std::runtime_error("Missing wrapper authorization");
        const std::string skip=std::getenv("THUNDERLLM_BW_SKIP")?std::getenv("THUNDERLLM_BW_SKIP"):"";
        for(int mib:{16,64,256})for(const char* mode:{"h2d_both","d2h_both","h2d0_d2h1","d2h0_h2d1","host_staged_opposite"}){
            size_t bytes=size_t(mib)*1024*1024;
            for(int repeat=-1;repeat<10;repeat++){
                const std::string key=","+std::string(mode)+":"+std::to_string(mib)+":"+std::to_string(repeat)+",";
                if(repeat>=0&&skip.find(key)!=std::string::npos)continue;
                for(int d=0;d<2;d++){
                    std::memset(down[d],0,bytes);check(cudaSetDevice(d));check(cudaMemset(dst[d],0,bytes));check(cudaDeviceSynchronize());
                }
                std::mutex mutex;std::condition_variable cv;int ready=0;bool go=false;
                double durations[2]={},offsets[2]={};Clock::time_point start,ends[2];std::string errors[2];
                auto worker=[&](int d){
                    try{
                        check(cudaSetDevice(d)); // establish per-thread device context before barrier
                        {std::unique_lock<std::mutex> lock(mutex);ready++;cv.notify_all();cv.wait(lock,[&]{return go;});}
                        auto own_start=Clock::now();offsets[d]=std::chrono::duration<double>(own_start-start).count();
                        const bool staged=std::strcmp(mode,"host_staged_opposite")==0;
                        const bool h2d=std::strcmp(mode,"h2d_both")==0 || (std::strcmp(mode,"h2d0_d2h1")==0&&d==0) || (std::strcmp(mode,"d2h0_h2d1")==0&&d==1);
                        for(int copy=0;copy<COPIES;copy++){
                            if(staged){
                                check(cudaSetDevice(d));check(cudaMemcpyAsync(stage[d],src[d],bytes,cudaMemcpyDeviceToHost,streams[d][d]));check(cudaStreamSynchronize(streams[d][d]));
                                check(cudaSetDevice(1-d));check(cudaMemcpyAsync(dst[1-d],stage[d],bytes,cudaMemcpyHostToDevice,streams[1-d][d]));check(cudaStreamSynchronize(streams[1-d][d]));
                            }else if(h2d){check(cudaMemcpyAsync(dst[d],up[d],bytes,cudaMemcpyHostToDevice,streams[d][d]));}
                            else{check(cudaMemcpyAsync(down[d],src[d],bytes,cudaMemcpyDeviceToHost,streams[d][d]));}
                        }
                        if(!staged)check(cudaStreamSynchronize(streams[d][d]));
                        ends[d]=Clock::now();durations[d]=std::chrono::duration<double>(ends[d]-own_start).count();
                    }catch(const std::exception&e){errors[d]=e.what();ends[d]=Clock::now();
                        std::unique_lock<std::mutex> lock(mutex);if(!go){ready++;cv.notify_all();}}
                };
                std::thread a(worker,0),b(worker,1);
                double started;
                {std::unique_lock<std::mutex> lock(mutex);cv.wait(lock,[&]{return ready==2;});started=unix_now();start=Clock::now();go=true;cv.notify_all();}
                a.join();b.join();
                const double elapsed=std::chrono::duration<double>(std::max(ends[0],ends[1])-start).count();
                const double finished=unix_now();bool valid=errors[0].empty()&&errors[1].empty();
                for(int d=0;d<2&&valid;d++){
                    const bool staged=std::strcmp(mode,"host_staged_opposite")==0;
                    const bool h2d=std::strcmp(mode,"h2d_both")==0 || (std::strcmp(mode,"h2d0_d2h1")==0&&d==0) || (std::strcmp(mode,"d2h0_h2d1")==0&&d==1);
                    if(staged||h2d){check(cudaSetDevice(d));check(cudaMemcpy(verify[d],dst[d],bytes,cudaMemcpyDeviceToHost));valid=equal(verify[d],bytes,patterns[staged?1-d:d]);}
                    else valid=equal(down[d],bytes,patterns[d]);
                }
                if(!valid)failures++;
                const size_t individual=bytes*COPIES,aggregate=individual*2;
                std::printf("{\"event\":\"sample\",\"mode\":\"%s\",\"buffer_mib\":%d,\"buffer_bytes\":%zu,\"copies\":8,\"repeat\":%d,\"warmup\":%s,\"logical_bytes\":%zu,\"gpu0_seconds\":%.9f,\"gpu1_seconds\":%.9f,\"gpu0_gb_per_second\":%.9f,\"gpu1_gb_per_second\":%.9f,\"gpu0_start_offset_seconds\":%.9f,\"gpu1_start_offset_seconds\":%.9f,\"elapsed_seconds\":%.9f,\"gb_per_second\":%.9f,\"bus_payload_legs_per_logical_byte\":%d,\"started_unix\":%.6f,\"finished_unix\":%.6f,\"data_valid\":%s,\"status\":\"%s\"}\n",
                    mode,mib,bytes,repeat,repeat<0?"true":"false",aggregate,durations[0],durations[1],individual/durations[0]/1e9,individual/durations[1]/1e9,offsets[0],offsets[1],elapsed,aggregate/elapsed/1e9,std::strcmp(mode,"host_staged_opposite")==0?2:1,started,finished,valid?"true":"false",valid?"completed":"failed");
                std::fflush(stdout);
                if(!errors[0].empty()||!errors[1].empty())throw std::runtime_error("CUDA transfer worker failed");
            }
        }
        std::printf("{\"event\":\"finished\",\"failures\":%d}\n",failures);std::fflush(stdout);std::getline(std::cin,command);
        for(int d=0;d<2;d++){check(cudaSetDevice(d));for(auto s:streams[d])cudaStreamDestroy(s);cudaFree(src[d]);cudaFree(dst[d]);cudaFreeHost(up[d]);cudaFreeHost(down[d]);cudaFreeHost(stage[d]);cudaFreeHost(verify[d]);}
        return failures?2:0;
    }catch(const std::exception&e){std::fprintf(stderr,"shared bandwidth failure: %s\n",e.what());return 2;}
}
