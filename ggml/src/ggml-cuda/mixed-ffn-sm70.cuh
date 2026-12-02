// SM70, M=1, K=5120, N=17408. The graph matcher checks the shape and codec pair.
// Each projection uses the baseline 16-way partition and two MMA chains.
#include "mixed-ffn-selection.cuh"

template <ggml_type T, int LoopUnroll = 2>
static __device__ __forceinline__ void mixed_projection(
        const uint8_t * __restrict__ codes, const half * __restrict__ input,
        int tile, int warp, float partial[16][32]) {
    using codec = qskinny_codec<T>;
    constexpr int k = 5120, n = 17408;
    const int lane = threadIdx.x & 31;
    const auto * records = reinterpret_cast<const typename codec::record_t *>(codes)
                         + size_t(tile) * (k / 16) * 32 + lane;
    const auto * metadata = codes + codec::codes_bytes(n,k)
                          + size_t(codec::meta_bytes) * (tile * 32 + lane);
    float a[8] = {}, b[8] = {};
    typename codec::meta_t meta{};
    int last_kb = -1;
#pragma unroll LoopUnroll
    for (int j = 0; j < 10; ++j) {
        const int sub = warp * 10 + j, kb = sub >> 3;
        if (kb != last_kb) {
            meta = codec::load_meta(metadata + size_t(kb) * n * codec::meta_bytes);
            last_kb = kb;
        }
        const auto * ptr = records + sub * 64;
        const qskinny_code q[2] = {codec::load_record(ptr), codec::load_record(ptr + 32)};
        half2 weights[16];
        codec::decode(q, meta, sub & 7, weights);
        const auto * w = reinterpret_cast<const unsigned *>(weights);
        uint4 x0{}, x1{}, x2{}, x3{};
        if ((lane & 19) == 0) {
            const auto * x = reinterpret_cast<const uint4 *>(input + sub * 32);
            x0 = x[0]; x1 = x[1]; x2 = x[2]; x3 = x[3];
        }
        Q4K_SKINNY_MMA_8N8K4(a, x0.x,x0.y,w[0], w[1]);
        Q4K_SKINNY_MMA_8N8K4(b, x0.z,x0.w,w[2], w[3]);
        Q4K_SKINNY_MMA_8N8K4(a, x1.x,x1.y,w[4], w[5]);
        Q4K_SKINNY_MMA_8N8K4(b, x1.z,x1.w,w[6], w[7]);
        Q4K_SKINNY_MMA_8N8K4(a, x2.x,x2.y,w[8], w[9]);
        Q4K_SKINNY_MMA_8N8K4(b, x2.z,x2.w,w[10],w[11]);
        Q4K_SKINNY_MMA_8N8K4(a, x3.x,x3.y,w[12],w[13]);
        Q4K_SKINNY_MMA_8N8K4(b, x3.z,x3.w,w[14],w[15]);
    }
    if ((lane & 17) == 0) {
#pragma unroll
        for (int group = 0; group < 2; ++group) {
#pragma unroll
            for (int off = 0; off < 2; ++off) {
                const int i = 4 * group + off;
                const int col = ((lane >> 2) & 3) * 8 + (lane & 2) + i;
                partial[warp][col] = a[i] + b[i];
            }
        }
    }
}

static __device__ __forceinline__ float mixed_sum(const float partial[16][32], int col) {
    float value = 0.0f;
#pragma unroll
    for (int warp = 0; warp < 16; ++warp) value += partial[warp][col];
    return value;
}

// Schedule 0 releases the first codec's registers before the second projection.
// Schedule 1 gives each codec a separate 16-warp group within one CTA.
template <ggml_type Gate, ggml_type Up, int Schedule>
__global__ void __launch_bounds__(Schedule == 1 ? 1024 : 512) mixed_pair_v2(const uint8_t * gate, const uint8_t * up, const half * input, float * dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    __shared__ float gp[16][32], upart[16][32];
    const int warp = threadIdx.x / 32, tile = blockIdx.x;
    if constexpr (Schedule == 0) {
        mixed_projection<Gate>(gate,input,tile,warp,gp);
        __syncthreads();
        mixed_projection<Up>(up,input,tile,warp,upart);
    } else {
        if (warp < 16) mixed_projection<Gate>(gate,input,tile,warp,gp);
        else mixed_projection<Up>(up,input,tile,warp-16,upart);
    }
    __syncthreads();
    if (warp == 0) {
        const int col = threadIdx.x;
        const float g = mixed_sum(gp,col), u = mixed_sum(upart,col);
        dst[tile*32+col] = (g / (1.0f + expf(-g))) * u;
    }
#else
    NO_DEVICE_CODE;
#endif
}

// In schedule 2 the first launch writes gate into the final output buffer.
// Each CTA in the second launch consumes its own gate tile and overwrites it with SwiGLU.
template <ggml_type Up>
__global__ void mixed_up_epilogue(const uint8_t * up, const half * input, float * gate_dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    __shared__ float partial[16][32];
    mixed_projection<Up>(up,input,blockIdx.x,threadIdx.x/32,partial);
    __syncthreads();
    if (threadIdx.x < 32) {
        const int i = blockIdx.x*32+threadIdx.x;
        const float g = gate_dst[i];
        gate_dst[i] = (g / (1.0f + expf(-g))) * mixed_sum(partial,threadIdx.x);
    }
#else
    NO_DEVICE_CODE;
#endif
}

template <ggml_type Gate, ggml_type Up, int Schedule>
static void mixed_launch_schedule(const uint8_t * gate, const uint8_t * up,
                                  const half * input, float * dst, cudaStream_t stream) {
    constexpr int tiles = 17408 / 32;
    if constexpr (Schedule == 2) {
        q4k_skinny_kernel<Gate,16,2,true,1><<<tiles,512,0,stream>>>(gate,input,dst,17408,5120,1);
        mixed_up_epilogue<Up><<<tiles,512,0,stream>>>(up,input,dst);
    } else {
        constexpr int threads = Schedule == 1 ? 1024 : 512;
        mixed_pair_v2<Gate,Up,Schedule><<<tiles,threads,0,stream>>>(gate,up,input,dst);
    }
}

template <int Forward, int Reverse>
static void mixed_dispatch_schedule(const ggml_tensor * gate, const ggml_tensor * up, const half * x,
                                    float * dst, cudaStream_t stream) {
    const auto * g = static_cast<const uint8_t *>(gate->data);
    const auto * u = static_cast<const uint8_t *>(up->data);
    if (gate->type == GGML_TYPE_Q5_K) {
        mixed_launch_schedule<GGML_TYPE_Q5_K,GGML_TYPE_Q6_K,Forward>(g,u,x,dst,stream);
    } else {
        mixed_launch_schedule<GGML_TYPE_Q6_K,GGML_TYPE_Q5_K,Reverse>(g,u,x,dst,stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void mixed_ffn_launch(const ggml_tensor * gate, const ggml_tensor * up, const half * x,
                             float * dst, cudaStream_t stream) {
    mixed_dispatch_schedule<mixed_q5_gate_schedule,mixed_q6_gate_schedule>(gate,up,x,dst,stream);
}
