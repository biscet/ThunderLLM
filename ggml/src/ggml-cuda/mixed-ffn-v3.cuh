// Try CTA-local activation reuse and a fully unrolled ten-subblock inner loop.
template <ggml_type Gate, ggml_type Up, int Stage, int LoopUnroll>
__global__ void __launch_bounds__(512) mixed_pair_v3(const uint8_t *gate, const uint8_t *up,
        const float *xf, const half *xh, float *dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    __shared__ float gp[16][32], upart[16][32];
    __shared__ __align__(16) half cache[Stage ? 5120 : 1];
    if constexpr (Stage == 1) {
        for (int i = threadIdx.x; i < 640; i += 512)
            reinterpret_cast<uint4 *>(cache)[i] = reinterpret_cast<const uint4 *>(xh)[i];
    } else if constexpr (Stage == 2) {
        for (int i = threadIdx.x; i < 1280; i += 512) {
            const float4 f = reinterpret_cast<const float4 *>(xf)[i];
            half2 *p = reinterpret_cast<half2 *>(cache) + 2*i;
            p[0] = __floats2half2_rn(f.x, f.y);
            p[1] = __floats2half2_rn(f.z, f.w);
        }
    }
    if constexpr (Stage != 0) __syncthreads();
    const half *input = Stage ? cache : xh;
    const int w = threadIdx.x / 32, tile = blockIdx.x;
    mixed_projection<Gate,LoopUnroll>(gate,input,tile,w,gp);
    mixed_projection<Up,LoopUnroll>(up,input,tile,w,upart);
    __syncthreads();
    if (w == 0) {
        int col = threadIdx.x;
        float g = mixed_sum(gp,col), u = mixed_sum(upart,col);
        dst[tile*32 + col] = (g / (1.0f + expf(-g))) * u;
    }
#else
    NO_DEVICE_CODE;
#endif
}
