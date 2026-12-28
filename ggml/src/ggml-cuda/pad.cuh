#include "common.cuh"

#define CUDA_PAD_BLOCK_SIZE 256

void ggml_cuda_op_pad(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

int ggml_cuda_try_nemo_pack(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i);
