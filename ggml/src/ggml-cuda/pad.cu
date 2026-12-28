#include "pad.cuh"

#include <climits>
#include <cstring>
#include <stdint.h>

__device__ __forceinline__ int64_t wrap_around(int64_t coord, int64_t size) {
    // + size ensures negatives are handled properly
    return (coord + size) % size;
}

static __global__ void pad_f32(const float * src, size_t s00, size_t s01, size_t s02, size_t s03, float * dst,
                               const int lp0, const int rp0, const int lp1, const int rp1,
                               const int lp2, const int rp2, const int lp3, const int rp3,
                               const int ne0, const int ne1, const int ne2, const int ne3,
                               const bool circular) {
    // blockIdx.z: i3*ne2+i2
    // blockIdx.y: i1
    // blockIDx.x: i0 / CUDA_PAD_BLOCK_SIZE
    // gridDim.y and gridDim.z are capped at 65535, blocks stride over larger ne1 and ne2*ne3
    int i0 = threadIdx.x + blockIdx.x * blockDim.x;
    if (i0 >= ne0) {
        return;
    }

    for (int i1 = blockIdx.y; i1 < ne1; i1 += gridDim.y) {
        for (int i23 = blockIdx.z; i23 < ne2 * ne3; i23 += gridDim.z) {
            int i2 = i23 % ne2;
            int i3 = i23 / ne2;

            const int64_t dst_idx = i3 * (ne0 * ne1 * ne2) + i2 * (ne0 * ne1) + i1 * ne0 + i0;

            if (!circular) {
                if ((i0 >= lp0 && i0 < ne0 - rp0) && (i1 >= lp1 && i1 < ne1 - rp1) && (i2 >= lp2 && i2 < ne2 - rp2) &&
                    (i3 >= lp3 && i3 < ne3 - rp3)) {
                    const int64_t i00  = i0 - lp0;
                    const int64_t i01  = i1 - lp1;
                    const int64_t i02  = i2 - lp2;
                    const int64_t i03  = i3 - lp3;

                    const int64_t src_idx = i03 * s03 + i02 * s02 + i01 * s01 + i00 * s00;

                    dst[dst_idx] = src[src_idx];
                } else {
                    dst[dst_idx] = 0.0f;
                }
            }
            // circular means on a torus, so x and y wrap around
            else {
                const int64_t ne00 = ne0 - lp0 - rp0;
                const int64_t ne01 = ne1 - lp1 - rp1;
                const int64_t ne02 = ne2 - lp2 - rp2;
                const int64_t ne03 = ne3 - lp3 - rp3;

                const int64_t i00 = wrap_around(i0 - lp0, ne00);
                const int64_t i01 = wrap_around(i1 - lp1, ne01);
                const int64_t i02 = wrap_around(i2 - lp2, ne02);
                const int64_t i03 = wrap_around(i3 - lp3, ne03);

                const int64_t src_idx = i03 * s03 + i02 * s02 + i01 * s01 + i00 * s00;

                dst[dst_idx] = src[src_idx];
            }
        }
    }
}


static __global__ void pad_f32_flat(const float * src, size_t s00, size_t s01, size_t s02, size_t s03, float * dst,
                                    const int lp0, const int rp0, const int lp1, const int rp1,
                                    const int lp2, const int rp2, const int lp3, const int rp3,
                                    const int ne0, const int ne1, const int ne2, const int ne3,
                                    const bool circular) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= (int64_t) ne0 * ne1 * ne2 * ne3) {
        return;
    }

    int64_t       rest = idx;
    const int64_t i0   = rest % ne0;
    rest /= ne0;
    const int64_t i1 = rest % ne1;
    rest /= ne1;
    const int64_t i2 = rest % ne2;
    const int64_t i3 = rest / ne2;

    const int64_t dst_idx = idx;

    if (!circular) {
        if ((i0 >= lp0 && i0 < ne0 - rp0) && (i1 >= lp1 && i1 < ne1 - rp1) && (i2 >= lp2 && i2 < ne2 - rp2) &&
            (i3 >= lp3 && i3 < ne3 - rp3)) {
            const int64_t i00 = i0 - lp0;
            const int64_t i01 = i1 - lp1;
            const int64_t i02 = i2 - lp2;
            const int64_t i03 = i3 - lp3;

            const int64_t src_idx = i03 * s03 + i02 * s02 + i01 * s01 + i00 * s00;

            dst[dst_idx] = src[src_idx];
        } else {
            dst[dst_idx] = 0.0f;
        }
    }
    // circular means on a torus, so x and y wrap around
    else {
        const int64_t ne00 = ne0 - lp0 - rp0;
        const int64_t ne01 = ne1 - lp1 - rp1;
        const int64_t ne02 = ne2 - lp2 - rp2;
        const int64_t ne03 = ne3 - lp3 - rp3;

        const int64_t i00 = wrap_around(i0 - lp0, ne00);
        const int64_t i01 = wrap_around(i1 - lp1, ne01);
        const int64_t i02 = wrap_around(i2 - lp2, ne02);
        const int64_t i03 = wrap_around(i3 - lp3, ne03);

        const int64_t src_idx = i03 * s03 + i02 * s02 + i01 * s01 + i00 * s00;

        dst[dst_idx] = src[src_idx];
    }
}


static void pad_f32_cuda(const float * src, size_t s00, size_t s01, size_t s02, size_t s03, float * dst,
    const int lp0, const int rp0, const int lp1, const int rp1,
    const int lp2, const int rp2, const int lp3, const int rp3,
    const int ne0, const int ne1, const int ne2, const int ne3,
    const bool circular, cudaStream_t stream) {
    if (ne0 < CUDA_PAD_BLOCK_SIZE) {
        const int64_t nelements  = (int64_t) ne0 * ne1 * ne2 * ne3;
        const int64_t num_blocks = (nelements + CUDA_PAD_BLOCK_SIZE - 1) / CUDA_PAD_BLOCK_SIZE;

        GGML_ASSERT(num_blocks <= INT_MAX);

        pad_f32_flat<<<(int) num_blocks, CUDA_PAD_BLOCK_SIZE, 0, stream>>>(src, s00, s01, s02, s03, dst,
                                                                           lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3,
                                                                           ne0, ne1, ne2, ne3, circular);
        return;
    }

    int  num_blocks = (ne0 + CUDA_PAD_BLOCK_SIZE - 1) / CUDA_PAD_BLOCK_SIZE;
    dim3 gridDim(num_blocks, std::min(ne1, 65535), std::min(ne2 * ne3, 65535));
    pad_f32<<<gridDim, CUDA_PAD_BLOCK_SIZE, 0, stream>>>(src, s00, s01, s02, s03, dst,
                                                         lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3,
                                                         ne0, ne1, ne2, ne3, circular);
}

void ggml_cuda_op_pad(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) dst->data;
    cudaStream_t        stream = ctx.stream();

    GGML_TENSOR_UNARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int32_t lp0      = ((const int32_t *) (dst->op_params))[0];
    const int32_t rp0      = ((const int32_t *) (dst->op_params))[1];
    const int32_t lp1      = ((const int32_t *) (dst->op_params))[2];
    const int32_t rp1      = ((const int32_t *) (dst->op_params))[3];
    const int32_t lp2      = ((const int32_t *) (dst->op_params))[4];
    const int32_t rp2      = ((const int32_t *) (dst->op_params))[5];
    const int32_t lp3      = ((const int32_t *) (dst->op_params))[6];
    const int32_t rp3      = ((const int32_t *) (dst->op_params))[7];
    const int32_t circular = ((const int32_t *) (dst->op_params))[8];

    const size_t s00 = nb00 / ggml_type_size(src0->type);
    const size_t s01 = nb01 / ggml_type_size(src0->type);
    const size_t s02 = nb02 / ggml_type_size(src0->type);
    const size_t s03 = nb03 / ggml_type_size(src0->type);

    pad_f32_cuda(src0_d, s00, s01, s02, s03, dst_d,
                 lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3,
                 dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                 (bool) circular, stream);
}

// Nano's three projections have 24 heads, with one Q, three K and
// three half-width V rows. Skip the intermediate [Q,K] copy.
static __global__ void nemo_pack_qkv(const float * q, const float * k, const float * v, float * dst) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    dst[t*16896 + c] = c < 3072 ? q[t*3072 + c] :
                       c < 12288 ? k[t*9216 + c - 3072] : v[t*4608 + c - 12288];
}

// One CTA for each (token, update, head). Copy values only. Keep the
// unpadded Q on the third update and the decay G on the first.
static __global__ void nemo_pad_qvg(const float * q, const float * v, const float * g,
                                    float * q_out, float * v_out, float * g_out, size_t v_stride) {
    const int t = blockIdx.y;
    const int step = blockIdx.x / 24;
    const int head = blockIdx.x % 24;
    const int lane = threadIdx.x;
    const int out = (t*72 + blockIdx.x)*128 + lane;
    q_out[out] = step == 2 ? q[(t*24 + head)*128 + lane] : 0.0f;
    v_out[out] = lane < 64 ? v[t*v_stride + blockIdx.x*64 + lane] : 0.0f;
    if (lane == 0) {
        g_out[t*72 + blockIdx.x] = step == 0 ? g[t*24 + head] : 0.0f;
    }
}

int ggml_cuda_try_nemo_pack(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i) {
    static const bool enabled = [] {
        const char * flag = std::getenv("THUNDER_NEMO_PAD");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    if (!enabled) {
        return 0;
    }
    const auto tensor = [](const ggml_tensor * a, int x, int y, int z = 1, int w = 1) {
        return a && a->type == GGML_TYPE_F32 && a->data && a->ne[0] == x && a->ne[1] == y &&
               a->ne[2] == z && a->ne[3] == w && ggml_is_contiguous(a);
    };
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const uintptr_t x = uintptr_t(a->data), y = uintptr_t(b->data);
        return x < y + ggml_nbytes(b) && y < x + ggml_nbytes(a);
    };
    if (graph->nodes[i]->op == GGML_OP_CONCAT) {
        if (!ggml_can_fuse_subgraph(graph, i, { GGML_OP_CONCAT, GGML_OP_CONCAT }, { i + 1 })) {
            return 0;
        }
        const auto * qk = graph->nodes[i];
        const auto * dst = graph->nodes[i + 1];
        const auto * q = qk->src[0], * k = qk->src[1], * v = dst->src[1];
        if (dst->src[0] != qk || ggml_get_op_params_i32(qk, 0) || ggml_get_op_params_i32(dst, 0) ||
                dst->ne[1] < 1 || dst->ne[1] > 3) {
            return 0;
        }
        const int n = int(dst->ne[1]);
        if (!tensor(q, 3072, n) || !tensor(k, 9216, n) || !tensor(v, 4608, n) ||
                !tensor(qk, 12288, n) || !tensor(dst, 16896, n) ||
                overlaps(dst, q) || overlaps(dst, k) || overlaps(dst, v)) {
            return 0;
        }
        nemo_pack_qkv<<<dim3(66, n), 256, 0, ctx.stream()>>>(
                (const float *) q->data, (const float *) k->data, (const float *) v->data, (float *) dst->data);
        CUDA_CHECK(cudaGetLastError());
        static const bool logged = [] {
            GGML_LOG_INFO("NemoChonk: combined QKV concatenation\n");
            return true;
        }();
        GGML_UNUSED(logged);
        return 1;
    }
    if (!ggml_can_fuse_subgraph(graph, i, { GGML_OP_PAD, GGML_OP_PAD, GGML_OP_PAD }, { i, i + 1, i + 2 })) {
        return 0;
    }
    const auto * gp = graph->nodes[i], * qp = graph->nodes[i + 1], * vp = graph->nodes[i + 2];
    const auto * g = gp->src[0], * q = qp->src[0], * v = vp->src[0];
    if (qp->ne[3] < 1 || qp->ne[3] > 3) {
        return 0;
    }
    const int n = int(qp->ne[3]);
    const auto pad = [](const ggml_tensor * a, int param, int amount) {
        // Eight left/right widths followed by the circular flag.
        for (int j = 0; j < 9; ++j) {
            if (ggml_get_op_params_i32(a, j) != (j == param ? amount : 0)) {
                return false;
            }
        }
        return true;
    };
    if (!pad(gp, 3, 2) || !pad(qp, 4, 2) || !pad(vp, 1, 64) ||
            !tensor(g, 24, 1, n) || !tensor(q, 128, 24, 1, n) ||
            !tensor(gp, 24, 3, n) || !tensor(qp, 128, 24, 3, n) || !tensor(vp, 128, 24, 3, n) ||
            !v || !v->data || v->type != GGML_TYPE_F32 || v->ne[0] != 64 || v->ne[1] != 24 ||
            v->ne[2] != 3 || v->ne[3] != n || !ggml_is_contiguous_to_3(v) || v->nb[3] % sizeof(float)) {
        return 0;
    }
    for (const auto * dst : { gp, qp, vp }) {
        if (overlaps(dst, g) || overlaps(dst, q) || overlaps(dst, v)) {
            return 0;
        }
    }
    if (overlaps(gp, qp) || overlaps(gp, vp) || overlaps(qp, vp)) {
        return 0;
    }
    nemo_pad_qvg<<<dim3(72, n), 128, 0, ctx.stream()>>>(
            (const float *) q->data, (const float *) v->data, (const float *) g->data,
            (float *) qp->data, (float *) vp->data, (float *) gp->data, v->nb[3]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    static const bool logged = [] {
        GGML_LOG_INFO("NemoChonk: combined Q, V and decay padding\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return 2;
}
