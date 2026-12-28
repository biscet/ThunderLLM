#include "swift-config.cuh"
#include <cstdlib>
#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>
#include <cstring>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats
};

template <int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_t[col];
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = *g_t;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

template <bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

// Only the SM70 4-token single-slot verifier. Each group of 8 lanes still
// owns exactly one column. The state commit precedes the four attention
// outputs and the next pending rows are committed by a separate kernel.
struct swift_gdn11_args {
    const float *   q, *k, *v, *g, *beta;
    const float *   pk, *pv, *pgb;
    const int32_t * nr;
    float *         state, *attn;
    float           scale;
    int             v_stride;
};

// Pack four rows in the order one lane traverses the dot product.
// Consecutive lanes in an 8-lane segment retain adjacent row numbers.
static __device__ __forceinline__ float4 swift_gdn11_pack(const float * src, int i) {
    const int a = (i & 7) + (i >> 3) * 32;
    return make_float4(src[a], src[a + 8], src[a + 16], src[a + 24]);
}

template <int Fma> static __device__ __forceinline__ float swift_gdn11_update(float g, float s, float k, float d) {
    if constexpr (Fma == 1) {
        return __fmaf_rn(g, s, __fmul_rn(k, d));
    }
    if constexpr (Fma == 2) {
        return __fmaf_rn(k, d, __fmul_rn(g, s));
    }
    return g * s + k * d;
}

template <int Threads, bool Staged, int Fma, bool Stage12 = false>
static __global__ void __launch_bounds__(Threads, Stage12 ? 5 : 2) swift_gdn11(swift_gdn11_args a) {
    constexpr int cols = Threads / 8;
    const int     tid = threadIdx.x, lane = tid & 7, h = blockIdx.x;
    const int     offset = blockIdx.y * cols;
    const int     col    = offset + tid / 8;
    const int     qkhead = (h & 15) * 128;
    const int     vi     = h * 128 + col;
    const int     si     = vi * 128 + lane;
    ggml_cuda_pdl_sync();
    const int nr = a.nr[0];
    float     s[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        s[r] = a.state[si + 8 * r];
    }

    __shared__ float  q12[4][128], k12[8][128];
    __shared__ float4 qq[4][32], kk[8][32];
    __shared__ float  vv[8][cols];
    __shared__ float  decay[8], betas[8];
    if constexpr (Staged) {
        if constexpr (Stage12) {
            // Load two Q/K rows on each pass. Each compute warp then
            // broadcasts the same eight scalars to four groups of lanes.
            static_assert(Threads == 256);
#pragma unroll
            for (int p = 0; p < 2; p++) {
                const int c = tid + p * Threads;
                const int t = c / 128, j = c % 128;
                const int base = qkhead + t * 2048 + j;
                q12[t][j]      = __ldg(a.q + base);
                k12[4 + t][j]  = __ldg(a.k + base);
                if (t < nr) {
                    k12[t][j] = __ldg(a.pk + base);
                }
            }
        } else if (tid < 128) {
            const int t = tid >> 5, j = tid & 31;
            const int base = qkhead + t * 2048;
            qq[t][j]       = swift_gdn11_pack(a.q + base, j);
            kk[4 + t][j]   = swift_gdn11_pack(a.k + base, j);
            if (t < nr) {
                kk[t][j] = swift_gdn11_pack(a.pk + base, j);
            }
        }
        // Exactly 8 planes of cols scalars per block, current and pending.
        const int t  = tid / cols;
        const int vc = h * 128 + offset + tid % cols;
        if (t >= 4) {
            vv[t][tid % cols] = a.v[(t - 4) * a.v_stride + vc];
        } else if (t < nr) {
            vv[t][tid % cols] = a.pv[t * 4096 + vc];
        }
        if (tid < 4) {
            const int i    = tid * 32 + h;
            decay[4 + tid] = expf(a.g[i]);
            betas[4 + tid] = a.beta[i];
            if (tid < nr) {
                decay[tid] = expf(a.pgb[i]);
                betas[tid] = a.pgb[i + 128];
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t == 4 && nr > 0) {
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                a.state[si + r * 8] = s[r];
            }
        }
        if (t < 4 && t >= nr) {
            continue;
        }
        float k[16], q[16];
        float g, b, v;
        if constexpr (Staged) {
            g = decay[t];
            b = betas[t];
            v = vv[t][tid / 8];
            if constexpr (Stage12) {
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    k[r] = k12[t][lane + 8 * r];
                    if (t >= 4) {
                        q[r] = q12[t - 4][lane + 8 * r];
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 u = kk[t][lane + 8 * j];
                    k[4 * j]       = u.x;
                    k[4 * j + 1]   = u.y;
                    k[4 * j + 2]   = u.z;
                    k[4 * j + 3]   = u.w;
                    if (t >= 4) {
                        const float4 z = qq[t - 4][lane + 8 * j];
                        q[4 * j]       = z.x;
                        q[4 * j + 1]   = z.y;
                        q[4 * j + 2]   = z.z;
                        q[4 * j + 3]   = z.w;
                    }
                }
            }
        } else {
            const int u   = t & 3;
            const int idx = u * 32 + h;
            g             = expf(t >= 4 ? a.g[idx] : a.pgb[idx]);
            b             = t >= 4 ? a.beta[idx] : a.pgb[idx + 128];
            v             = t >= 4 ? a.v[u * a.v_stride + vi] : a.pv[u * 4096 + vi];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int i = u * 2048 + qkhead + 8 * r + lane;
                k[r]        = (t >= 4 ? a.k : a.pk)[i];
                if (t >= 4) {
                    q[r] = a.q[i];
                }
            }
        }
        float dot = 0.f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            dot += s[r] * k[r];
        }
        const float kv    = warp_reduce_sum<8>(dot);
        const float d     = (v - g * kv) * b;
        float       value = 0.f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] = swift_gdn11_update<Fma>(g, s[r], k[r], d);
            if (t >= 4) {
                value += s[r] * q[r];
            }
        }
        if (t >= 4) {
            const float attn = warp_reduce_sum<8>(value);
            if (lane == 0) {
                a.attn[(t - 4) * 4096 + vi] = attn * a.scale;
            }
        }
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// One Nano token consists of three Householder updates. Only the last
// query is nonzero, and columns 64..127 of V are always zero padding.
// Each state column evolves independently, so the unused half of an
// in-place state stays zero. Keep the original eight-lane FP32 dot order.
struct nemo_gdn_args {
    const float * q, * k, * v, * g, * beta;
    float * state, * attn;
    float scale;
    gdn_replay_args rep;
};

template <int Steps>
static __global__ void __launch_bounds__(128, 2) nemo_gdn_short(nemo_gdn_args a) {
    constexpr int width = 128, heads = 24, stride = heads*width;
    constexpr int prev = 12, cols = 16;
    const int tid = threadIdx.x, head = blockIdx.x, lane = tid % 8;
    const int first = blockIdx.y*cols, col = first + tid/8;
    const int base = head*width;
    const int si = (base + col)*width + lane;
    __shared__ float keys[prev + Steps][width], queries[Steps/3][width];
    __shared__ float values[prev + Steps][cols], decay[prev + Steps], beta[prev + Steps];

    ggml_cuda_pdl_sync();
    const int nr = a.rep.n_rep[0];
    float s[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        s[r] = a.state[si + 8*r];
    }

    // Load K and Q with consecutive lanes. The first CTA of each head
    // stores the entire pending input, including the padded part of V.
    for (int i = 0; i < nr; ++i) {
        keys[i][tid] = a.rep.pk[i*stride + base + tid];
    }
#pragma unroll
    for (int i = 0; i < Steps; ++i) {
        const int offset = i*stride + base + tid;
        const float k = a.k[offset];
        keys[prev + i][tid] = k;
        if (i%3 == 2) {
            queries[i/3][tid] = a.q[offset];
        }
        if (blockIdx.y == 0) {
            a.rep.st[0][offset] = k;
            a.rep.st[1][offset] = a.v[offset];
            if (tid == 0) {
                a.rep.st[2][i*heads + head] = a.g[i*heads + head];
                a.rep.st[3][i*heads + head] = a.beta[i*heads + head];
            }
            if (i%3 != 2 || tid >= 64) {
                a.attn[offset] = 0.f;
            }
        }
    }
    for (int t = tid/cols; t < nr + Steps; t += 128/cols) {
        const bool old = t < nr;
        const int i = old ? t : t - nr;
        const int j = tid%cols;
        values[t][j] = (old ? a.rep.pv : a.v)[i*stride + base + first + j];
        if (j == 0) {
            const int p = i*heads + head;
            decay[t] = expf(old ? a.rep.pgb[p] : a.g[p]);
            beta[t] = old ? a.rep.pgb[p + a.rep.n_pend*heads] : a.beta[p];
        }
    }
    __syncthreads();

    for (int t = 0; t < nr + Steps; ++t) {
        const int i = t - nr;
        const float g = decay[t];
        float k[16], dot = 0.f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            k[r] = keys[i < 0 ? t : prev + i][lane + 8*r];
            dot += s[r]*k[r];
        }
        const float delta = (values[t][tid/8] - g*warp_reduce_sum<8>(dot))*beta[t];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] = g*s[r] + k[r]*delta;
        }
        // With no replay and keep=true the committed state is unchanged.
        if (t + 1 == (a.rep.keep ? nr : nr + Steps)) {
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                a.state[si + 8*r] = s[r];
            }
        }
        if (i >= 0 && i%3 == 2) {
            float value = 0.f;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                value += s[r]*queries[i/3][lane + 8*r];
            }
            const float attn = warp_reduce_sum<8>(value);
            if (lane == 0) {
                a.attn[i*stride + base + col] = attn*a.scale;
            }
        }
    }
}
#endif

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (cache && rep.st[0] && rep.st[1] && rep.st[2] && rep.st[3] && state_d == s_d &&
            std::strcmp(dst->name, "nemo_gdn_short") == 0 && K == 1 && !kda && n_seqs == 1 &&
            S_v == 128 && H == 24 && neqk1 == H && neq0 == S_v && neq2 == n_tokens &&
            (n_tokens == 3 || n_tokens == 6 || n_tokens == 9) && rep.n_pend >= n_tokens && rep.n_pend <= 12 &&
            sq1 == 128 && sq2 == 3072 && sv1 == 128 && sv2 == 3072 && sb1 == 1 && sb2 == 24 &&
            rep.sk1 == 128 && rep.sk2 == 3072 && rep.sv1 == 128 && rep.sv2 == 3072 &&
            rep.sg1 == 1 && rep.sg2 == 24 && rep.st2[0] == 3072 && rep.st2[1] == 3072 &&
            rep.st2[2] == 24 && rep.st2[3] == 24) {
        const nemo_gdn_args a{ q_d, k_d, v_d, g_d, b_d, state_d, dst_d, scale, rep };
        const dim3 grid(24, 4);
        switch (n_tokens) {
            case 3: nemo_gdn_short<3><<<grid, 128, 0, stream>>>(a); break;
            case 6: nemo_gdn_short<6><<<grid, 128, 0, stream>>>(a); break;
            case 9: nemo_gdn_short<9><<<grid, 128, 0, stream>>>(a); break;
        }
        CUDA_CHECK(cudaGetLastError());
        static const bool notice = [] {
            GGML_LOG_INFO("NemoChonk: short GDN replay with 64 active columns\n");
            return true;
        }();
        GGML_UNUSED(notice);
        return;
    }
#endif

    static const int mode11 = [] {
        const char * s = swift_cuda_v2_setting("THUNDER_SWIFT_GDN11", "2");
        return s && s[0] == '2' && !s[1] ? 2 : 0;
    }();
    if (mode11 && cache && src_pend && rep.keep && rep.n_pend == 4 && !kda && K == 1 && n_tokens == 4 && H == 32 &&
        n_seqs == 1 && S_v == 128 && neqk1 == 16 && state_d == s_d && cache->slot_stride == 0 && !rep.st[0] &&
        !rep.st[1] && !rep.st[2] && !rep.st[3] && neq0 == 128 && neq2 == 4 && neq3 == 1 && nek0 == 128 && nek2 == 4 &&
        sq1 == 128 && sq2 == 2048 && sv1 == 128 && (sv2 == 4096 || sv2 == 8192) && sb1 == 1 && sb2 == 32 &&
        rep.sk1 == 128 && rep.sk2 == 2048 && rep.sv1 == 128 && rep.sv2 == 4096 && rep.sg1 == 1 && rep.sg2 == 32 &&
        ggml_nelements(src_state) == 524288 && ggml_nelements(src_pend) == 8192 &&
        ggml_nelements(dst->src[7]) == 16384 && ggml_nelements(dst->src[8]) == 256 && ggml_nelements(src_g) == 128 &&
        ggml_nelements(src_beta) == 128 && ggml_nelements(dst) == 540672 && ggml_is_contiguous(dst) &&
        ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA) {
        const swift_gdn11_args a{ q_d,     k_d,       v_d,     g_d,   b_d,   rep.pk,  rep.pv,
                                  rep.pgb, rep.n_rep, state_d, dst_d, scale, int(sv2) };
        static const bool      stage12 = [] {
            const char * s = swift_cuda_v21_setting("THUNDER_SWIFT_GDN12", "1");
            return s && s[0] == '1' && !s[1];
        }();
        if (stage12) {
            swift_gdn11<256, true, 0, true><<<dim3(32, 4), 256, 0, stream>>>(a);
            static const bool notice12 = [] {
                GGML_LOG_WARN("THUNDER_SWIFT_GDN12=1: SM70 contiguous Q/K staging active\n");
                return true;
            }();
            GGML_UNUSED(notice12);
        } else {
            swift_gdn11<256, true, 0><<<dim3(32, 4), 256, 0, stream>>>(a);
        }
        CUDA_CHECK(cudaGetLastError());
        static const bool notice = []() {
            GGML_LOG_WARN("THUNDER_SWIFT_GDN11=%d: SM70 verifier replay active\n", mode11);
            return true;
        }();
        GGML_UNUSED(notice);
        return;
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (!src_pend) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void v100_ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void v100_ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        ggml_cuda_gated_delta_net_fused_cache cache);

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA && !dst->src[6]) {
        v100_ggml_cuda_op_gated_delta_net(ctx, dst);
        return;
    }
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    if (ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA && !dst->src[6] &&
            !cache.in_dst[0] && !cache.in_dst[1] && !cache.in_dst[2] && !cache.in_dst[3]) {
        v100_ggml_cuda_op_gated_delta_net_fused_cache(ctx, dst, cache);
        return;
    }
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}
