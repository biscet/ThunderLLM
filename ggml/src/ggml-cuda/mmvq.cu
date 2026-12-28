#include "convert.cuh"
#include "ggml-cuda-expert.cuh"
#include "mmvf-narrow.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "swift-config.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2) || defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MMID_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// On Volta the dedicated MoE kernel tolerates more tokens per block than MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}




static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_volta(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return MMVQ_MMID_MAX_BATCH_VOLTA;
        default:
            return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_VOLTA) {
            return get_mmvq_mmid_max_batch_volta(type);
        }
        if (cc == GGML_CUDA_CC_PASCAL || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_K:
                return ne11 <= 7;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    return get_mmvq_mmid_max_batch_volta(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool wide_four_warps = false>
__launch_bounds__((wide_four_warps ? 4 : calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters))*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, const ggml_cuda_expert_lut lut) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = wide_four_warps ? 4 : calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    channel_x  = shared_expert ? 0 : ncols_dst == 1 && ids ? ids[channel_dst] : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;



    const int expert_local = shared_expert || ids == nullptr ? (int) channel_x : ggml_cuda_expert_local(lut, (int) channel_x);
    if (expert_local < 0) {
        if (threadIdx.y == 0) {
            float * dst_e = dst + sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;
            for (int i = threadIdx.x; i < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_x); i += warp_size) {
                dst_e[i] = 0.0f;
            }
        }
        return;
    }


    const uint32_t channel_x_local = shared_expert ? 0 : (uint32_t) expert_local;



    if (!shared_expert && fusion.expert_ptrs != nullptr) {
        vx = fusion.expert_ptrs[channel_x_local];
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    if (!shared_expert && use_gate && fusion.expert_ptrs_gate != nullptr) {
        vgate = fusion.expert_ptrs_gate[channel_x_local];
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x_local : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x_local : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x_local : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + (fusion.expert_ptrs != nullptr ? 0 : channel_x_local*stride_channel_x) + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_x)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
// Each nibble selects one byte of the grid word or its packed negative.
static __device__ __forceinline__ uint32_t iq3_sign_selector(uint32_t s) {
    uint32_t sel = 0x32103210u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sel |= (s & (1u << i)) << (3*i + 2);
    }
    return sel;
}

template <ggml_type type, bool wide>
static __device__ __forceinline__ float iq3_moe_dot(
        const void * vx, int bx, int sub, const int * y, const uint32_t * grid, const uint32_t * signs) {
    constexpr bool xxs = type == GGML_TYPE_IQ3_XXS;
    using block_t = std::conditional_t<xxs, block_iq3_xxs, block_iq3_s>;
    const block_t & x = ((const block_t *) vx)[bx];
    uint32_t idx[2];
    if constexpr (wide) {
        // An IQ3_XXS block is 98 bytes. The indices start on a halfword
        // boundary, between a scale and 32 bytes of signs and scales.
        // All three aligned words therefore stay inside this block.
        static_assert(xxs && sizeof(block_t) == 98, "unexpected IQ3 layout");
        const uintptr_t start = uintptr_t(x.qs + 8*sub);
        const auto * p = (const uint32_t *) (start & ~uintptr_t(3));
        const int shift = (start & 2)*8;
        idx[0] = __funnelshift_r(p[0], p[1], shift);
        idx[1] = __funnelshift_r(p[1], p[2], shift);
    } else {
        idx[0] = get_int_b2(x.qs, 2*sub);
        idx[1] = get_int_b2(x.qs, 2*sub + 1);
    }
    uint32_t aux, high = 0;
    if constexpr (xxs) {
        aux = get_int_b2(x.qs, QK_K/16 + sub);
    } else {
        aux  = get_int_b2(x.signs, sub);
        high = x.qh[sub];
    }

    int sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t sel = signs[(aux >> ((xxs ? 7 : 8)*j)) & (xxs ? 127u : 255u)];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int pos = 2*j + h;
            const int id  = ((idx[pos/4] >> (8*(pos%4))) & 255) | ((high << (8-pos)) & 256);
            const uint32_t q = grid[id];
            // Every grid byte is positive, so each byte borrows once on negation.
            const int signed_q = __byte_perm(q, 0x01010100u - q, sel >> (16*h));
            sum = ggml_cuda_dp4a(signed_q, y[pos + 1], sum);
        }
    }
    if constexpr (xxs) {
        sum = (int(aux >> 28)*sum + sum/2)/2;
    } else {
        sum *= 1 + 2*((x.scales[sub/2] >> ((sub & 1)*4)) & 15);
    }
    const float d = __half2float(x.d) * __half2float(__ushort_as_half((unsigned short) y[0]));
    return d * sum;
}

// One CTA shares a contiguous Q8_1 row and both decode tables across four warps.
// In the short projection, four groups of eight lanes can each compute a
// full row without leaving a quarter of the warp idle.
template <ggml_type type, int k, int rows, bool quad = false, bool wide = false, bool direct = false>
static __global__ void __launch_bounds__(128) mul_mat_vec_iq3_moe(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ vy, const int32_t * __restrict__ ids,
        float * __restrict__ dst, int sy, int cy, int sd, int cd, int ids_stride, int sx,
        const ggml_cuda_expert_lut lut, const char * const * expert_ptrs) {
    constexpr bool xxs = type == GGML_TYPE_IQ3_XXS;
    constexpr int ngrid = xxs ? 256 : 512;
    constexpr int nsign = xxs ? 128 : 256;
    constexpr int words = (k/QK8_1)*(sizeof(block_q8_1)/sizeof(int));
    __shared__ uint32_t grid[ngrid], signs[nsign];
    __shared__ int staging[direct ? 1 : words];

    const int tid = 32*threadIdx.y + threadIdx.x;
    const int ch  = blockIdx.y;
    const int tok = blockIdx.z;
    static_assert(!quad || k == 768, "eight lanes need exactly three IQ3 blocks");
    constexpr int width = quad ? 8 : 32;
    const int lane = threadIdx.x % width;
    const int row = ((4*blockIdx.x + threadIdx.y)*(32/width) + threadIdx.x/width)*rows;
    ggml_cuda_pdl_sync();
    const int id = ggml_cuda_expert_local(lut, ids[ch + tok*ids_stride]);
    const int * src = (const int *) (vy + ch*sy + tok*cy);
    const int * y = direct ? src : staging;
    if constexpr (!direct) {
#pragma unroll
        for (int i = tid; i < words; i += 128) {
            staging[i] = src[i];
        }
    }
#pragma unroll
    for (int i = tid; i < ngrid; i += 128) {
        grid[i] = xxs ? iq3xxs_grid[i] : iq3s_grid[i];
    }
#pragma unroll
    for (int i = tid; i < nsign; i += 128) {
        signs[i] = iq3_sign_selector(xxs ? (i | ((__popc(i) & 1) << 7)) : i);
    }
    __syncthreads();

    float tmp[rows] = {};
    if (id >= 0) {
        const void * weights = expert_ptrs ? (const void *) expert_ptrs[id] : vx;
        const int base = expert_ptrs ? 0 : id*sx;
        if constexpr (quad) {
            // The old 32-lane tree starts with offsets 16 and 8. Lanes
            // 24..31 supplied zero. Reproduce (q0 + q16) + q8 explicitly.
#pragma unroll
            for (int i = 0; i < rows; ++i) {
                const int bx = base + (row + i)*3;
                const float a = iq3_moe_dot<type, wide>(weights, bx,     lane, y + 9*lane,      grid, signs);
                const float b = iq3_moe_dot<type, wide>(weights, bx + 1, lane, y + 9*(lane+8),  grid, signs);
                const float c = iq3_moe_dot<type, wide>(weights, bx + 2, lane, y + 9*(lane+16), grid, signs);
                tmp[i] = __fadd_rn(__fadd_rn(a, c), b);
            }
        } else {
#pragma unroll 1
            for (int q = threadIdx.x; q < k/QK8_1; q += 32) {
#pragma unroll
                for (int i = 0; i < rows; ++i) {
                    const int bx = base + (row + i)*(k/QK_K) + q/8;
                    tmp[i] += iq3_moe_dot<type, wide>(weights, bx, q%8, y + 9*q, grid, signs);
                }
            }
        }
    }
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int i = 0; i < rows; ++i) {
        const float val = warp_reduce_sum<width>(tmp[i]);
        if (lane == 0) {
            const int off = tok*cd + ch*sd + row + i;
            dst[off] = val;
        }
    }
}
#endif

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// swiglu: MUL_MAT_ID epilogue, the weight rows are interleaved (2r gate, 2r+1 up) and dst is the
// F16 H of silu(gate) * up, one row per pair. c_rows_per_block must be even so that a pair is never
// split across two blocks; the launch builds the grid from the same c_rows_per_block.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false, bool swiglu = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        void * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const ggml_cuda_expert_lut lut) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = (float *) dst_ptr;


    __half * dst_h = (__half *) dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0             = c_rows_per_block * (blockIdx.x + blockIdx.z * gridDim.x);
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const uint32_t channel_x = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);



    const int expert_local = shared_expert ? 0 : ggml_cuda_expert_local(lut, (int) channel_x);
    if (expert_local < 0) {
        if constexpr (swiglu) {


            if (threadIdx.x < c_rows_per_block/2 && uint32_t(row0 + threadIdx.x) < nrows_x) {
                dst_h[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0/2 + threadIdx.x] = __float2half(0.0f);
            }
        } else if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }


    const uint32_t channel_x_local = (uint32_t) expert_local;



    if (!shared_expert && fusion.expert_ptrs != nullptr) {
        vx = fusion.expert_ptrs[channel_x_local];
    }


    if (!shared_expert && use_gate && fusion.expert_ptrs_gate != nullptr) {
        vgate = fusion.expert_ptrs_gate[channel_x_local];
    }

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = (fusion.expert_ptrs != nullptr ? 0 : channel_x_local*stride_channel_x) + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if constexpr (swiglu) {



        if (threadIdx.x < c_rows_per_block/2 && uint32_t(row0 + threadIdx.x) < nrows_x) {
            const float h = ggml_cuda_op_silu_single(tmp[2*threadIdx.x]) * tmp[2*threadIdx.x + 1];
            dst_h[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0/2 + threadIdx.x] = __float2half(h);
        }
    } else if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x_local*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x_local];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x_local];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
    if constexpr (swiglu) {
        GGML_UNUSED_VARS(dst);
    } else {
        GGML_UNUSED_VARS(dst_h);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

// Each CTA owns one row. Keep the two-row MMVQ kernel's lane partition,
// per-thread accumulation order, warp order and final writer lane.
__launch_bounds__(128, 1) static __global__ void swift_hc4_q8_0(const void * __restrict__ vx,
                                                                const void * __restrict__ vy,
                                                                float * __restrict__ dst,
                                                                const uint32_t stride_col_dst) {
    constexpr int qk     = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qk;
    constexpr int qi     = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qi;
    constexpr int vdr    = get_vdr_mmvq(GGML_TYPE_Q8_0);
    constexpr int blocks = 8192 / qk;
    constexpr int step   = vdr * 4 * 32 / qi;
    static_assert(qk == QK8_1 && blocks == 256 && step == 32 && qi / vdr == 4, "Unexpected Q8_0 MMVQ lane partition");
    const int          row    = blockIdx.x;
    const int          warp   = threadIdx.y;
    const int          lane   = threadIdx.x;
    const int          tid    = 32 * warp + lane;
    const int          kqs    = vdr * (tid % (qi / vdr));
    const block_q8_1 * y      = (const block_q8_1 *) vy;
    float              tmp[4] = {};
    ggml_cuda_pdl_sync();
#pragma unroll 4
    for (int it = 0; it < blocks / step; ++it) {
        const int kbx = tid / (qi / vdr) + it * step;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tmp[j] += vec_dot_q8_0_q8_1(vx, &y[j * blocks + kbx], row * blocks + kbx, kqs);
        }
    }

    // Transpose across warps so each warp finishes one column concurrently.
    __shared__ float partial[4][4][32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        partial[warp][j][lane] = tmp[j];
    }
    __syncthreads();
    float sum = partial[0][warp][lane];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
        sum += partial[w][warp][lane];
    }
    sum = warp_reduce_sum<32>(sum);
    if (lane == (row & 1)) {
        dst[warp * stride_col_dst + row] = sum;
    }
}

static __global__ void swift_hc7_act(const void * __restrict__ vx,
                                     const void * __restrict__ vy,
                                     float * __restrict__ dst,
                                     half * __restrict__ h,
                                     float sc,
                                     float bias,
                                     float * __restrict__ mirror) {
    constexpr int qk     = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qk;
    constexpr int qi     = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qi;
    constexpr int vdr    = get_vdr_mmvq(GGML_TYPE_Q8_0);
    constexpr int blocks = 8192 / qk;
    constexpr int step   = vdr * 4 * 32 / qi;
    static_assert(qk == QK8_1 && blocks == 256 && step == 32 && qi / vdr == 4, "Unexpected Q8_0 MMVQ lane partition");
    const int          row    = blockIdx.x;
    const int          warp   = threadIdx.y;
    const int          lane   = threadIdx.x;
    const int          tid    = 32 * warp + lane;
    const int          kqs    = vdr * (tid % (qi / vdr));
    const block_q8_1 * y      = (const block_q8_1 *) vy;
    float              tmp[4] = {};
    ggml_cuda_pdl_sync();
#pragma unroll 4
    for (int it = 0; it < blocks / step; ++it) {
        const int kbx = tid / (qi / vdr) + it * step;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tmp[j] += vec_dot_q8_0_q8_1(vx, &y[j * blocks + kbx], row * blocks + kbx, kqs);
        }
    }

    // Transpose across warps so each warp finishes one column concurrently.
    __shared__ float partial[4][4][32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        partial[warp][j][lane] = tmp[j];
    }
    __syncthreads();
    float sum = partial[0][warp][lane];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
        sum += partial[w][warp][lane];
    }
    sum = warp_reduce_sum<32>(sum);
    if (lane == (row & 1)) {
        const float u         = sc * sum + bias;
        dst[warp * 260 + row] = u;
        if (row < 256) {
            h[warp * 256 + row] = __float2half_rn(ggml_cuda_op_silu_single(u));
        } else if (mirror) {
            mirror[warp * 260 + row - 256] = u;
        }
    }
}

void swift_hc7_down(const void *       w,
                    const block_q8_1 * q,
                    float *            scaled,
                    half *             h,
                    float              sc,
                    float              bias,
                    cudaStream_t       stream,
                    float *            mirror);

void swift_hc7_down(const void *       w,
                    const block_q8_1 * q,
                    float *            scaled,
                    half *             h,
                    float              sc,
                    float              bias,
                    cudaStream_t       stream,
                    float *            mirror) {
    swift_hc7_act<<<260, dim3(32, 4), 0, stream>>>(w, q, scaled, h, sc, bias, mirror);
    CUDA_CHECK(cudaGetLastError());
}

void swift_hc6_down(const void * w, const block_q8_1 * q, float * dst, cudaStream_t stream);

void swift_hc6_down(const void * w, const block_q8_1 * q, float * dst, cudaStream_t stream) {
    swift_hc4_q8_0<<<260, dim3(32, 4), 0, stream>>>(w, q, dst, 260);
    CUDA_CHECK(cudaGetLastError());
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, const ggml_cuda_expert_lut lut, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    if constexpr (type == GGML_TYPE_Q8_0 && c_ncols_dst == 4 && !small_k && !halve_iters) {
        static const bool hc4 = [] {
            const char * s = swift_cuda_setting("THUNDER_SWIFT_HC4", "1");
            return s && std::strcmp(s, "1") == 0;
        }();
        if (hc4 && ncols_x == 8192 && nrows_x == 260 && stride_row_x == 256 && stride_col_y == 256 &&
            stride_col_dst >= 260 && !ids && !has_fusion && !fusion.shared_up && !fusion.expert_ptrs &&
            block_nums.x == 130 && block_nums.y == 1 && block_nums.z == 1 && block_dims.x == 32 && block_dims.y == 4 &&
            block_dims.z == 1 && ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_VOLTA) {
            static const bool announced = [] {
                GGML_LOG_INFO("SM70 Swift HC4 Q8_0 active (8192 x 260 x 4, 260 CTAs)\n");
                return true;
            }();
            GGML_UNUSED(announced);
            const ggml_cuda_kernel_launch_params p(dim3(260), block_dims, 0, stream);
            ggml_cuda_kernel_launch(swift_hc4_q8_0, p, vx, vy, dst, stride_col_dst);
            return;
        }
    }

    // V100 uses four warps for 2--4 MMVQ columns. Keep the same K reduction partition for wider dense verifier blocks.
    if constexpr (c_ncols_dst >= 5 && c_ncols_dst <= 8 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0)) {
        static const bool enabled = [] { const char *s = std::getenv("QWEN38_WIDE_MMVQ_FOUR_WARPS"); return s && std::strcmp(s,"1") == 0; }();
        if (enabled && !ids && ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_VOLTA) {
            static const bool announced = [] { GGML_LOG_INFO("SM70 wide MMVQ four-warp kernel active: type=%d columns=%d\n", int(type), c_ncols_dst); return true; }();
            GGML_UNUSED(announced);
            dim3 wide_dims = block_dims;
            wide_dims.y = 4;
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, wide_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, true>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut);
            return;
        }
    }
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut);
}

// Group adjacent routes for the same row range. No change to the dot
// products, token/route order in memory, or final reduction order.
static unsigned int swift_tile6(const char * flag) {
    const char * v = swift_cuda_setting(flag, "16");
    const int    n = v ? atoi(v) : 0;
    return n >= 4 && n <= 256 && (n & (n - 1)) == 0 ? n : 512;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// V100, four-token verifier. No changes to the GGUF representation or
// the block order in any dot product. The dispatch checks bank alignment.
static bool swift_moe12_enabled() {
    static const bool enabled = []() {
        const char * s = swift_cuda_v21_setting("THUNDER_SWIFT_MOE12", "1");
        return s && !std::strcmp(s, "1");
    }();
    return enabled;
}

// Load the Q4_K/Q5_K scale header in one aligned transaction. A byte
// permutation selects the two subblock scales followed by the two mins.
// For subblocks 4..7, the low four bits are stored separately.
template <ggml_type type>
static __device__ __forceinline__ float swift_q45_12(const void * __restrict__ bank,
                                                     const block_q8_1 * __restrict__ y,
                                                     int block,
                                                     int kqs) {
    static_assert(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K, "Expected Q4_K or Q5_K");
    using W = typename std::conditional<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>::type;
    static_assert(sizeof(W) % 16 == 0, "Expected aligned blocks");
    const W *      b     = (const W *) bank + block;
    const int      group = kqs / 8;
    const int      lane  = kqs / 2 % 4;
    const int *    p     = (const int *) b->qs + group * 8 + lane;
    const uint32_t v[2]  = { uint32_t(p[0]), uint32_t(p[4]) };
    uint32_t       vh[2] = {};
    if constexpr (type == GGML_TYPE_Q5_K) {
        const auto * h = (const uint32_t *) b->qh + lane;
        vh[0]          = h[0] >> (group * 2);
        vh[1]          = h[4] >> (group * 2);
    }
    int   u[4];
    float d[2];
#    pragma unroll
    for (int i = 0; i < 2; ++i) {
        const auto & x  = y[group * 2 + i];
        d[i]            = __low2float(x.ds);
        const int * src = (const int *) x.qs + lane;
        u[2 * i]        = src[0];
        u[2 * i + 1]    = src[4];
    }
    const uint4    h        = __ldg((const uint4 *) b);
    const float2   dm       = __half22float2(__halves2half2(__ushort_as_half(h.x), __ushort_as_half(h.x >> 16)));
    const unsigned pos      = (group & 1) ? 0x7632 : 0x5410;
    const unsigned scmn     = __byte_perm(h.y, h.z, pos);
    const unsigned nh       = __byte_perm(h.w, h.w >> 4, pos);
    const unsigned mask     = (group & 2) ? 0x0f0f0f0f : 0;
    const unsigned adjusted = scmn >> (group & 2);
    const unsigned sel      = ((adjusted & ~mask) | (nh & mask)) & 0x3f3f3f3f;
    float          sumd = 0.f, summ = 0.f;
#    pragma unroll
    for (int i = 0; i < 2; i++) {
        int dot = 0, ones = 0;
#    pragma unroll
        for (int j = 0; j < 2; j++) {
            unsigned val = (v[j] >> (4 * i)) & 0x0f0f0f0f;
            if constexpr (type == GGML_TYPE_Q5_K) {
                val |= (vh[j] << (4 - i)) & 0x10101010;
            }
            dot  = ggml_cuda_dp4a(val, u[2 * i + j], dot);
            ones = ggml_cuda_dp4a(0x01010101, u[2 * i + j], ones);
        }
        sumd += d[i] * (dot * int((sel >> (8 * i)) & 255));
        summ += d[i] * (ones * int((sel >> (16 + 8 * i)) & 255));
    }
    return dm.x * sumd - dm.y * summ;
}

// Q6_K blocks alternate 0 and 2 modulo 4. Extract two adjacent words
// from three aligned loads. Both arrays are followed by in-block data,
// so even the last read stays inside a 210-byte block.
static __device__ __forceinline__ void swift_u64_12(const unsigned char * bank, int index, int (&dst)[2]) {
    const auto *   q = (const unsigned *) (bank + (index & ~3));
    const unsigned p = __ldg(q), m = __ldg(q + 1), n = __ldg(q + 2);
    const int      sel = (index & 2) ? 0x5432 : 0x3210;
    dst[0]             = __byte_perm(p, m, sel);
    dst[1]             = __byte_perm(m, n, sel);
}

static __device__ __forceinline__ float swift_q6_12(const void * __restrict__ bank,
                                                    const block_q8_1 * __restrict__ y,
                                                    int block,
                                                    int kqs) {
    static_assert(sizeof(block_q6_K) == 210, "Expected Q6_K");
    const auto * b     = (const block_q6_K *) bank + block;
    const int    ng    = kqs / 16;
    const int    bit   = (kqs / 8) & 1;
    const int    g0    = ng * 4 + bit;
    const int    scale = ng * 8 + (kqs % 16) / 4;
    int          vl[2], vh[2], u[4];
    float        d[2];
    swift_u64_12((const unsigned char *) bank, block * 210 + kqs * 4, vl);
    swift_u64_12((const unsigned char *) bank, block * 210 + 128 + (ng * 8 + kqs % 8) * 4, vh);
#    pragma unroll
    for (int j = 0; j < 2; j++) {
        vh[j] >>= 2 * bit;
        d[j]         = __low2float(y[g0 + 2 * j].ds);
        u[j * 2]     = get_int_b4(y[g0 + 2 * j].qs, kqs % 8);
        u[j * 2 + 1] = get_int_b4(y[g0 + 2 * j].qs, kqs % 8 + 1);
    }
    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, b->scales + scale, b->d, d);
}

// Reduce rows a and b together, with the original XOR tree. Each
// half-warp keeps one row after the first addition.
static __device__ __forceinline__ float swift_pack12(float a, float b, int offset) {
    const bool hi = (threadIdx.x & offset) != 0;
    return (hi ? b : a) + ggml_cuda_shfl_xor(hi ? a : b, offset, 32);
}

template <ggml_type type>
__launch_bounds__(128, 2) static __global__ void swift_gate12(const void * __restrict__ bank,
                                                              const block_q8_1 * __restrict__ inputs,
                                                              const int32_t * __restrict__ ids,
                                                              half * __restrict__ out) {
    const int lane  = threadIdx.x;
    const int token = threadIdx.y;
    const int route = blockIdx.y;
    const int slot  = token * 8 + route;
    const int tile  = 16 * blockIdx.z + 2 * blockIdx.x;
    ggml_cuda_pdl_sync();
    int expert, peer;
#    if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if constexpr (type == GGML_TYPE_IQ4_XS) {
        // Pair outermost matching routes, then the remaining two if
        // all four tokens selected this expert. Both partners agree on
        // their pair. The lower slot computes the first output row for
        // both tokens, the upper slot computes the second row for both.
        const int scan = __ldg(ids + (lane / 8) * 256 + (lane % 8));
        unsigned  mask = __match_any_sync(0xffffffff, scan);
        expert         = __shfl_sync(0xffffffff, scan, slot);
        mask           = __shfl_sync(0xffffffff, mask, slot);
        int low = __ffs(mask) - 1, high = 31 - __clz(mask);
        if (slot != low && slot != high) {
            mask ^= (1u << low) | (1u << high);
            low  = __ffs(mask) - 1;
            high = 31 - __clz(mask);
        }
        peer = slot == low ? high : slot == high ? low : slot;
    } else
#    endif
    {
        expert = __ldg(ids + token * 256 + route);
        peer   = slot;
    }
    if (unsigned(expert) >= 256u) {
        if (lane == 0) {
            out[slot * 512 + tile]     = __float2half(0.f);
            out[slot * 512 + tile + 1] = __float2half(0.f);
        }
        return;
    }
    if constexpr (type == GGML_TYPE_IQ4_XS) {
        if (peer != slot) {
            const int pair = tile + int(slot > peer);
            const int base = expert * 8192 + pair * 16;
            const int kqs  = 4 * (lane % 8);
            float     a[2] = {}, b[2] = {};
#    pragma unroll 1
            for (int k = 0; k < 2; k++) {
                const int    block = lane / 8 + k * 4;
                const auto * ya    = inputs + 64 * token + block * 8;
                const auto * yb    = inputs + 64 * (peer / 8) + block * 8;
#    pragma unroll
                for (int i = 0; i < 2; i++) {
                    a[i] += vec_dot_iq4_xs_q8_1(bank, ya, base + i * 8 + block, kqs);
                    b[i] += vec_dot_iq4_xs_q8_1(bank, yb, base + i * 8 + block, kqs);
                }
            }
            ggml_cuda_pdl_lc();
            const float p = warp_reduce_sum<16>(swift_pack12(a[0], b[0], 16));
            const float q = warp_reduce_sum<16>(swift_pack12(a[1], b[1], 16));
            if (!(lane & 15)) {
                out[(lane ? peer : slot) * 512 + pair] = __float2half(ggml_cuda_op_silu_single(p) * q);
            }
            return;
        }
    }
    const int          base   = expert * 8192 + tile * 16;
    const block_q8_1 * y      = inputs + 64 * token;
    constexpr int      step   = type == GGML_TYPE_IQ4_XS ? 4 : 2;
    const int          kqs    = step * (lane % (32 / step));
    float              tmp[4] = {};
#    pragma unroll 1
    for (int k = 0; k < 8 / step; k++) {
        const int block = lane / (32 / step) + k * step;
#    pragma unroll
        for (int i = 0; i < 4; i++) {
            if constexpr (type == GGML_TYPE_IQ4_XS) {
                tmp[i] += vec_dot_iq4_xs_q8_1(bank, y + block * 8, base + i * 8 + block, kqs);
            } else {
                tmp[i] += swift_q45_12<type>(bank, y + block * 8, base + i * 8 + block, kqs);
            }
        }
    }
    ggml_cuda_pdl_lc();
#    pragma unroll
    for (int i = 0; i < 4; i++) {
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
    }
    if (lane == 0) {
#    pragma unroll
        for (int j = 0; j < 2; j++) {
            const float h              = ggml_cuda_op_silu_single(tmp[2 * j]) * tmp[2 * j + 1];
            out[slot * 512 + tile + j] = __float2half(h);
        }
    }
}
#endif
// The local Swift bank is [2048,1024,256], with two adjacent gate/up
// rows per output. Every warp keeps both the source lane partition and
// the F32 accumulation order of mul_mat_vec_q_moe. No expert is pruned.
// Mode 1 fixes the geometry, 2 partially unrolls K, 3/4 issue L2 hints,
// 5 groups consecutive row pairs per CTA, 6 reuses inputs for two pairs.
template <ggml_type type, int mode>
__launch_bounds__(128, 2) static __global__ void swift_gate11(const void * __restrict__ bank,
                                                              const block_q8_1 * __restrict__ inputs,
                                                              const int32_t * __restrict__ ids,
                                                              half * __restrict__ out) {
    constexpr int              qk       = ggml_cuda_type_traits<type>::qk;
    constexpr int              qi       = ggml_cuda_type_traits<type>::qi;
    constexpr int              vdr      = get_vdr_mmvq(type);
    constexpr int              step     = vdr * 32 / qi;
    constexpr int              per_warp = mode == 6 ? 2 : 1;
    constexpr int              rows     = 2 * per_warp;
    constexpr vec_dot_q_cuda_t dot      = get_vec_dot_q_cuda(type);
    static_assert(qk == 256 && (step == 2 || step == 4), "Unexpected MoE partition");
    const int lane   = threadIdx.x;
    const int token  = mode == 5 ? int(blockIdx.x & 3) : int(threadIdx.y);
    const int route  = blockIdx.y;
    const int px     = mode == 5 ? int(blockIdx.x & ~3u) + int(threadIdx.y) : int(blockIdx.x);
    const int pair   = 16 * int(blockIdx.z) + per_warp * px;
    const int output = (token * 8 + route) * 512 + pair;
    ggml_cuda_pdl_sync();
    const int expert = __ldg(ids + token * 256 + route);
    if (unsigned(expert) >= 256u) {
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < per_warp; ++j) {
                out[output + j] = __float2half(0.f);
            }
        }
        return;
    }
    const int          base = expert * 8192 + pair * 16;
    const block_q8_1 * y    = inputs + 64 * token;
    if constexpr (mode == 3 || mode == 4) {
        // Each row pair is at least 2176 bytes. Request sectors in the
        // second half now, or warm the corresponding pair one tile ahead.
        constexpr int bs = ggml_cuda_type_traits<type>::bs;
        static_assert(bs >= 136, "Unexpected MoE block size");
        if constexpr (mode == 3) {
            ggml_cuda_prefetch_l2((const char *) bank + (base + 8) * bs + lane * 32);
        } else if (pair + 16 < 512) {
            ggml_cuda_prefetch_l2((const char *) bank + (base + 16 * 16) * bs + lane * 64);
        }
    }

    float         tmp[rows] = {};
    const int     kqs       = vdr * (lane % (qi / vdr));
    const int     first     = lane / (qi / vdr);
    constexpr int unroll_k  = mode == 2 ? 2 : 1;
#pragma unroll unroll_k
    for (int k = 0; k < 8 / step; ++k) {
        const int block = first + k * step;
#pragma unroll
        for (int i = 0; i < rows; ++i) {
            tmp[i] += dot(bank, y + block * (qk / QK8_1), base + i * 8 + block, kqs);
        }
    }
    ggml_cuda_pdl_lc();
#pragma unroll
    for (int i = 0; i < rows; ++i) {
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < per_warp; ++j) {
            const float h   = ggml_cuda_op_silu_single(tmp[2 * j]) * tmp[2 * j + 1];
            out[output + j] = __float2half(h);
        }
    }
}

static bool swift_gate11_local(const ggml_cuda_expert_lut & lut) {
    if (lut.n != 256 || !lut.host || !lut.map) {
        return false;
    }
    for (int i = 0; i < 256; ++i) {
        if (lut.host[i] != i) {
            return false;
        }
    }
    return true;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// ---- int8 decoder (replaces the 1Cat FP8 decoder) ----

// Byte i of q.x and q.y hold the two int8 values of the i-th half2. Xor flips the sign bit,
// so each byte becomes an offset-binary u in [0, 255]. Byte i of x and y are merged into
// (1024 + u0, 1024 + u1) with the f16 bits of 1024 (0x6400) or-ed in: 1024..1279 are exactly
// representable in f16, so subtracting 1152 gives the signed values without rounding.
__device__ __forceinline__ void s8x8_to_half2x4(uint2 q, half2 out[4]) {
    const unsigned x         = q.x ^ 0x80808080u;
    const unsigned y         = q.y ^ 0x80808080u;
    const unsigned bias_bits = 0x64806480u;  // f16 1152, 1152
    const half2    bias      = *reinterpret_cast<const half2 *>(&bias_bits);
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        // bytes (x_i, x_0, y_i, x_0): the two filler bytes are masked off before or-ing in 0x64
        const unsigned packed = (__byte_perm(x, y, 0x0400u + 0x0101u * i) & 0x00FF00FFu) | 0x64006400u;
        out[i]                = __hsub2(*reinterpret_cast<const half2 *>(&packed), bias);
    }
}

// ---- 1Cat fp8_qpn8_sm70.cu:168-175 (mma.m8n8k4 macro, unchanged) ----

#    define Q8_SKINNY_MMA_8N8K4(C, A0, A1, B0, B1)                                                           \
        asm volatile(                                                                                        \
            "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                                               \
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                                                \
            "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                                                   \
            : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]), "+f"(C[6]), "+f"(C[7]) \
            : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

template <int experts_per_thread, bool use_limit>
__device__ void swift_soft11(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#    pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    float sum = 0.f;

#    pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#    pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int mode>
static __device__ __forceinline__ void swift_select11(const float * logits,
                                                      float *       weights,
                                                      int32_t *     ids,
                                                      float         clamp_val,
                                                      float         scale_val,
                                                      int *         peer_ids) {
    const int row  = (threadIdx.x / 32);
    const int lane = threadIdx.x % 32;
    float     wt[8];
    ggml_cuda_pdl_sync();
#    pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (row < 4) {
            wt[i] = logits[256 * row + 32 * i + lane];
        }
    }
    __syncthreads();
    if (row >= 4) {
        return;
    }
    swift_soft11<8, false>(wt, 256, lane);
    int order[8];
#    pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
        order[i] = lane + 32 * i;
    }
    if constexpr (mode == 2) {
        // Odd-even transposition only exchanges adjacent out-of-order pairs.
        // Equal values therefore remain in ascending expert-ID order.
#    pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
#    pragma unroll
            for (int p = pass & 1; p < 7; p += 2) {
                float a = wt[p], b = wt[p + 1];
                int   ia = order[p], ib = order[p + 1];
                bool  take   = b > a;
                wt[p]        = take ? b : a;
                wt[p + 1]    = take ? a : b;
                order[p]     = take ? ib : ia;
                order[p + 1] = take ? ia : ib;
            }
        }
    }

    ggml_cuda_pdl_lc();
    float selected = 0.f;
    float sum      = 0.f;
#    pragma unroll
    for (int k = 0; k < 8; ++k) {
        float              local      = wt[0];
        int                expert     = order[0];
        // The common case needs only one float shuffle per reduction
        // level. Only tied maxima require an independent ID reduction.
        const float        best       = warp_reduce_max<32>(local);
        bool               take       = local == best;
        const unsigned int candidates = (unsigned int) ggml_cuda_ballot(take);
        if ((candidates & (candidates - 1)) != 0) {
            int id = take ? expert : 256;
#    pragma unroll
            for (int bit = 16; bit > 0; bit >>= 1) {
                id = min(id, ggml_cuda_shfl_xor(id, bit, 32));
            }
            take = expert == id;
        }
        if (lane == k) {
            selected = best;
        }
        // The original lane, not the output rank, owns the running sum.
        if (take) {
            ids[row * 256 + k]    = expert;
            peer_ids[row * 8 + k] = expert;
            sum += best;
        }
        if constexpr (mode == 2) {
#    pragma unroll
            for (int p = 0; p < 7; ++p) {
                wt[p]    = take ? wt[p + 1] : wt[p];
                order[p] = take ? order[p + 1] : order[p];
            }
            if (take) {
                wt[7] = -INFINITY;
            }
        } else {
#    pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (take && i == (expert >> 5)) {
                    wt[i] = -INFINITY;
                }
            }
        }
    }
    sum             = warp_reduce_sum<32>(sum);
    sum             = max(sum, clamp_val);
    const float inv = 1.f / sum;
    if (lane < 8) {
        weights[row * 8 + lane] = (selected * inv) * scale_val;
    }
}

template <int Bands, int Unroll>
static __device__ __forceinline__ void swift_proj13(const uint8_t * __restrict__ gate,
                                                    const uint8_t * __restrict__ up,
                                                    const half * __restrict__ x,
                                                    half * __restrict__ y,
                                                    int block) {
#    if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    constexpr int   width = 32 / Bands, warps = 16 / Bands;
    const int       tid = threadIdx.x + 32 * threadIdx.y, warp = tid >> 5, lane = tid & 31;
    const int       group   = (lane >> 2) & 3;
    const int       p       = (warp % (warps / 2)) * Bands + group / (width / 8);
    const int       wc      = (block % Bands) * width / 2 + (group % (width / 8)) * 4 + (lane & 19);
    const int       tile    = block / Bands;
    const uint8_t * w       = warp < warps / 2 ? gate : up;
    const uint4 *   codes   = (const uint4 *) w + tile * 4096 + wc + p * 16 * 32;
    const half *    scales  = (const half *) (w + 2048 * 512) + tile * 32 + wc + p * 8 * 512;
    const auto *    inp     = (const uint4 *) x + (lane & 3) * 256 + p * 32;
    float           a[2][8] = {};
#        pragma unroll Unroll
    for (int j = 0; j < 16; j++) {
        const uint4 q     = __ldcs(codes + j * 32);
        const half  d     = __ldg(scales + (j / 2) * 512);
        const half2 scale = __halves2half2(d, d);
        const uint4 l = inp[2 * j], h = inp[2 * j + 1];
        half2       v[8];
        s8x8_to_half2x4(make_uint2(q.x, q.y), v);
        s8x8_to_half2x4(make_uint2(q.z, q.w), v + 4);
#        pragma unroll
        for (int i = 0; i < 8; i++) {
            v[i] = __hmul2(v[i], scale);
        }
        const auto * b = (const unsigned *) v;
        Q8_SKINNY_MMA_8N8K4(a[0], l.x, l.y, b[0], b[1]);
        Q8_SKINNY_MMA_8N8K4(a[1], l.z, l.w, b[2], b[3]);
        Q8_SKINNY_MMA_8N8K4(a[0], h.x, h.y, b[4], b[5]);
        Q8_SKINNY_MMA_8N8K4(a[1], h.z, h.w, b[6], b[7]);
    }
    __shared__ float4 buf[warps][32];
    if (lane < 16) {
        float v[8];
#        pragma unroll
        for (int i = 0; i < 8; i++) {
            v[i] = a[0][i] + a[1][i];
        }
        buf[warp][lane]      = make_float4(v[0], v[1], v[4], v[5]);
        buf[warp][lane + 16] = make_float4(v[2], v[3], v[6], v[7]);
    }
    __syncthreads();
    if (tid < 4 * width) {
        const int r = tid / width, c = tid % width;
        const int pos = 4 * ((c / 8) * 4 + (c & 2) + (r & 1)) + (r & 2) * 32 + (c & 4) / 2 + (c & 1);
        float     s = 0.f, t = 0.f;
#        pragma unroll
        for (int i = 0; i < 8; i++) {
            const int j = pos + (i % Bands) * width * 2;
            s += ((const float *) buf[i / Bands])[j];
            t += ((const float *) buf[i / Bands + warps / 2])[j];
        }
        y[r * 512 + block * width + c] = __float2half((s / (1.0f + __expf(-s))) * t);
    }
#    endif
}

template <ggml_type type, int Slot, int Unroll>
__launch_bounds__(128, 2) static __global__ void swift_combine13(const void * __restrict__ bank,
                                                                 const block_q8_1 * __restrict__ inputs,
                                                                 const int32_t * __restrict__ ids,
                                                                 half * __restrict__ out,
                                                                 const uint8_t * __restrict__ gate,
                                                                 const uint8_t * __restrict__ up,
                                                                 const half * __restrict__ x,
                                                                 half * __restrict__ shared_y) {
    if (blockIdx.z == Slot) {
        swift_proj13<4, Unroll>(gate, up, x, shared_y, int(blockIdx.y) * 8 + int(blockIdx.x));
        return;
    }

    const int lane  = threadIdx.x;
    const int token = threadIdx.y;
    const int route = blockIdx.y;
    const int slot  = token * 8 + route;
    const int tile  = 16 * (blockIdx.z - int(blockIdx.z > Slot)) + 2 * blockIdx.x;
    ggml_cuda_pdl_sync();
    const int info   = __ldg(ids + slot);
    const int expert = info & 255, peer = info >> 16;
    if (unsigned(expert) >= 256u) {
        if (lane == 0) {
            out[slot * 512 + tile]     = __float2half(0.f);
            out[slot * 512 + tile + 1] = __float2half(0.f);
        }
        return;
    }
    {
        if (peer != slot) {
            const int     pair = tile + int(slot > peer);
            const int     base = expert * 8192 + pair * 16;
            constexpr int step = type == GGML_TYPE_IQ4_XS ? 4 : 2;
            const int     kqs  = step * (lane % (32 / step));
            float         a[2] = {}, b[2] = {};
#    pragma unroll 1
            for (int k = 0; k < 8 / step; k++) {
                const int    block = lane / (32 / step) + k * step;
                const auto * ya    = inputs + 64 * token + block * 8;
                const auto * yb    = inputs + 64 * (peer / 8) + block * 8;
#    pragma unroll
                for (int i = 0; i < 2; i++) {
                    if constexpr (type == GGML_TYPE_IQ4_XS) {
                        a[i] += vec_dot_iq4_xs_q8_1(bank, ya, base + i * 8 + block, kqs);
                        b[i] += vec_dot_iq4_xs_q8_1(bank, yb, base + i * 8 + block, kqs);
                    } else {
                        a[i] += swift_q45_12<type>(bank, ya, base + i * 8 + block, kqs);
                        b[i] += swift_q45_12<type>(bank, yb, base + i * 8 + block, kqs);
                    }
                }
            }
            ggml_cuda_pdl_lc();
            const float p = warp_reduce_sum<16>(swift_pack12(a[0], b[0], 16));
            const float q = warp_reduce_sum<16>(swift_pack12(a[1], b[1], 16));
            if (!(lane & 15)) {
                out[(lane ? peer : slot) * 512 + pair] = __float2half(ggml_cuda_op_silu_single(p) * q);
            }
            return;
        }
    }
    const int          base   = expert * 8192 + tile * 16;
    const block_q8_1 * y      = inputs + 64 * token;
    constexpr int      step   = type == GGML_TYPE_IQ4_XS ? 4 : 2;
    const int          kqs    = step * (lane % (32 / step));
    float              tmp[4] = {};
#    pragma unroll 1
    for (int k = 0; k < 8 / step; k++) {
        const int block = lane / (32 / step) + k * step;
#    pragma unroll
        for (int i = 0; i < 4; i++) {
            if constexpr (type == GGML_TYPE_IQ4_XS) {
                tmp[i] += vec_dot_iq4_xs_q8_1(bank, y + block * 8, base + i * 8 + block, kqs);
            } else {
                tmp[i] += swift_q45_12<type>(bank, y + block * 8, base + i * 8 + block, kqs);
            }
        }
    }
    ggml_cuda_pdl_lc();
#    pragma unroll
    for (int i = 0; i < 4; i++) {
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
    }
    if (lane == 0) {
#    pragma unroll
        for (int j = 0; j < 2; j++) {
            const float h              = ggml_cuda_op_silu_single(tmp[2 * j]) * tmp[2 * j + 1];
            out[slot * 512 + tile + j] = __float2half(h);
        }
    }
}

static __global__ void swift_router13(mmvf_narrow_side_rows side,
                                      const float *         logits,
                                      float *               weights,
                                      int32_t *             ids,
                                      float                 clamp,
                                      int *                 pairs) {
    if (blockIdx.x == 0) {
        __shared__ int selected[32];
        swift_select11<2>(logits, weights, ids, clamp, 1.f, selected);
        __syncthreads();
#    if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if (threadIdx.x < 32) {
            // Pair outermost matching routes. For four equal entries the
            // two middle routes form a second independent pair.
            const int lane = threadIdx.x;
            const int id   = selected[lane];
            unsigned  mask = __match_any_sync(0xffffffff, id);
            int       low = __ffs(mask) - 1, high = 31 - __clz(mask);
            if (lane != low && lane != high) {
                mask ^= (1u << low) | (1u << high);
                low  = __ffs(mask) - 1;
                high = 31 - __clz(mask);
            }
            const int peer = lane == low ? high : lane == high ? low : lane;
            pairs[lane]    = id | (lane << 8) | (peer << 16);
        }
#    endif
        return;
    }
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    float     sum[4] = {};
    mul_mat_vec_f_narrow_accumulate<float, 4>(side.x, (const float2 *) side.y, 1024, 1024, tid, sum);
    __shared__ float partial[4][8];
#    pragma unroll
    for (int t = 0; t < 4; t++) {
        const float v = warp_reduce_sum<32>(sum[t]);
        if (lane == 0) {
            partial[t][warp] = v;
        }
    }
    __syncthreads();
    if (warp < 4) {
        const float v = warp_reduce_sum<32>(lane < 8 ? partial[warp][lane] : 0.f);
        if (lane == warp) {
            side.dst[warp] = v;
        }
    }
}

bool swift_route13(ggml_backend_cuda_context & ctx,
                   const ggml_tensor *         bank,
                   const ggml_tensor *         gate,
                   float *                     work,
                   const float *               logits,
                   float *                     weights,
                   int32_t *                   ids,
                   float                       clamp,
                   const ggml_tensor *         x,
                   const ggml_tensor *         side_w);
void swift_gate13_launch(ggml_backend_cuda_context & ctx,
                         ggml_tensor *               gate,
                         const block_q8_1 *          q,
                         float *                     work,
                         const ggml_tensor *         gw,
                         const ggml_tensor *         uw);

bool swift_route13(ggml_backend_cuda_context & ctx,
                   const ggml_tensor *         bank,
                   const ggml_tensor *         gate,
                   float *                     work,
                   const float *               logits,
                   float *                     weights,
                   int32_t *                   ids,
                   float                       clamp,
                   const ggml_tensor *         x,
                   const ggml_tensor *         side_w) {
    static const bool enabled = []() {
        const char *f = swift_cuda_v21_setting("THUNDER_SWIFT_COMBINE13", "1"),
                   *e = swift_cuda_v2_setting("THUNDER_SWIFT_GATE11", "6");
        return f && !strcmp(f, "1") && e && !strcmp(e, "6") && swift_moe12_enabled() &&
               swift_tile6("THUNDER_SWIFT_GATE6") == 16;
    }();
    if (!enabled || uintptr_t(bank->data) % 16 || !swift_gate11_local(ggml_cuda_mul_mat_id_lut(ctx, gate))) {
        return false;
    }
    mmvf_narrow_side_rows side = {};
    side.x                     = (const float *) side_w->data;
    side.y                     = (const float *) x->data;
    side.dst                   = work + 70720;
    swift_router13<<<2, 256, 0, ctx.stream()>>>(side, logits, weights, ids, clamp, (int *) (work + 70784));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void swift_gate13_launch(ggml_backend_cuda_context & ctx,
                         ggml_tensor *               gate,
                         const block_q8_1 *          q,
                         float *                     work,
                         const ggml_tensor *         gw,
                         const ggml_tensor *         uw) {
    const auto *                         bank = gate->src[0];
    const auto *                         ids  = (const int32_t *) (work + 70784);
    const auto *                         g = (const uint8_t *) gw->data, *u = (const uint8_t *) uw->data;
    const auto                           fn = bank->type == GGML_TYPE_Q4_K ? swift_combine13<GGML_TYPE_Q4_K, 0, 2> :
                                              bank->type == GGML_TYPE_Q5_K ? swift_combine13<GGML_TYPE_Q5_K, 0, 2> :
                                                                             swift_combine13<GGML_TYPE_IQ4_XS, 0, 2>;
    const ggml_cuda_kernel_launch_params lp(dim3(8, 8, 33), dim3(32, 4), 0, ctx.stream());
    ggml_cuda_kernel_launch(fn, lp, (const void *) bank->data, q, ids, (half *) gate->data, g, u,
                            (const half *) (work + 65536), (half *) (work + 69632));
    CUDA_CHECK(cudaGetLastError());
    static const bool once = []() {
        GGML_LOG_WARN("Swift combine13: paired local and shared projection active\n");
        return true;
    }();
    GGML_UNUSED(once);
}
#endif
template <ggml_type type>
static void mul_mat_vec_q_moe_launch(const void *                          vx,
                                     const void *                          vy,
                                     const int32_t *                       ids,
                                     const ggml_cuda_mm_fusion_args_device fusion,
                                     float *                               dst,
                                     const uint32_t                        ncols_x,
                                     const uint3                           nchannels_y,
                                     const uint32_t                        nrows_x,
                                     const uint32_t                        stride_row_x,
                                     const uint32_t                        stride_col_y,
                                     uint32_t                              stride_col_dst,
                                     const uint32_t                        stride_channel_x,
                                     const uint32_t                        stride_channel_y,
                                     const uint32_t                        stride_channel_dst,
                                     const uint32_t                        ncols_dst,
                                     const uint32_t                        ids_stride,
                                     const int                             warp_size,
                                     const int                             nchannels_dst,
                                     const ggml_cuda_expert_lut            lut,
                                     const bool                            swiglu,
                                     cudaStream_t                          stream) {
    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning



    static_assert(rows_per_block % 2 == 0);
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    dim3                  block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    static const unsigned tile = swift_tile6("THUNDER_SWIFT_GATE6");
    if (tile != 512 && swiglu && !fusion.shared_up && ncols_dst == 4 && ncols_x == 2048 && nrows_x == 1024 &&
        nchannels_dst == 8 && ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_VOLTA) {
        block_nums             = dim3(tile, 8, 512 / tile);
        static const bool once = []() {
            GGML_LOG_WARN("Swift gate6 tile %u\n", tile);
            return true;
        }();
        GGML_UNUSED(once);
    }
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ4_XS) {
        static const int mode11 = []() {
            const char * s = swift_cuda_v2_setting("THUNDER_SWIFT_GATE11", "6");
            return s && s[0] >= '1' && s[0] <= '6' && !s[1] ? int(*s - '0') : 0;
        }();
        if (mode11 && tile == 16 && swiglu && !has_fusion && !fusion.shared_up && !fusion.expert_ptrs &&
            !fusion.expert_ptrs_gate && ncols_dst == 4 && ncols_x == 2048 && nrows_x == 1024 && nchannels_dst == 8 &&
            nchannels_y.z == 1 && warp_size == 32 && ids_stride == 256 && stride_row_x == 8 && stride_col_y == 64 &&
            stride_col_dst == 4096 && stride_channel_x == 8192 && stride_channel_y == 64 && stride_channel_dst == 512 &&
            ids && vx && vy && dst && ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_VOLTA &&
            swift_gate11_local(lut)) {
            const ggml_cuda_kernel_launch_params lp(dim3(mode11 == 6 ? 8 : 16, 8, 32), dim3(32, 4), 0, stream);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (mode11 == 6 && swift_moe12_enabled() && !(uintptr_t(vx) % 16)) {
                ggml_cuda_kernel_launch(swift_gate12<type>, lp, vx, (const block_q8_1 *) vy, ids, (half *) dst);
                static const bool notice = []() {
                    GGML_LOG_WARN("Swift gate12: SM70 SwiGLU type %d\n", int(type));
                    return true;
                }();
                GGML_UNUSED(notice);
                return;
            }
#endif
            const auto fn = mode11 == 1 ? swift_gate11<type, 1> :
                            mode11 == 2 ? swift_gate11<type, 2> :
                            mode11 == 3 ? swift_gate11<type, 3> :
                            mode11 == 4 ? swift_gate11<type, 4> :
                            mode11 == 5 ? swift_gate11<type, 5> :
                                          swift_gate11<type, 6>;
            ggml_cuda_kernel_launch(fn, lp, vx, (const block_q8_1 *) vy, ids, (half *) dst);
            static const bool notice = []() {
                GGML_LOG_WARN("Swift gate11: SM70 SwiGLU mode %d type %d\n", mode11, int(type));
                return true;
            }();
            GGML_UNUSED(notice);
            return;
        }
    }

    if (swiglu) {


        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false, true>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, lut);
    } else if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, lut);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, lut);
    }
}

// ---------------------------------------------------------------------------------------------
// Compacted MUL_MAT_ID kernels for the decode and verify batches (the MMVQ mmid window).
//
// mul_mat_vec_q_moe launches one block per (row pair, slot) with one warp per token. Under expert
// parallelism a warp whose expert lives on another device only writes zeros: with 4..6 devices
// 75..83% of the warps of the 6400 (gate_up, 1280 rows) and 12800 (down, 2560 rows) blocks of a
// verify step do no dot product, so about a quarter of the resident warps stream weights and the
// down projection (K = 640: two loop trips per row) does not reach the DRAM bandwidth. The kernels
// below build the list of the (token, slot) pairs whose expert is local once per block from ids,
// and walk a fixed grid over (local pair, row group) items: every resident warp has rows to stream
// and the block count no longer scales with the slots of other devices.
//
// Every row is still reduced by one warp exactly as in mul_mat_vec_q_moe: lane l accumulates the
// blocks kbx = l/(qi/vdr) + i*blocks_per_iter in order, then warp_reduce_sum. The results are bit
// identical to mul_mat_vec_q_moe at any token count. For a plain (no epilogue) launch with one
// token the other path is mul_mat_vec_q<type, 1>; it is bit identical as well as long as its K loop
// is a single trip (mmvq_moe_single_trip): warp w of that kernel covers exactly the blocks of trip
// w of the one-warp loop and its block reduction adds the warps in order, with plain additions of
// rounded vec_dot results, so that launch sums its trips with __fadd_rn (mmvq_moe_rows, n1).
// ---------------------------------------------------------------------------------------------


#define MMVQ_MOE_MAX_PAIRS 512

enum mmvq_moe_out {
    MMVQ_MOE_OUT_F32  = 0,
    MMVQ_MOE_OUT_H16  = 1,
    MMVQ_MOE_OUT_H16L = 2,
};





static __device__ __forceinline__ int mmvq_moe_build_pairs(
        const int32_t * __restrict__ ids, const int ids_stride, const int n_tokens, const int n_used,
        const ggml_cuda_expert_lut & lut, uint16_t * s_pair, uint16_t * s_expert,
        int * s_scan, const bool with_nonlocal) {
    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y;
    const int nwarps   = blockDim.y;
    const int nthreads = nwarps*WARP_SIZE;
    const int n_pairs  = n_tokens*n_used;

    int n_local = 0;
    for (int pass = 0; pass < (with_nonlocal ? 2 : 1); ++pass) {
        int base = n_local;
        for (int p0 = 0; p0 < n_pairs; p0 += nthreads) {
            const int p = p0 + warp*WARP_SIZE + lane;
            bool take = false;
            int  el   = -1;
            if (p < n_pairs) {
                const int t = p / n_used;
                const int s = p - t*n_used;
                el = ggml_cuda_expert_local(lut, ids[s + t*ids_stride]);
                take = pass == 0 ? el >= 0 : el < 0;
            }
            const uint32_t m = __ballot_sync(0xffffffff, take);
            if (lane == 0) {
                s_scan[warp] = __popc(m);
            }
            __syncthreads();
            int off = base;
            int tot = 0;
            for (int w = 0; w < nwarps; ++w) {
                const int c = s_scan[w];
                off += w < warp ? c : 0;
                tot += c;
            }
            if (take) {
                const int idx = off + __popc(m & ((1u << lane) - 1u));
                s_pair[idx]   = (uint16_t) p;
                s_expert[idx] = (uint16_t) (el < 0 ? 0 : el);
            }
            base += tot;
            __syncthreads();
        }
        if (pass == 0) {
            n_local = base;
        }
    }
    return n_local;
}









template <ggml_type type, int R, bool n1 = false>
static __device__ __forceinline__ void mmvq_moe_rows(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ y, const int kbx_row0,
        const int stride_row_x, const int blocks_per_row_x, float (&tmp)[R]) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

#pragma unroll
    for (int i = 0; i < R; ++i) {
        tmp[i] = 0.0f;
    }
    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if constexpr (n1) {
                tmp[i] = __fadd_rn(tmp[i], vec_dot_q_cuda(vx, &y[kby], kbx_row0 + i*stride_row_x + kbx, kqs));
            } else {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_row0 + i*stride_row_x + kbx, kqs);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        tmp[i] = warp_reduce_sum<WARP_SIZE>(tmp[i]);
    }
}




template <ggml_type type, int R, int W, mmvq_moe_out out, bool n1>
__launch_bounds__(W*WARP_SIZE, 4)
static __global__ void mul_mat_vec_q_moe_compact(
        const void * __restrict__ vx_base, const char * const * __restrict__ expert_ptrs,
        const void * __restrict__ vy, const int32_t * __restrict__ ids, void * __restrict__ dst_ptr,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_channel_x,
        const int nchannels_y, const int stride_col_y, const int stride_channel_y,
        const int stride_col_dst, const int stride_channel_dst,
        const int n_tokens, const int n_used, const int ids_stride,
        const ggml_cuda_expert_lut lut) {
    static_assert(out == MMVQ_MOE_OUT_F32 || R % 2 == 0, "the SwiGLU epilogue pairs rows 2r and 2r+1 inside one warp");
    static_assert(!n1 || out == MMVQ_MOE_OUT_F32, "a launch with the SwiGLU epilogue replaces mul_mat_vec_q_moe at any width");
    constexpr int  qk            = ggml_cuda_type_traits<type>::qk;
    constexpr bool zero_nonlocal = out != MMVQ_MOE_OUT_H16L;

    __shared__ uint16_t s_pair[MMVQ_MOE_MAX_PAIRS];
    __shared__ uint16_t s_expert[MMVQ_MOE_MAX_PAIRS];
    __shared__ int      s_scan[W];

    const int n_local = mmvq_moe_build_pairs(ids, ids_stride, n_tokens, n_used, lut,
        s_pair, s_expert, s_scan, zero_nonlocal);

    constexpr int rows_per_item = R*W;
    const int n_groups         = (nrows_x + rows_per_item - 1) / rows_per_item;
    const int blocks_per_row_x = ncols_x / qk;
    const int n_items_compute  = n_local*n_groups;
    const int n_items          = zero_nonlocal ? n_tokens*n_used*n_groups : n_items_compute;

    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        const int pl   = item / n_groups;
        const int g    = item - pl*n_groups;
        const int p    = s_pair[pl];
        const int t    = p / n_used;
        const int s    = p - t*n_used;
        const int row0 = g*rows_per_item + threadIdx.y*R;
        if (row0 >= nrows_x) {
            continue;
        }

        if constexpr (zero_nonlocal) {
            if (item >= n_items_compute) {

                if constexpr (out == MMVQ_MOE_OUT_F32) {
                    if (threadIdx.x < R) {
                        ((float *) dst_ptr)[s*stride_channel_dst + t*stride_col_dst + row0 + threadIdx.x] = 0.0f;
                    }
                } else {
                    if (threadIdx.x < R/2) {
                        ((half *) dst_ptr)[s*stride_channel_dst + t*stride_col_dst + row0/2 + threadIdx.x] = __float2half(0.0f);
                    }
                }
                continue;
            }
        }

        const int          el       = s_expert[pl];
        const void *       vx       = expert_ptrs != nullptr ? (const void *) expert_ptrs[el] : vx_base;
        const int          kbx_row0 = (expert_ptrs != nullptr ? 0 : el*stride_channel_x) + row0*stride_row_x;
        const block_q8_1 * y        = (const block_q8_1 *) vy + (s % nchannels_y)*stride_channel_y + t*stride_col_y;

        float tmp[R];
        mmvq_moe_rows<type, R, n1>(vx, y, kbx_row0, stride_row_x, blocks_per_row_x, tmp);

        if constexpr (out == MMVQ_MOE_OUT_F32) {
            float * dst = (float *) dst_ptr + s*stride_channel_dst + t*stride_col_dst + row0;
#pragma unroll
            for (int i = 0; i < R; ++i) {
                if (threadIdx.x == i) {
                    dst[i] = tmp[i];
                }
            }
        } else {
            half * dst = (half *) dst_ptr + s*stride_channel_dst + t*stride_col_dst + row0/2;
#pragma unroll
            for (int i = 0; i < R/2; ++i) {
                if (threadIdx.x == i) {

                    dst[i] = __float2half(ggml_cuda_op_silu_single(tmp[2*i]) * tmp[2*i + 1]);
                }
            }
        }
    }
}

struct mmvq_moe_args {
    const void *         vx;
    const char * const * expert_ptrs;
    const void *         vy;
    const int32_t *      ids;
    void *               dst;
    int ncols_x;
    int nrows_x;
    int stride_row_x;
    int stride_channel_x;
    int nchannels_y;
    int stride_col_y;
    int stride_channel_y;
    int stride_col_dst;
    int stride_channel_dst;
    int n_tokens;
    int n_used;
    int ids_stride;
    ggml_cuda_expert_lut lut;
};




#define MMVQ_MOE_COMPACT_R 2
#define MMVQ_MOE_COMPACT_W 8

static int mmvq_moe_blocks_per_sm(const void * kernel, const int threads, const size_t smem) {
    int n = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, threads, smem));
    return n > 0 ? n : 1;
}



template <ggml_type type, mmvq_moe_out out, bool n1>
static void mul_mat_vec_q_moe_compact_launch_n1(const mmvq_moe_args & a, cudaStream_t stream) {
    constexpr int R = MMVQ_MOE_COMPACT_R;
    constexpr int W = MMVQ_MOE_COMPACT_W;
    static std::atomic<int> blocks_per_sm[GGML_CUDA_MAX_DEVICES];

    const int device = ggml_cuda_get_device();
    int bps = blocks_per_sm[device].load(std::memory_order_relaxed);
    if (bps == 0) {
        bps = mmvq_moe_blocks_per_sm((const void *) mul_mat_vec_q_moe_compact<type, R, W, out, n1>, W*WARP_SIZE, 0);
        blocks_per_sm[device].store(bps, std::memory_order_relaxed);
    }
    const int n_groups    = (a.nrows_x + R*W - 1) / (R*W);
    const int n_items_max = a.n_tokens*a.n_used*n_groups;
    const int nblocks     = std::max(1, std::min(n_items_max, ggml_cuda_info().devices[device].nsm*bps));

    mul_mat_vec_q_moe_compact<type, R, W, out, n1><<<nblocks, dim3(WARP_SIZE, W, 1), 0, stream>>>(
        a.vx, a.expert_ptrs, a.vy, a.ids, a.dst,
        a.ncols_x, a.nrows_x, a.stride_row_x, a.stride_channel_x,
        a.nchannels_y, a.stride_col_y, a.stride_channel_y,
        a.stride_col_dst, a.stride_channel_dst,
        a.n_tokens, a.n_used, a.ids_stride, a.lut);
}



template <ggml_type type, mmvq_moe_out out>
static void mul_mat_vec_q_moe_compact_launch(const mmvq_moe_args & a, cudaStream_t stream) {
    if constexpr (out == MMVQ_MOE_OUT_F32) {
        if (a.n_tokens == 1) {
            mul_mat_vec_q_moe_compact_launch_n1<type, out, true>(a, stream);
            return;
        }
    }
    mul_mat_vec_q_moe_compact_launch_n1<type, out, false>(a, stream);
}

template <mmvq_moe_out out>
static void mul_mat_vec_q_moe_compact_switch_type(const ggml_type type, const mmvq_moe_args & a, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q1_0: mul_mat_vec_q_moe_compact_launch<GGML_TYPE_Q1_0, out>(a, stream); break;
        case GGML_TYPE_Q2_0: mul_mat_vec_q_moe_compact_launch<GGML_TYPE_Q2_0, out>(a, stream); break;
        case GGML_TYPE_Q4_0: mul_mat_vec_q_moe_compact_launch<GGML_TYPE_Q4_0, out>(a, stream); break;
        case GGML_TYPE_Q4_1: mul_mat_vec_q_moe_compact_launch<GGML_TYPE_Q4_1, out>(a, stream); break;
        case GGML_TYPE_Q5_0: mul_mat_vec_q_moe_compact_launch<GGML_TYPE_Q5_0, out>(a, stream); break;
        case GGML_TYPE_Q5_1: mul_mat_vec_q_moe_compact_launch<GGML_TYPE_Q5_1, out>(a, stream); break;
        case GGML_TYPE_Q8_0: mul_mat_vec_q_moe_compact_launch<GGML_TYPE_Q8_0, out>(a, stream); break;
        case GGML_TYPE_Q4_K: mul_mat_vec_q_moe_compact_launch<GGML_TYPE_Q4_K, out>(a, stream); break;
        case GGML_TYPE_Q5_K: mul_mat_vec_q_moe_compact_launch<GGML_TYPE_Q5_K, out>(a, stream); break;
        case GGML_TYPE_Q6_K: mul_mat_vec_q_moe_compact_launch<GGML_TYPE_Q6_K, out>(a, stream); break;
        default:
            GGML_ABORT("%s: type %s has no compact MoE kernel", __func__, ggml_type_name(type));
    }
}













#define MMVQ_MOE_REDUCE_MAX_USED 16
#define MMVQ_MOE_REDUCE_W 8

template <ggml_type type, int RP, int W, typename act_t, bool n1>
__launch_bounds__(W*WARP_SIZE, 4)
static __global__ void mul_mat_vec_q_moe_reduce(
        const void * __restrict__ vx_base, const char * const * __restrict__ expert_ptrs,
        const act_t * __restrict__ act, const int64_t s_act_slot, const int64_t s_act_tok, const int nchannels_act,
        const int32_t * __restrict__ ids, const float * __restrict__ weights, const float * __restrict__ expert_scale,
        float * __restrict__ dst,
        const int ncols_x, const int nrows_x, const int stride_row_x, const int stride_channel_x,
        const int stride_col_dst, const int n_tokens, const int n_used, const int ids_stride,
        const ggml_cuda_expert_lut lut) {
    constexpr int R             = 2;
    constexpr int rows_per_item = R*RP;
    constexpr int QT            = 4;
    static_assert(rows_per_item <= W*WARP_SIZE, "the epilogue gives every row of an item its own thread");
    constexpr int qk = ggml_cuda_type_traits<type>::qk;

    extern __shared__ char mmvq_moe_reduce_smem_raw[];
    block_q8_1 * s_y = (block_q8_1 *) mmvq_moe_reduce_smem_raw;
    __shared__ float    s_res[MMVQ_MOE_REDUCE_MAX_USED][rows_per_item];
    __shared__ int      s_e[MMVQ_MOE_REDUCE_MAX_USED];
    __shared__ int      s_slot[MMVQ_MOE_REDUCE_MAX_USED];
    __shared__ uint32_t s_mask;

    const int blocks_per_row_y = ncols_x / QK8_1;
    const int blocks_per_row_x = ncols_x / qk;
    const int n_groups         = (nrows_x + rows_per_item - 1) / rows_per_item;
    const int t                = blockIdx.x % n_tokens;

    if (threadIdx.y == 0) {
        bool local = false;
        if ((int) threadIdx.x < n_used) {

            const int el = ggml_cuda_expert_local(lut, ids[threadIdx.x + t*ids_stride]);
            local = el >= 0;
            s_e[threadIdx.x] = el;
        }
        const uint32_t m = __ballot_sync(0xffffffff, local);
        if (local) {
            s_slot[__popc(m & ((1u << threadIdx.x) - 1u))] = threadIdx.x;
        }
        if (threadIdx.x == 0) {
            s_mask = m;
        }
    }
    __syncthreads();
    const uint32_t mask    = s_mask;
    const int      n_local = __popc(mask);




    const int n_tasks = n_local*blocks_per_row_y;
    for (int task0 = threadIdx.y; task0 < n_tasks; task0 += QT*W) {
        float xi[QT];
        int   yb_idx[QT];
#pragma unroll
        for (int u = 0; u < QT; ++u) {
            const int task = task0 + u*W;
            xi[u]     = 0.0f;
            yb_idx[u] = -1;
            if (task < n_tasks) {
                const int k = task / blocks_per_row_y;
                const int b = task - k*blocks_per_row_y;
                const int s = s_slot[k];
                xi[u]     = (float) act[t*s_act_tok + (s % nchannels_act)*s_act_slot + b*QK8_1 + threadIdx.x];
                yb_idx[u] = s*blocks_per_row_y + b;
            }
        }
#pragma unroll
        for (int u = 0; u < QT; ++u) {
            const float amax = warp_reduce_max<QK8_1>(fabsf(xi[u]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)

            float sum = 0.0f;
#else
            const float sum  = warp_reduce_sum<QK8_1>(xi[u]);
#endif

            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(xi[u] / d);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
            sum = warp_reduce_sum<QK8_1>((float) q);
#endif
            if (yb_idx[u] >= 0) {
                block_q8_1 * yb = s_y + yb_idx[u];
                yb->qs[threadIdx.x] = q;
                if (threadIdx.x == 0) {
                    yb->ds = make_half2(d, sum);
                }
            }
        }
    }
    __syncthreads();

    const int n_units = n_local*RP;
    for (int g = blockIdx.x / n_tokens; g < n_groups; g += gridDim.x / n_tokens) {
        for (int unit = threadIdx.y; unit < n_units; unit += W) {
            const int k    = unit / RP;
            const int rp   = unit - k*RP;
            const int row0 = g*rows_per_item + rp*R;
            if (row0 < nrows_x) {
                const int    s        = s_slot[k];
                const int    el       = s_e[s];
                const void * vx       = expert_ptrs != nullptr ? (const void *) expert_ptrs[el] : vx_base;
                const int    kbx_row0 = (expert_ptrs != nullptr ? 0 : el*stride_channel_x) + row0*stride_row_x;

                float tmp[R];
                mmvq_moe_rows<type, R, n1>(vx, s_y + s*blocks_per_row_y, kbx_row0, stride_row_x, blocks_per_row_x, tmp);
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    if (threadIdx.x == i) {
                        s_res[s][rp*R + i] = tmp[i];
                    }
                }
            }
        }
        __syncthreads();



        const int r   = threadIdx.y*WARP_SIZE + threadIdx.x;
        const int row = g*rows_per_item + r;
        if (r < rows_per_item && row < nrows_x) {
            const uint64_t first_row   = (uint64_t) t * n_used;
            const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
            const float    e0          = (mask & 1u) ? s_res[0][r] : 0.0f;
            float          sum         = (e0 * first_scale) * weights[first_row];

            for (int expert = 1; expert < n_used; ++expert) {
                const uint64_t row_w = first_row + expert;
                const float    scale = expert_scale != nullptr ? expert_scale[row_w] : 1.0f;
                const float    e     = ((mask >> expert) & 1u) ? s_res[expert][r] : 0.0f;
                sum += (e * scale) * weights[row_w];
            }
            dst[t*stride_col_dst + row] = sum;
        }
        __syncthreads();
    }
}

struct mmvq_moe_reduce_args {
    const void *         vx;
    const char * const * expert_ptrs;
    const void *         act;
    int64_t              s_act_slot;
    int64_t              s_act_tok;
    int                  nchannels_act;
    const int32_t *      ids;
    const float *        weights;
    const float *        expert_scale;
    float *              dst;
    int ncols_x;
    int nrows_x;
    int stride_row_x;
    int stride_channel_x;
    int stride_col_dst;
    int n_tokens;
    int n_used;
    int ids_stride;
    ggml_cuda_expert_lut lut;
};

static size_t mmvq_moe_reduce_smem(const int64_t ncols_x, const int64_t n_used) {
    return (size_t) n_used * (size_t) (ncols_x / QK8_1) * sizeof(block_q8_1);
}

template <ggml_type type, typename act_t, bool n1>
static void mul_mat_vec_q_moe_reduce_launch_n1(const mmvq_moe_reduce_args & a, cudaStream_t stream) {
    constexpr int W  = MMVQ_MOE_REDUCE_W;
    constexpr int RP = MMVQ_MOE_REDUCE_W;
    static std::atomic<int>    blocks_per_sm[GGML_CUDA_MAX_DEVICES];
    static std::atomic<size_t> blocks_per_sm_smem[GGML_CUDA_MAX_DEVICES];

    const int    device = ggml_cuda_get_device();
    const size_t smem   = mmvq_moe_reduce_smem(a.ncols_x, a.n_used);
    int bps = blocks_per_sm[device].load(std::memory_order_relaxed);
    if (bps == 0 || blocks_per_sm_smem[device].load(std::memory_order_relaxed) != smem) {
        bps = mmvq_moe_blocks_per_sm((const void *) mul_mat_vec_q_moe_reduce<type, RP, W, act_t, n1>, W*WARP_SIZE, smem);
        blocks_per_sm_smem[device].store(smem, std::memory_order_relaxed);
        blocks_per_sm[device].store(bps, std::memory_order_relaxed);
    }


    const int n_items = a.n_tokens*((a.nrows_x + 2*RP - 1) / (2*RP));
    int nblocks = std::min(n_items, ggml_cuda_info().devices[device].nsm*bps);
    nblocks = std::max(a.n_tokens, nblocks - nblocks % a.n_tokens);

    mul_mat_vec_q_moe_reduce<type, RP, W, act_t, n1><<<nblocks, dim3(WARP_SIZE, W, 1), smem, stream>>>(
        a.vx, a.expert_ptrs, (const act_t *) a.act, a.s_act_slot, a.s_act_tok, a.nchannels_act,
        a.ids, a.weights, a.expert_scale, a.dst,
        a.ncols_x, a.nrows_x, a.stride_row_x, a.stride_channel_x, a.stride_col_dst,
        a.n_tokens, a.n_used, a.ids_stride, a.lut);
}


template <ggml_type type, typename act_t>
static void mul_mat_vec_q_moe_reduce_launch(const mmvq_moe_reduce_args & a, cudaStream_t stream) {
    if (a.n_tokens == 1) {
        mul_mat_vec_q_moe_reduce_launch_n1<type, act_t, true>(a, stream);
    } else {
        mul_mat_vec_q_moe_reduce_launch_n1<type, act_t, false>(a, stream);
    }
}

template <typename act_t>
static void mul_mat_vec_q_moe_reduce_switch_type(const ggml_type type, const mmvq_moe_reduce_args & a, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q1_0: mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q1_0, act_t>(a, stream); break;
        case GGML_TYPE_Q2_0: mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q2_0, act_t>(a, stream); break;
        case GGML_TYPE_Q4_0: mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q4_0, act_t>(a, stream); break;
        case GGML_TYPE_Q4_1: mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q4_1, act_t>(a, stream); break;
        case GGML_TYPE_Q5_0: mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q5_0, act_t>(a, stream); break;
        case GGML_TYPE_Q5_1: mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q5_1, act_t>(a, stream); break;
        case GGML_TYPE_Q8_0: mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q8_0, act_t>(a, stream); break;
        case GGML_TYPE_Q4_K: mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q4_K, act_t>(a, stream); break;
        case GGML_TYPE_Q5_K: mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q5_K, act_t>(a, stream); break;
        case GGML_TYPE_Q6_K: mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q6_K, act_t>(a, stream); break;
        default:
            GGML_ABORT("%s: type %s has no compact MoE kernel", __func__, ggml_type_name(type));
    }
}



template <ggml_type type>
static bool mmvq_moe_single_trip_t(const int64_t ncols_x, const mmvq_parameter_table_id table_id) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    return ncols_x / qk <= (int64_t) calc_nwarps(type, 1, table_id) * (vdr * WARP_SIZE / qi);
}

static bool mmvq_moe_single_trip(const ggml_type type, const int64_t ncols_x, const int cc) {
    const mmvq_parameter_table_id table_id = get_device_table_id(cc);
    switch (type) {
        case GGML_TYPE_Q1_0: return mmvq_moe_single_trip_t<GGML_TYPE_Q1_0>(ncols_x, table_id);
        case GGML_TYPE_Q2_0: return mmvq_moe_single_trip_t<GGML_TYPE_Q2_0>(ncols_x, table_id);
        case GGML_TYPE_Q4_0: return mmvq_moe_single_trip_t<GGML_TYPE_Q4_0>(ncols_x, table_id);
        case GGML_TYPE_Q4_1: return mmvq_moe_single_trip_t<GGML_TYPE_Q4_1>(ncols_x, table_id);
        case GGML_TYPE_Q5_0: return mmvq_moe_single_trip_t<GGML_TYPE_Q5_0>(ncols_x, table_id);
        case GGML_TYPE_Q5_1: return mmvq_moe_single_trip_t<GGML_TYPE_Q5_1>(ncols_x, table_id);
        case GGML_TYPE_Q8_0: return mmvq_moe_single_trip_t<GGML_TYPE_Q8_0>(ncols_x, table_id);
        case GGML_TYPE_Q4_K: return mmvq_moe_single_trip_t<GGML_TYPE_Q4_K>(ncols_x, table_id);
        case GGML_TYPE_Q5_K: return mmvq_moe_single_trip_t<GGML_TYPE_Q5_K>(ncols_x, table_id);
        case GGML_TYPE_Q6_K: return mmvq_moe_single_trip_t<GGML_TYPE_Q6_K>(ncols_x, table_id);
        default:             return false;
    }
}









static bool ggml_cuda_mmvq_moe_sparse(const int64_t n_used, const int64_t n_experts_local, const int64_t n_expert_total) {
    return n_used*n_experts_local < 4*n_expert_total;
}


static int64_t mmvq_moe_n_expert_total(const ggml_tensor * node) {
    const int64_t n_total = ggml_mul_mat_id_is_expert_parallel(node) ? ggml_mul_mat_id_get_n_expert_total(node) : 0;
    return n_total > 0 ? n_total : node->src[0]->ne[2];
}






static bool ggml_cuda_mmvq_moe_compact_supported(
        const ggml_type type, const int64_t ncols_x, const int64_t nrows_x, const int64_t n_tokens,
        const int64_t n_used, const int64_t n_experts_local, const int64_t n_expert_total, const bool swiglu,
        const int cc) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ggml_cuda_mmvq_moe_sparse(n_used, n_experts_local, n_expert_total)) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            break;
        default:
            return false;
    }
    if (n_tokens < 1 || n_tokens > MMVQ_MMID_MAX_BATCH_SIZE || n_used < 1 || n_tokens*n_used > MMVQ_MOE_MAX_PAIRS) {
        return false;
    }
    if (nrows_x % MMVQ_MOE_COMPACT_R != 0) {
        return false;
    }
    return swiglu || n_tokens > 1 || mmvq_moe_single_trip(type, ncols_x, cc);
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, const ggml_cuda_expert_lut lut, const bool swiglu, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ids ? (ncols_dst <= MMVQ_MMID_MAX_BATCH_SIZE) : (ncols_dst <= MMVQ_MAX_BATCH_SIZE));

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };




#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if constexpr (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S) {
        static const int mode = [] {
            const char * s = getenv("GGML_CUDA_NANO_IQ3");
            return s && s[0] >= '1' && s[0] <= '6' && !s[1] ? s[0] - '0' : 0;
        }();
        // Each token owns an independent grid plane, including its route IDs.
        static const bool mtp2 = [] {
            const char * flag = std::getenv("THUNDER_NEMO_MTP2");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        const bool up = ncols_x == 768 && nrows_x == 4096;
        const bool down = ncols_x == 4096 && nrows_x == 768;
        if (mode && (cc == GGML_CUDA_CC_VOLTA || cc == GGML_CUDA_CC_AMPERE_GA10X) && has_ids &&
                (up || down) && !swiglu && (ncols_dst == 2 || (mtp2 && ncols_dst == 3)) &&
                nsamples_dst == 1 && nsamples_x == 1 &&
                lut.n == 512 && nchannels_dst == 10 && (nchannels_y == 1 || nchannels_y == nchannels_dst) &&
                stride_row_x == ncols_x/QK_K && !fusion.gate && !fusion.x_bias && !fusion.gate_bias &&
                !fusion.x_scale && !fusion.gate_scale && !fusion.shared_up && !fusion.expert_ptrs_gate) {
            // For K=768 a warp can reuse its Q8 input and lookup tables
            // across eight rows. The longer down projection needs more CTAs.
            const int rows = mode >= 5 && up ? 8 :
                    (mode == 2 || (mode == 3 && up) || (mode == 4 && down)) ? 1 : 2;
            const dim3 grid(nrows_x/(4*rows), nchannels_dst, ncols_dst);
            const ggml_cuda_kernel_launch_params params(grid, dim3(32, 4), 0, stream);
            const auto launch = [&](auto kernel) {
                ggml_cuda_kernel_launch(kernel, params, vx, (const block_q8_1 *) vy, ids, dst,
                    nchannels_y == 1 ? 0 : stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, ids_stride,
                    stride_channel_x, lut, fusion.expert_ptrs);
            };
            if constexpr (type == GGML_TYPE_IQ3_XXS) {
                static const bool wide = [] {
                    const char * flag = std::getenv("THUNDER_NEMO_IQ3_LOAD");
                    return flag && std::strcmp(flag, "1") == 0;
                }();
                if (wide && mode == 6 && (up || cc == GGML_CUDA_CC_VOLTA)) {
                    // On SM86 the 768-element activation fits comfortably
                    // in cache. Keep shared staging on SM70 and for K=4096.
                    if (!up) {
                        launch(mul_mat_vec_iq3_moe<type, 4096, 2, false, true>);
                    } else if (cc == GGML_CUDA_CC_VOLTA) {
                        launch(mul_mat_vec_iq3_moe<type, 768, 2, true, true>);
                    } else {
                        launch(mul_mat_vec_iq3_moe<type, 768, 2, true, true, true>);
                    }
                    static const bool logged = [] {
                        GGML_LOG_INFO("NemoChonk: aligned IQ3_XXS index loads\n");
                        return true;
                    }();
                    GGML_UNUSED(logged);
                    return;
                }
            }
            if (up) {
                if      (mode == 6) launch(mul_mat_vec_iq3_moe<type, 768, 2, true>);
                else if (rows == 8) launch(mul_mat_vec_iq3_moe<type, 768, 8>);
                else if (rows == 1) launch(mul_mat_vec_iq3_moe<type, 768, 1>);
                else                launch(mul_mat_vec_iq3_moe<type, 768, 2>);
            } else {
                if (rows == 1) launch(mul_mat_vec_iq3_moe<type, 4096, 1>);
                else           launch(mul_mat_vec_iq3_moe<type, 4096, 2>);
            }
            return;
        }
    }
#endif

    if (has_ids && (ncols_dst > 1 || swiglu)) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, lut, swiglu, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    lut, stream);
            };

            if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, lut, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, lut, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, lut, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, lut, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, lut, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, lut, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, lut, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, const ggml_cuda_expert_lut lut, const bool swiglu, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, lut, swiglu, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void swift_mm10_impl(ggml_backend_cuda_context &           ctx,
                            const ggml_tensor *                   src0,
                            const ggml_tensor *                   src1,
                            const ggml_tensor *                   ids,
                            ggml_tensor *                         dst,
                            const ggml_cuda_mm_fusion_args_host * fusion,
                            const char * const *                  expert_ptrs,
                            const void *                          prepacked) {
    const bool swiglu = ids != nullptr &&
        ggml_mul_mat_id_get_epilogue(dst) == GGML_MUL_MAT_ID_EPILOGUE_SWIGLU;

    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || (swiglu && dst->type == GGML_TYPE_F16));
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_ASSERT(!swiglu || fusion == nullptr);

    GGML_TENSOR_BINARY_OP_LOCALS;



    GGML_ASSERT(!swiglu || (ne01 % 2 == 0 && ne0 == ne01/2));

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MMID_MAX_BATCH_SIZE);

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }








    ggml_cuda_expert_table ex_table;
    bool is_expert_store = false;
    const char * vx_weights = (const char *) src0->data;
    int64_t s02_weights    = 0;
    if (ids != nullptr && ggml_cuda_expert_table_get(src0, &ex_table)) {
        is_expert_store = true;
        if (ex_table.uniform) {
            vx_weights  = ex_table.plain_base;
            s02_weights = (int64_t) ex_table.plain_pitch / ts_src0;
        } else {


            fusion_local.expert_ptrs = expert_ptrs != nullptr ? expert_ptrs : ex_table.main;
        }
    }
    if (ids != nullptr && fusion != nullptr && fusion->gate != nullptr && ggml_cuda_expert_is_store(fusion->gate)) {
        ggml_cuda_expert_table ex_table_gate;
        if (!ggml_cuda_expert_table_get(fusion->gate, &ex_table_gate)) {
            GGML_ABORT("%s: cannot look up the gate weight table\n", __func__);
        }
        if (is_expert_store && s02_weights > 0) {
            vx_weights            = (const char *) src0->data;
            s02_weights           = 0;
            fusion_local.expert_ptrs = ex_table.main;
        }
        fusion_local.expert_ptrs_gate = ex_table_gate.main;
        if (!is_expert_store) {
            GGML_ABORT("%s: expert store gate without expert store weights\n", __func__);
        }
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (!prepacked) {
        src1_q8_1.alloc(ne13 * ne12 * ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1_d, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        prepacked = src1_q8_1.get();
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = s02_weights > 0 ? s02_weights : src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;






    ggml_cuda_expert_lut lut;
    if (ids != nullptr) {
        lut = ggml_cuda_mul_mat_id_lut(ctx, fusion != nullptr && fusion->mm_id != nullptr ? fusion->mm_id : dst);
        GGML_ASSERT(lut.n >= ne02);
    }



    if (ids != nullptr && fusion == nullptr && ne03 == 1 && ne3 == 1) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (ggml_cuda_mmvq_moe_compact_supported(src0->type, ne00, ne01, ncols_dst, nchannels_dst, ne02, lut.n, swiglu, cc)) {
            mmvq_moe_args a = {};
            a.vx                 = vx_weights;
            a.expert_ptrs        = fusion_local.expert_ptrs;
            a.vy                 = prepacked;
            a.ids                = ids_d;
            a.dst                = dst->data;
            a.ncols_x            = (int) ne00;
            a.nrows_x            = (int) ne01;
            a.stride_row_x       = (int) s01;
            a.stride_channel_x   = (int) s02;
            a.nchannels_y        = (int) nchannels_y;
            a.stride_col_y       = (int) stride_col_y;
            a.stride_channel_y   = (int) stride_channel_y;
            a.stride_col_dst     = (int) stride_col_dst;
            a.stride_channel_dst = (int) stride_channel_dst;
            a.n_tokens           = (int) ncols_dst;
            a.n_used             = (int) nchannels_dst;
            a.ids_stride         = (int) ids_stride;
            a.lut                = lut;
            if (swiglu) {
                mul_mat_vec_q_moe_compact_switch_type<MMVQ_MOE_OUT_H16>(src0->type, a, stream);
            } else {
                mul_mat_vec_q_moe_compact_switch_type<MMVQ_MOE_OUT_F32>(src0->type, a, stream);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    mul_mat_vec_q_switch_type(vx_weights, src0->type, prepacked, ids_d, fusion_local, dst_d, ne00, ne01, ncols_dst, s01,
                              stride_col_y, stride_col_dst, ne02, nchannels_y, nchannels_dst, s02, stride_channel_y,
                              stride_channel_dst, ne03, ne3, s03, s13, s3, ids_stride, lut, swiglu, stream);
}

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &           ctx,
                             const ggml_tensor *                   src0,
                             const ggml_tensor *                   src1,
                             const ggml_tensor *                   ids,
                             ggml_tensor *                         dst,
                             const ggml_cuda_mm_fusion_args_host * fusion,
                             const char * const *                  expert_ptrs) {
    swift_mm10_impl(ctx, src0, src1, ids, dst, fusion, expert_ptrs, nullptr);
}

void swift_gate10_launch(ggml_backend_cuda_context & ctx,
                         ggml_tensor *               gate,
                         const char * const *        expert_ptrs,
                         const void *                prepacked);

void swift_gate10_launch(ggml_backend_cuda_context & ctx,
                         ggml_tensor *               gate,
                         const char * const *        expert_ptrs,
                         const void *                prepacked) {
    swift_mm10_impl(ctx, gate->src[0], gate->src[1], gate->src[2], gate, nullptr, expert_ptrs, prepacked);
}

struct mmvq_moe_src0 {
    const void *         vx;
    int64_t              s02;
    const char * const * expert_ptrs;
};

static mmvq_moe_src0 mmvq_moe_src0_resolve(const ggml_tensor * src0, const char * const * expert_ptrs) {
    const size_t ts_src0 = ggml_type_size(src0->type);
    mmvq_moe_src0 r = { src0->data, (int64_t) (src0->nb[2] / ts_src0), nullptr };
    ggml_cuda_expert_table ex_table;
    if (ggml_cuda_expert_table_get(src0, &ex_table)) {
        if (ex_table.uniform) {
            r.vx  = ex_table.plain_base;
            r.s02 = (int64_t) ex_table.plain_pitch / ts_src0;
        } else {
            r.expert_ptrs = expert_ptrs != nullptr ? expert_ptrs : ex_table.main;
        }
    }
    return r;
}

// NInfer Volta's vector_down assigns one warp per selected route. Use ggml's
// Q8_1 activation and dot products, keeping the original FP32 router sum order.
static bool sm70_moe_down_supported(const ggml_tensor * down, const int cc) {
    static const bool enabled = [] {
        const char * value = swift_cuda_setting("GGML_CUDA_SM70_MOE_DOWN", "1");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (!enabled || cc != GGML_CUDA_CC_VOLTA || ggml_mul_mat_id_is_expert_parallel(down)) {
        return false;
    }
    const ggml_tensor * bank = down->src[0];
    const ggml_tensor * act  = down->src[1];
    const ggml_tensor * ids  = down->src[2];
    // A temporary bank may share recycled graph storage with the result.
    if (!bank->buffer || ggml_backend_buffer_get_usage(bank->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    return (bank->type == GGML_TYPE_Q5_K || bank->type == GGML_TYPE_Q6_K) && bank->ne[0] == 512 &&
           bank->ne[1] == 2048 && bank->ne[2] == 256 && down->ne[1] == 8 && down->ne[2] >= 1 && down->ne[2] <= 4 &&
           act->ne[1] == 8 && ggml_is_contiguous(act) && ggml_is_contiguous(bank) && ids->nb[0] == sizeof(int32_t) &&
           ids->nb[1] % sizeof(int32_t) == 0 && ids->nb[1] / sizeof(int32_t) <= INT32_MAX / 4 &&
           !ggml_cuda_expert_is_store(bank);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <ggml_type type>
__launch_bounds__(128, 1) static __global__ void swift_rows12(const mmvq_moe_reduce_args a,
                                                              const block_q8_1 * __restrict__ xq,
                                                              const int stride) {
    const int        token  = blockIdx.y;
    const int        row    = (blockIdx.x + gridDim.x * blockIdx.z) * 4;
    const int        lane   = threadIdx.x;
    const bool       reduce = threadIdx.y == 0 && lane < 4;
    __shared__ float partial[8][4];
    float4           lo = {}, hi = {};
    if (reduce) {
        const float4 * w = reinterpret_cast<const float4 *>(a.weights + token * 8);
        lo               = __ldg(w);
        hi               = __ldg(w + 1);
    }
#    pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        const int route  = threadIdx.y + pass * 4;
        const int slot   = token * 8 + route;
        const int el     = __ldg(a.ids + token * 256 + route);
        float     tmp[4] = {};
        if (unsigned(el) < 256u) {
            const int base = el * 4096 + row * 2;
#    pragma unroll
            for (int i = 0; i < 4; i++) {
                const int    block = base + i * 2 + lane / 16;
                const auto * y     = xq + slot * 16 + (lane / 16) * 8;
                if constexpr (type == GGML_TYPE_Q5_K) {
                    tmp[i] += swift_q45_12<type>(a.vx, y, block, 2 * (lane % 16));
                } else {
                    tmp[i] += swift_q6_12(a.vx, y, block, 2 * (lane % 16));
                }
            }
        }
        const float p = swift_pack12(tmp[0], tmp[2], 16);
        const float q = swift_pack12(tmp[1], tmp[3], 16);
        const float r = warp_reduce_sum<8>(swift_pack12(p, q, 8));
        if ((lane & 7) == 0) {
            partial[route][lane / 8] = r;
        }
    }
    __syncthreads();
    if (reduce) {
        const float weights[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
        float       sum        = 0.f;
#    pragma unroll
        for (int i = 0; i < 8; i++) {
            const float p = partial[i][lane];
            sum           = i == 0 ? __fmul_rn(p, weights[i]) : __fmaf_rn(p, weights[i], sum);
        }
        a.dst[token * a.stride_col_dst + row + lane] = sum;
    }
    GGML_UNUSED(stride);
}
#endif
// Keep the full bank and per-token routing unchanged. Compare 4 and 8
// rows per warp and 4 and 8 warps per CTA. Original row r is reduced in
// lane r%4, even if a single warp works on two adjacent 4-row groups.
template <ggml_type type, int mode>
__launch_bounds__((mode >= 5 ? 128 : 256), (mode == 4 ? 3 : 1)) static __global__ void
swift_rows11(const mmvq_moe_reduce_args a, const block_q8_1 * __restrict__ xq, const int stride) {
    constexpr int    rows   = mode == 1 || mode == 5 ? 4 : 8;
    constexpr int    warps  = mode >= 5 ? 4 : 8;
    constexpr int    group  = mode == 3 || mode == 6 ? 4 : rows;
    const int        token  = blockIdx.y;
    const int        row    = (blockIdx.x + gridDim.x * blockIdx.z) * rows;
    const int        lane   = threadIdx.x;
    const bool       reduce = threadIdx.y == 0 && lane < rows;
    __shared__ float partial[8][rows];
    float4           lo = {}, hi = {};
    if (reduce) {
        const float4 * w = reinterpret_cast<const float4 *>(a.weights + token * 8);
        lo               = __ldg(w);
        hi               = __ldg(w + 1);
    }
#pragma unroll
    for (int pass = 0; pass < 8 / warps; ++pass) {
        const int route = threadIdx.y + pass * warps;
        const int slot  = token * 8 + route;
        const int el    = __ldg(a.ids + token * 256 + route);
#pragma unroll
        for (int j = 0; j < rows; j += group) {
            float tmp[group] = {};
            if (unsigned(el) < 256u) {
                const int base = el * 4096 + (row + j) * 2;
                mmvq_moe_rows<type, group>(a.vx, xq + slot * 16, base, 2, 512 / QK_K, tmp);
            }
#pragma unroll
            for (int i = 0; i < group; ++i) {
                if (lane == (i & 3)) {
                    partial[route][j + i] = tmp[i];
                }
            }
        }
    }
    __syncthreads();
    if (reduce) {
        const float weights[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
        float       sum        = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = partial[i][lane];
            sum           = i == 0 ? __fmul_rn(p, weights[i]) : __fmaf_rn(p, weights[i], sum);
        }
        a.dst[token * a.stride_col_dst + row + lane] = sum;
    }
    GGML_UNUSED(stride);
}

template <ggml_type type> static auto swift_rows11_kernel(const int mode) {
    return mode == 1 ? swift_rows11<type, 1> :
           mode == 2 ? swift_rows11<type, 2> :
           mode == 3 ? swift_rows11<type, 3> :
           mode == 4 ? swift_rows11<type, 4> :
           mode == 5 ? swift_rows11<type, 5> :
                       swift_rows11<type, 6>;
}

static bool swift_rows11_local(const ggml_cuda_expert_lut & lut) {
    if (lut.n != 256 || !lut.host || !lut.map) {
        return false;
    }
    for (int i = 0; i < 256; ++i) {
        if (lut.host[i] != i) {
            return false;
        }
    }
    return true;
}

// One warp per route. Keep mmvq_moe_rows and its lane-to-row mapping
// unchanged. Fetch router weights before the dot, avoiding global reads
// in the serial part of the epilogue after the block barrier.
template <ggml_type type, bool paired>
static __global__ void swift_moe_down7(const mmvq_moe_reduce_args a, const block_q8_1 * xq, const int stride) {
    constexpr int rows   = 4;
    const int     route  = threadIdx.y;
    const int     token  = blockIdx.y;
    const int     row    = (blockIdx.x + gridDim.x * blockIdx.z) * rows;
    const int     slot   = token * 8 + route;
    const bool    reduce = route == 0 && threadIdx.x < rows;
    using entry          = typename std::conditional<paired, float2, float>::type;
    __shared__ entry partial[8][rows];

    const int el = ggml_cuda_expert_local(a.lut, a.ids[token * a.ids_stride + route]);
    float4    lo = {}, hi = {};
    float     weight = 0.0f;
    if constexpr (paired) {
        weight = __ldg(a.weights + slot);
    } else if (reduce) {
        const float4 * w = reinterpret_cast<const float4 *>(a.weights + token * 8);
        lo               = __ldg(w);
        hi               = __ldg(w + 1);
    }
    float tmp[rows] = {};
    if (el >= 0) {
        const int base = el * a.stride_channel_x + row * a.stride_row_x;
        mmvq_moe_rows<type, rows>(a.vx, xq + slot * stride, base, a.stride_row_x, 512 / QK_K, tmp);
    }
#pragma unroll
    for (int i = 0; i < rows; ++i) {
        if (threadIdx.x == i) {
            if constexpr (paired) {
                partial[route][i] = make_float2(tmp[i], weight);
            } else {
                partial[route][i] = tmp[i];
            }
        }
    }
    __syncthreads();
    if (reduce) {
        const float weights[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
        float       sum        = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const entry p = partial[i][threadIdx.x];
            float       value, w;
            if constexpr (paired) {
                value = p.x;
                w     = p.y;
            } else {
                value = p;
                w     = weights[i];
            }
            // m6b rounds route 0 first, then fuses routes 1..7 in order.
            // A plain sum + value*w lets nvcc round route 1 first instead.
            sum = i == 0 ? __fmul_rn(value, w) : __fmaf_rn(value, w, sum);
        }
        a.dst[token * a.stride_col_dst + row + threadIdx.x] = sum;
    }
}

template <ggml_type type>
static __global__ void sm70_moe_down(const mmvq_moe_reduce_args a, const block_q8_1 * xq, const int stride) {
    constexpr int rows = 4;
    const int route = threadIdx.y;
    const int token = blockIdx.y;
    const int        row   = (blockIdx.x + gridDim.x * blockIdx.z) * rows;
    const int el    = ggml_cuda_expert_local(a.lut, a.ids[token*a.ids_stride + route]);
    __shared__ float partial[8][rows];
    float tmp[rows] = {};
    if (el >= 0) {
        const int base = el*a.stride_channel_x + row*a.stride_row_x;
        // K = 512 is one iteration of the Q5_K and Q6_K per-warp dot loop.
        mmvq_moe_rows<type, rows>(a.vx, xq + (8*token + route)*stride, base, a.stride_row_x, 512/QK_K, tmp);
    }
#pragma unroll
    for (int i = 0; i < rows; ++i) {
        if (threadIdx.x == i) {
            partial[route][i] = tmp[i];
        }
    }
    __syncthreads();
    if (route == 0 && threadIdx.x < rows) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int slot = token*8 + i;
            const float scale = a.expert_scale ? a.expert_scale[slot] : 1.0f;
            const float value = partial[i][threadIdx.x]*scale;
            sum = i == 0 ? value*a.weights[slot] : sum + value*a.weights[slot];
        }
        a.dst[token*a.stride_col_dst + row + threadIdx.x] = sum;
    }
}

bool ggml_cuda_mmvq_moe_reduce_supported(const ggml_tensor * down, const ggml_tensor * weights,
        const ggml_tensor * expert_scale, const ggml_tensor * dst) {
    const ggml_tensor * src0 = down->src[0];
    const ggml_tensor * src1 = down->src[1];
    const ggml_tensor * ids  = down->src[2];
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    if (down->op != GGML_OP_MUL_MAT_ID || ggml_mul_mat_id_get_epilogue(down) != GGML_MUL_MAT_ID_EPILOGUE_NONE) {
        return false;
    }
    if (!ggml_is_quantized(src0->type) || down->type != GGML_TYPE_F32 || ids == nullptr || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) || src1->nb[0] != ggml_type_size(src1->type)) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[3] != 1 || down->ne[3] != 1 || src0->nb[0] != ggml_type_size(src0->type)) {
        return false;
    }
    const int64_t n_tokens = down->ne[2];
    const int64_t n_used   = down->ne[1];
    if (n_used > MMVQ_MOE_REDUCE_MAX_USED || src0->ne[0] % QK8_1 != 0 ||
            !(sm70_moe_down_supported(down, cc) ||
              ggml_cuda_mmvq_moe_compact_supported(src0->type, src0->ne[0], src0->ne[1], n_tokens, n_used,
                  src0->ne[2], mmvq_moe_n_expert_total(down), false, cc))) {
        return false;
    }

    if (mmvq_moe_reduce_smem(src0->ne[0], n_used) > 32*1024) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != down->ne[0] || ggml_nrows(dst) != n_tokens) {
        return false;
    }
    auto per_slot = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n_used*n_tokens;
    };
    return per_slot(weights) && (expert_scale == nullptr || per_slot(expert_scale));
}

bool ggml_cuda_mmvq_moe_gate_up_h_supported(const ggml_tensor * gate_up) {
    const ggml_tensor * src0 = gate_up->src[0];
    const ggml_tensor * src1 = gate_up->src[1];
    const ggml_tensor * ids  = gate_up->src[2];
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    if (gate_up->op != GGML_OP_MUL_MAT_ID || ggml_mul_mat_id_get_epilogue(gate_up) != GGML_MUL_MAT_ID_EPILOGUE_SWIGLU) {
        return false;
    }
    if (!ggml_is_quantized(src0->type) || gate_up->type != GGML_TYPE_F16 || ids == nullptr || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float) || src0->nb[0] != ggml_type_size(src0->type)) {
        return false;
    }
    if (src0->ne[3] != 1 || src1->ne[3] != 1 || gate_up->ne[3] != 1 || gate_up->ne[0] != src0->ne[1]/2) {
        return false;
    }
    return ggml_cuda_mmvq_moe_compact_supported(src0->type, src0->ne[0], src0->ne[1], gate_up->ne[2], gate_up->ne[1],
        src0->ne[2], mmvq_moe_n_expert_total(gate_up), true, cc);
}

void ggml_cuda_mmvq_moe_gate_up_h(ggml_backend_cuda_context & ctx, const ggml_tensor * gate_up,
        half * h, const char * const * expert_ptrs, const void * src1_q8) {
    const ggml_tensor * src0 = gate_up->src[0];
    const ggml_tensor * src1 = gate_up->src[1];
    const ggml_tensor * ids  = gate_up->src[2];
    cudaStream_t stream = ctx.stream();

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const mmvq_moe_src0 w = mmvq_moe_src0_resolve(src0, expert_ptrs);



    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8 == nullptr) {
        src1_q8_1.alloc(ne13*ne12*ne11*ne10_padded*sizeof(block_q8_1)/QK8_1);
        quantize_row_q8_1_cuda((const float *) src1->data, src1_q8_1.get(), ne10,
            src1->nb[1] / sizeof(float), src1->nb[2] / sizeof(float), src1->nb[3] / sizeof(float),
            ne10_padded, ne11, ne12, ne13, stream);
        src1_q8 = src1_q8_1.get();
    }
    const int64_t s11 = ne10_padded / QK8_1;

    mmvq_moe_args a = {};
    a.vx                 = w.vx;
    a.expert_ptrs        = w.expert_ptrs;
    a.vy                 = src1_q8;
    a.ids                = (const int32_t *) ids->data;
    a.dst                = h;
    a.ncols_x            = (int) src0->ne[0];
    a.nrows_x            = (int) src0->ne[1];
    a.stride_row_x       = (int) (src0->nb[1] / ggml_type_size(src0->type));
    a.stride_channel_x   = (int) w.s02;
    a.nchannels_y        = (int) ne11;
    a.stride_col_y       = (int) (ne11*s11);
    a.stride_channel_y   = (int) s11;
    a.stride_col_dst     = (int) (gate_up->ne[1]*gate_up->ne[0]);
    a.stride_channel_dst = (int) gate_up->ne[0];
    a.n_tokens           = (int) gate_up->ne[2];
    a.n_used             = (int) gate_up->ne[1];
    a.ids_stride         = (int) (ids->nb[1] / ggml_type_size(ids->type));
    a.lut                = ggml_cuda_mul_mat_id_lut(ctx, gate_up);
    GGML_ASSERT(a.lut.n >= src0->ne[2]);
    mul_mat_vec_q_moe_compact_switch_type<MMVQ_MOE_OUT_H16L>(src0->type, a, stream);
    CUDA_CHECK(cudaGetLastError());
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Q8_0 skinny GEMM for sm_70 (Volta).
//
// Adapted from 1Cat-vLLM csrc/sm70_turbomind/ops/fp8_qpn8_sm70.cu (Apache-2.0). The QPN8
// execution layout is derived from dnv2003/v100-skinny (MIT) and its block-scale adaptation
// in haohervchb/sglang-V100. See licenses/LICENSE-v100-skinny in the repository root.
__device__ __forceinline__ void swift_s8x8_12(uint2 q, half2 out[4]) {
    const unsigned x         = q.x ^ 0x80808080u;
    const unsigned y         = q.y ^ 0x80808080u;
    const unsigned bias_bits = 0x64806480u;  // f16 1152, 1152
    const half2    bias      = *reinterpret_cast<const half2 *>(&bias_bits);
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        // bytes (x_i, x_0, y_i, x_0): the two filler bytes are masked off before or-ing in 0x64
        const unsigned packed = (__byte_perm(x, y, 0x0400u + 0x0101u * i) & 0x00FF00FFu) | 0x64006400u;
        out[i]                = __hsub2(*reinterpret_cast<const half2 *>(&packed), bias);
    }
}

// ---- 1Cat fp8_qpn8_sm70.cu:168-175 (mma.m8n8k4 macro, unchanged) ----

#    define SWIFT_MMA12_8N8K4(C, A0, A1, B0, B1)                                                             \
        asm volatile(                                                                                        \
            "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "                                               \
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                                                \
            "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                                                   \
            : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), "+f"(C[5]), "+f"(C[6]), "+f"(C[7]) \
            : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// Joint Q8 projection and F16->Q8_1 conversion. The two sets of
// CTAs are independent, and the following kernel consumes both outputs.
template <int Bands, int Mode>
static __global__ void swift_project12(const uint8_t * __restrict__ bank,
                                       const half * __restrict__ input,
                                       float * __restrict__ proj,
                                       const float * side,
                                       const half * __restrict__ act,
                                       block_q8_1 * __restrict__ q) {
#    if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    constexpr int width = 32 / Bands, warps = 16 / Bands, threads = 32 * warps;
    const int     tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int     block = Mode % 2 ? int(blockIdx.x) - 32 * Bands : int(blockIdx.x);
    if (block < 0 || block >= 64 * Bands) {
        const int    i       = (Mode % 2 ? int(blockIdx.x) : block - 64 * Bands) * threads + tid;
        const float  xi      = __half2float(act[i]);
        const float  amax    = warp_reduce_max<32>(fabsf(xi));
        const float  d       = amax / 127.f;
        const int8_t a       = amax == 0.f ? 0 : roundf(xi / d);
        q[i / 32].qs[i % 32] = a;
        if constexpr (Mode >= 2) {
            if (!lane) {
                q[i / 32].ds = make_half2(d, 0.f);
            }
        } else {
            const int sum = warp_reduce_sum<32>((int) a);
            if (!lane) {
                q[i / 32].ds = make_half2(d, d * sum);
            }
        }
        return;
    }
    const int     group  = (lane >> 2) & 3;
    const int     p      = warp * Bands + group / (width / 8);
    const int     wc     = (block % Bands) * width / 2 + (group % (width / 8)) * 4 + (lane & 19);
    const int     tile   = block / Bands;
    const uint4 * codes  = (const uint4 *) bank + tile * 1024 + wc + p * 64;
    const half *  scales = (const half *) (bank + 512 * 2048) + tile * 32 + wc + p * 2048;
    const uint4 * inp    = (const uint4 *) input + (lane & 3) * 64 + p * 4;
    const half    d      = __ldg(scales);
    const half2   scale  = __halves2half2(d, d);
    float         a[8]   = {};
#        pragma unroll
    for (int j = 0; j < 2; j++) {
        const uint4 u = __ldcs(codes + j * 32);
        const uint4 l = inp[2 * j], h = inp[2 * j + 1];
        half2       v[8];
        swift_s8x8_12(make_uint2(u.x, u.y), v);
        swift_s8x8_12(make_uint2(u.z, u.w), v + 4);
#        pragma unroll
        for (int i = 0; i < 8; i++) {
            v[i] = __hmul2(v[i], scale);
        }
        const auto * b = (const unsigned *) v;
        SWIFT_MMA12_8N8K4(a, l.x, l.y, b[0], b[1]);
        SWIFT_MMA12_8N8K4(a, l.z, l.w, b[2], b[3]);
        SWIFT_MMA12_8N8K4(a, h.x, h.y, b[4], b[5]);
        SWIFT_MMA12_8N8K4(a, h.z, h.w, b[6], b[7]);
    }
    __shared__ float4 buf[warps][32];
    if (lane < 16) {
        buf[warp][lane]      = make_float4(a[0], a[1], a[4], a[5]);
        buf[warp][lane + 16] = make_float4(a[2], a[3], a[6], a[7]);
    }
    __syncthreads();
    if (tid < 4 * width) {
        const int r = tid / width, c = tid % width;
        const int pos = 4 * ((c / 8) * 4 + (c & 2) + (r & 1)) + (r & 2) * 32 + (c & 4) / 2 + (c & 1);
        float     s   = 0.f;
#        pragma unroll
        for (int i = 0; i < 16; i++) {
            const int j = pos + (i % Bands) * width * 2;
            s += ((const float *) buf[i / Bands])[j];
        }
        proj[r * 2048 + block * width + c] = __fmul_rn(s, ggml_cuda_op_sigmoid_single(side[r]));
    }
#    else
    GGML_UNUSED_VARS(bank, input, proj, side, act, q);
    NO_DEVICE_CODE;
#    endif
}

template <ggml_type type>
__launch_bounds__(128, 1) static __global__ void swift_finish12(const mmvq_moe_reduce_args a,
                                                                const block_q8_1 * __restrict__ xq,
                                                                const float * projected,
                                                                float *       result) {
    const int        token  = blockIdx.y;
    const int        row    = (blockIdx.x + gridDim.x * blockIdx.z) * 4;
    const int        lane   = threadIdx.x;
    const bool       reduce = threadIdx.y == 0 && lane < 4;
    __shared__ float partial[8][4];
    const int        idx   = token * 2048 + row + lane;
    const float      extra = reduce ? __ldg(projected + idx) : 0.f;
    float4           lo = {}, hi = {};
    if (reduce) {
        const float4 * w = reinterpret_cast<const float4 *>(a.weights + token * 8);
        lo               = __ldg(w);
        hi               = __ldg(w + 1);
    }
#    pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        const int route  = threadIdx.y + pass * 4;
        const int slot   = token * 8 + route;
        const int el     = __ldg(a.ids + token * 256 + route);
        float     tmp[4] = {};
        if (unsigned(el) < 256u) {
            const int base = el * 4096 + row * 2;
#    pragma unroll
            for (int i = 0; i < 4; i++) {
                const int    block = base + i * 2 + lane / 16;
                const auto * y     = xq + slot * 16 + (lane / 16) * 8;
                if constexpr (type == GGML_TYPE_Q5_K) {
                    tmp[i] += swift_q45_12<type>(a.vx, y, block, 2 * (lane % 16));
                } else {
                    tmp[i] += swift_q6_12(a.vx, y, block, 2 * (lane % 16));
                }
            }
        }
        const float p = swift_pack12(tmp[0], tmp[2], 16);
        const float q = swift_pack12(tmp[1], tmp[3], 16);
        const float r = warp_reduce_sum<8>(swift_pack12(p, q, 8));
        if ((lane & 7) == 0) {
            partial[route][lane / 8] = r;
        }
    }
    __syncthreads();
    if (reduce) {
        const float weights[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
        float       sum        = 0.f;
#    pragma unroll
        for (int i = 0; i < 8; i++) {
            const float p = partial[i][lane];
            sum           = i == 0 ? __fmul_rn(p, weights[i]) : __fmaf_rn(p, weights[i], sum);
        }
        if (result != a.dst) {
            a.dst[idx] = sum;
        }
        result[idx] = __fadd_rn(sum, extra);
    }
}

bool swift_end12(ggml_backend_cuda_context & ctx,
                 const ggml_tensor *         down,
                 const ggml_tensor *         weights,
                 const ggml_tensor *         result,
                 const ggml_tensor *         res,
                 const ggml_tensor *         dw,
                 float *                     work);

bool swift_end12(ggml_backend_cuda_context & ctx,
                 const ggml_tensor *         down,
                 const ggml_tensor *         weights,
                 const ggml_tensor *         result,
                 const ggml_tensor *         res,
                 const ggml_tensor *         dw,
                 float *                     work) {
    static const bool enabled = []() {
        const char * h = swift_cuda_setting("GGML_CUDA_SM70_DOWN_HALF_Q8", "1");
        const char * r = swift_cuda_v2_setting("THUNDER_SWIFT_ROWS11", "5");
        const char * d = swift_cuda_setting("THUNDER_SWIFT_DOWN7", "1");
        return h && !strcmp(h, "1") && r && !strcmp(r, "5") && d && !strcmp(d, "1");
    }();
    const auto *bank = down->src[0], *act = down->src[1], *ids = down->src[2];
    if (!enabled || !swift_moe12_enabled() || !sm70_moe_down_supported(down, ggml_cuda_info().devices[ctx.device].cc) ||
        down->ne[2] != 4 || act->type != GGML_TYPE_F16 || ggml_nelements(act) != 16384 ||
        ids->nb[1] != 256 * sizeof(int32_t) || uintptr_t(weights->data) % 16 || uintptr_t(work) % 16 ||
        !ggml_is_contiguous(weights) || ggml_nelements(weights) != 32) {
        return false;
    }
    const auto w = mmvq_moe_src0_resolve(bank, nullptr);
    if (w.expert_ptrs || !w.vx || uintptr_t(w.vx) % 16 || w.s02 != 4096 ||
        !swift_rows11_local(ggml_cuda_mul_mat_id_lut(ctx, down))) {
        return false;
    }
    mmvq_moe_reduce_args a = {};
    a.vx                   = w.vx;
    a.ids                  = (const int32_t *) ids->data;
    a.weights              = (const float *) weights->data;
    a.dst                  = (float *) res->data;
    // The old gate scratch is dead. Keep outputs below the live act
    // and side coefficients, located at work+69632 and work+70720.
    auto * q               = (block_q8_1 *) (work + 8192);
    swift_project12<1, 1><<<96, 512, 0, ctx.stream()>>>((const uint8_t *) dw->data, (const half *) (work + 69632), work,
                                                        work + 70720, (const half *) act->data, q);
    CUDA_CHECK(cudaGetLastError());
    const auto fn = bank->type == GGML_TYPE_Q5_K ? swift_finish12<GGML_TYPE_Q5_K> : swift_finish12<GGML_TYPE_Q6_K>;
    fn<<<dim3(16, 4, 32), dim3(32, 4), 0, ctx.stream()>>>(a, q, work, (float *) result->data);
    CUDA_CHECK(cudaGetLastError());
    static const bool notice = []() {
        GGML_LOG_WARN("Swift end12: joint projection, activation quantization and residual add\n");
        return true;
    }();
    GGML_UNUSED(notice);
    return true;
}

#endif
static __global__ void sm70_down_half_q8(const half * x, block_q8_1 * y) {
    const int    i  = blockIdx.x * 128 + threadIdx.x;
    const int    ib = i / QK8_1, iqs = i % QK8_1;
    const float  xi   = __half2float(x[i]);
    const float  amax = warp_reduce_max<QK8_1>(fabsf(xi));
    const float  d    = amax / 127.0f;
    const int8_t q    = amax == 0.0f ? 0 : roundf(xi / d);
    const int    sum  = warp_reduce_sum<QK8_1>((int) q);
    y[ib].qs[iqs]     = q;
    if (iqs == 0) {
        y[ib].ds = make_half2(d, d * sum);
    }
}

void ggml_cuda_mmvq_moe_down_reduce(ggml_backend_cuda_context & ctx, const ggml_tensor * down,
        const ggml_tensor * weights, const ggml_tensor * expert_scale, ggml_tensor * dst,
        const char * const * expert_ptrs, const half * act_h) {
    const ggml_tensor * src0 = down->src[0];
    const ggml_tensor * src1 = down->src[1];
    const ggml_tensor * ids  = down->src[2];

    const mmvq_moe_src0 w = mmvq_moe_src0_resolve(src0, expert_ptrs);

    mmvq_moe_reduce_args a = {};
    a.vx               = w.vx;
    a.expert_ptrs      = w.expert_ptrs;
    if (act_h != nullptr) {

        a.act           = act_h;
        a.s_act_slot    = src1->ne[0];
        a.s_act_tok     = src1->ne[0]*src1->ne[1];
        a.nchannels_act = (int) src1->ne[1];
    } else {
        a.act           = src1->data;
        a.s_act_slot    = src1->nb[1] / ggml_type_size(src1->type);
        a.s_act_tok     = src1->nb[2] / ggml_type_size(src1->type);
        a.nchannels_act = (int) src1->ne[1];
    }
    a.ids              = (const int32_t *) ids->data;
    a.weights          = (const float *) weights->data;
    a.expert_scale     = expert_scale != nullptr ? (const float *) expert_scale->data : nullptr;
    a.dst              = (float *) dst->data;
    a.ncols_x          = (int) src0->ne[0];
    a.nrows_x          = (int) src0->ne[1];
    a.stride_row_x     = (int) (src0->nb[1] / ggml_type_size(src0->type));
    a.stride_channel_x = (int) w.s02;
    a.stride_col_dst   = (int) (dst->nb[1] / sizeof(float));
    a.n_tokens         = (int) down->ne[2];
    a.n_used           = (int) down->ne[1];
    a.ids_stride       = (int) (ids->nb[1] / ggml_type_size(ids->type));
    a.lut              = ggml_cuda_mul_mat_id_lut(ctx, down);
    GGML_ASSERT(a.lut.n >= src0->ne[2]);
    if (sm70_moe_down_supported(down, ggml_cuda_info().devices[ctx.device].cc)) {
        static const bool announced = [] {
            GGML_LOG_INFO("SM70 MoE fused top-8 down active (K=512, M=2048)\n");
            return true;
        }();
        GGML_UNUSED(announced);
        const float * x = (const float *) a.act;
        ggml_cuda_pool_alloc<float> converted(ctx.pool());
        static const bool           half_q8 = [] {
            const char * s = swift_cuda_setting("GGML_CUDA_SM70_DOWN_HALF_Q8", "1");
            return s && std::strcmp(s, "1") == 0;
        }();
        const bool from_half = act_h != nullptr || src1->type == GGML_TYPE_F16;
        const bool direct    = half_q8 && from_half && ggml_nelements(src1) == 4096 * a.n_tokens;
        if (from_half && !direct) {
            converted.alloc(ggml_nelements(src1));
            ggml_get_to_fp32_cuda(GGML_TYPE_F16)(a.act, converted.get(), ggml_nelements(src1), ctx.stream());
            x = converted.get();
        }
        const int                        padded = direct ? 512 : GGML_PAD(a.ncols_x, MATRIX_ROW_PADDING);
        ggml_cuda_pool_alloc<block_q8_1> xq(ctx.pool(), a.n_tokens*8*(padded/QK8_1));
        if (direct) {
            static const bool announced_half = [] {
                GGML_LOG_INFO("SM70 MoE down direct F16 to Q8_1 active\n");
                return true;
            }();
            GGML_UNUSED(announced_half);
            sm70_down_half_q8<<<32 * a.n_tokens, 128, 0, ctx.stream()>>>((const half *) a.act, xq.get());
            CUDA_CHECK(cudaGetLastError());
        } else {
            quantize_row_q8_1_cuda(x, xq.get(), a.ncols_x, a.ncols_x, 8 * a.ncols_x, 8 * a.ncols_x * a.n_tokens, padded,
                                   8, a.n_tokens, 1, ctx.stream());
        }
        auto kernel = src0->type == GGML_TYPE_Q5_K ? sm70_moe_down<GGML_TYPE_Q5_K> : sm70_moe_down<GGML_TYPE_Q6_K>;
        static const unsigned tile = swift_tile6("THUNDER_SWIFT_DOWN6");
        dim3                  grid(a.nrows_x / 4, a.n_tokens);
        if (tile != 512 && a.nrows_x == 2048 && a.n_tokens == 4) {
            grid                   = dim3(tile, 4, 512 / tile);
            static const bool once = []() {
                GGML_LOG_WARN("Swift down6 tile %u\n", tile);
                return true;
            }();
            GGML_UNUSED(once);
        }
        static const int down7 = [] {
            const char * s = swift_cuda_setting("THUNDER_SWIFT_DOWN7", "1");
            if (s && !std::strcmp(s, "1")) {
                return 1;
            }
            if (s && !std::strcmp(s, "2")) {
                return 2;
            }
            return 0;
        }();
        // Keep the original kernel for separate expert scales and for any
        // unaligned float4 access. All other guards come from sm70_moe_down_supported.
        if (down7 && !a.expert_scale && a.n_used == 8 && a.ncols_x == 512 && a.nrows_x == 2048 &&
            (down7 == 2 || (uintptr_t(a.weights) % alignof(float4)) == 0)) {
            if (down7 == 1) {
                kernel = src0->type == GGML_TYPE_Q5_K ? swift_moe_down7<GGML_TYPE_Q5_K, false> :
                                                        swift_moe_down7<GGML_TYPE_Q6_K, false>;
            } else {
                kernel = src0->type == GGML_TYPE_Q5_K ? swift_moe_down7<GGML_TYPE_Q5_K, true> :
                                                        swift_moe_down7<GGML_TYPE_Q6_K, true>;
            }
            static const bool announced7 = [] {
                GGML_LOG_WARN("Swift SM70 MoE down7 mode %d\n", down7);
                return true;
            }();
            GGML_UNUSED(announced7);
            static const int rows11 = []() {
                const char * s = swift_cuda_v2_setting("THUNDER_SWIFT_ROWS11", "5");
                return s && s[0] >= '1' && s[0] <= '6' && !s[1] ? int(*s - '0') : 0;
            }();
            if (rows11 && down7 == 1 && direct && padded == 512 && a.n_tokens == 4 && !a.expert_ptrs &&
                a.ids_stride == 256 && a.stride_row_x == 2 && a.stride_channel_x == 4096 && a.stride_col_dst == 2048 &&
                swift_rows11_local(a.lut)) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if (rows11 == 5 && swift_moe12_enabled() && !(uintptr_t(a.vx) % 16)) {
                    const auto fn =
                        src0->type == GGML_TYPE_Q5_K ? swift_rows12<GGML_TYPE_Q5_K> : swift_rows12<GGML_TYPE_Q6_K>;
                    fn<<<dim3(16, 4, 32), dim3(32, 4), 0, ctx.stream()>>>(a, xq.get(), 16);
                    CUDA_CHECK(cudaGetLastError());
                    static const bool once12 = []() {
                        GGML_LOG_WARN("Swift rows12: SM70 expert down\n");
                        return true;
                    }();
                    GGML_UNUSED(once12);
                    return;
                }
#endif
                const int  rows  = rows11 == 1 || rows11 == 5 ? 4 : 8;
                const int  warps = rows11 >= 5 ? 4 : 8;
                const int  width = 64 / rows;
                const auto fn    = src0->type == GGML_TYPE_Q5_K ? swift_rows11_kernel<GGML_TYPE_Q5_K>(rows11) :
                                                                  swift_rows11_kernel<GGML_TYPE_Q6_K>(rows11);
                fn<<<dim3(width, 4, 32), dim3(32, warps), 0, ctx.stream()>>>(a, xq.get(), 16);
                CUDA_CHECK(cudaGetLastError());
                static const bool once11 = []() {
                    GGML_LOG_WARN("Swift rows11: SM70 expert down mode %d\n", rows11);
                    return true;
                }();
                GGML_UNUSED(once11);
                return;
            }
        }
        kernel<<<grid, dim3(WARP_SIZE, 8), 0, ctx.stream()>>>(a, xq.get(), padded / QK8_1);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (act_h != nullptr || src1->type == GGML_TYPE_F16) {
        mul_mat_vec_q_moe_reduce_switch_type<half>(src0->type, a, ctx.stream());
    } else {
        mul_mat_vec_q_moe_reduce_switch_type<float>(src0->type, a, ctx.stream());
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, ggml_cuda_expert_lut{}, false, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
