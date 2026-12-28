#include "argsort.cuh"
#include "swift-config.cuh"
#include "top-k.cuh"

#include <cstdlib>
#include <cstring>

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Nano prefill uses 2048 of up to 1M scores per query. A block covers at most
// 16384 columns, so its counts fit in 16 bits. The upper half accumulates the
// remaining key suffix modulo 2^16. When the count is one this suffix is exact.
template<int SHIFT = -1>
static __global__ void nano_top_k_histogram(
        const float * __restrict__ src, const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms, int ncols, int block_cols, int blocks_per_row, int pass) {
    constexpr bool fast = SHIFT >= 0;
    const int shift = fast ? SHIFT : pass;
    const int row = blockIdx.x / blocks_per_row;
    const int tid = threadIdx.x;
    const int begin = (blockIdx.x % blocks_per_row)*block_cols;
    const int end = min(begin + block_cols, ncols);
    const float * row_src = src + (size_t) row*ncols;
    int * bins = block_histograms + (size_t) blockIdx.x*256;
    const top_k_radix_state state = SHIFT == 24 ? top_k_radix_state{} : states[row];
    __shared__ uint32_t histogram[256];
    __shared__ uint32_t previous;
    histogram[tid] = 0;
    if (tid == 0) {
        previous = shift == 24 ? 0xffffu : (uint32_t) bins[(state.prefix >> ((shift + 8) & 31)) & 255];
    }
    __syncthreads();

    // Reuse the selected bin of the previous pass before replacing the histogram.
    const uint32_t count = previous & 0xffffu;
    if (count == 0) {
        bins[tid] = 0;
        return;
    }
    if (count == 1 && shift <= 8) {
        const uint32_t suffix = previous >> 16;
        bins[tid] = ((suffix >> shift) & 255) == (uint32_t) tid ?
                (int) (1u | (shift == 8 ? (suffix & 255u) << 16 : 0u)) : 0;
        return;
    }
    constexpr int width = fast ? 4 : 1;
    for (int base = begin; base < end; base += width*256) {
        const int col0 = base + width*tid;
        float4 v = {};
        if (col0 < end) {
            if constexpr (fast) {
                v = *(const float4 *) (row_src + col0);
            } else {
                v.x = row_src[col0];
            }
        }
        const float values[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int j = 0; j < width; ++j) {
            const int col = col0 + j;
            const uint32_t key = top_k_float_to_ordered(values[j]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            if (shift == 24) {
                // Many keys share an exponent. Update each bin once per warp.
                const uint32_t bin = col < end ? key >> 24 : 256u;
                const unsigned peers = __match_any_sync(0xffffffffu, bin);
                if (bin < 256 && (tid & 31) == __ffs(peers) - 1) {
                    atomicAdd(&histogram[bin], __popc(peers));
                }
                continue;
            }
#endif
            if (col < end && (key & state.prefix_mask) == state.prefix) {
                const uint32_t suffix = shift == 16 ? key & 0xffffu : shift == 8 ? key & 255u : 0u;
                atomicAdd(&histogram[(key >> shift) & 255], 1u | (suffix << 16));
            }
        }
    }
    __syncthreads();
    // The final pass stores plain counts, preserving the existing tie gather.
    bins[tid] = (int) histogram[tid];
}

// A single query exposes only one block of radix selection. Spread the
// input histograms across four groups, then scan bins in descending order.
// The selected bin and the remaining rank match the serial selection.
static __global__ void __launch_bounds__(1024) nano_decode_radix_select(
        const int * __restrict__ histograms, top_k_radix_state * __restrict__ states,
        int blocks_per_row, int shift) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int group = tid / 256;
    const int col = 255 - tid % 256;
    const int lane = tid % 32;
    const int warp = tid / 32;
    __shared__ int partial[4][256];
    __shared__ int totals[8];
    __shared__ int rank;
    if (tid == 0) {
        rank = states[row].rank;
    }

    int count = 0;
#pragma unroll 4
    for (int b = group; b < blocks_per_row; b += 4) {
        count += histograms[(row * blocks_per_row + b)*256 + col] & 0xffff;
    }
    partial[group][col] = count;
    __syncthreads();
    int prefix = 0;
    if (group == 0) {
        count += partial[1][col] + partial[2][col] + partial[3][col];
        prefix = count;
#pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            const int v = __shfl_up_sync(0xffffffffu, prefix, step);
            if (lane >= step) {
                prefix += v;
            }
        }
        if (lane == 31) {
            totals[warp] = prefix;
        }
    }
    __syncthreads();
    if (group == 0) {
#pragma unroll
        for (int b = 0; b < 7; ++b) {
            if (b < warp) {
                prefix += totals[b];
            }
        }
        if (prefix - count < rank && rank <= prefix) {
            states[row].rank = rank - (prefix - count);
            states[row].prefix |= (uint32_t) col << shift;
            states[row].prefix_mask |= 255u << shift;
        }
    }
}
#endif

template<int BLOCK_SIZE, int RADIX_BITS, bool PACKED = false>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        const int value = block_histograms[offset + tid];
        count += PACKED ? (value & 0xffff) : value;
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream,
        bool nano = false, bool decode = false) {
    GGML_UNUSED(nano);
    GGML_UNUSED(decode);
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (nano) {
                static const bool fast = [] {
                    const char * flag = std::getenv("THUNDER_NEMO_INDEX_FAST");
                    return flag && std::strcmp(flag, "1") == 0;
                }();
                // block_cols is a multiple of 256. Entire rows must also
                // begin and end at a float4 boundary, including the tail.
                const bool vector_bins = decode && fast && ncols % 4 == 0 && (uintptr_t) src % alignof(float4) == 0;
                if (vector_bins && shift == 24) {
                    nano_top_k_histogram<24><<<row_grid, BLOCK_SIZE, 0, stream>>>(
                            src, states, histograms, ncols, block_cols, blocks_per_row, shift);
                } else if (vector_bins && shift == 16) {
                    nano_top_k_histogram<16><<<row_grid, BLOCK_SIZE, 0, stream>>>(
                            src, states, histograms, ncols, block_cols, blocks_per_row, shift);
                } else if (vector_bins && shift == 8) {
                    nano_top_k_histogram<8><<<row_grid, BLOCK_SIZE, 0, stream>>>(
                            src, states, histograms, ncols, block_cols, blocks_per_row, shift);
                } else if (vector_bins && shift == 0) {
                    nano_top_k_histogram<0><<<row_grid, BLOCK_SIZE, 0, stream>>>(
                            src, states, histograms, ncols, block_cols, blocks_per_row, shift);
                } else {
                    nano_top_k_histogram<><<<row_grid, BLOCK_SIZE, 0, stream>>>(
                            src, states, histograms, ncols, block_cols, blocks_per_row, shift);
                }
                if (decode) {
                    nano_decode_radix_select<<<iter_nrows, 1024, 0, stream>>>(
                            histograms, states, blocks_per_row, shift);
                } else {
                    top_k_radix_select<BLOCK_SIZE, RADIX_BITS, true><<<iter_nrows, BLOCK_SIZE, 0, stream>>>(
                            histograms, states, blocks_per_row, shift);
                }
                continue;
            }
#endif
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}




static constexpr int TOP_K_BLOCK_SIZE = 1024;
static constexpr int TOP_K_CHUNK_SIZE = 1024;
static constexpr int TOP_K_MERGE_SIZE = 4096;

static int top_k_next_power_of_2(const int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}


static __device__ __forceinline__ bool top_k_better(const float av, const int ai, const float bv, const int bi) {
    return av > bv || (av == bv && ai < bi);
}


static __device__ __forceinline__ void top_k_compare_exchange(float * sv, int * si, const int a, const int b) {
    const float av = sv[a];
    const int   ai = si[a];
    const float bv = sv[b];
    const int   bi = si[b];
    if (top_k_better(bv, bi, av, ai)) {
        sv[a] = bv;
        si[a] = bi;
        sv[b] = av;
        si[b] = ai;
    }
}

static __global__ void top_k_bitonic_chunk(const float * __restrict__ src,
                                           float * __restrict__ cand_v,
                                           int * __restrict__ cand_i,
                                           const int ncols,
                                           const int k_pad) {
    const int col  = threadIdx.x;
    const int icol = blockIdx.x * TOP_K_CHUNK_SIZE + col;

    __shared__ float sv[TOP_K_CHUNK_SIZE];
    __shared__ int   si[TOP_K_CHUNK_SIZE];

    float v = -INFINITY;
    int   i = INT_MAX;
    if (icol < ncols) {
        v = src[(size_t) blockIdx.y * ncols + icol];

        v = isnan(v) ? -INFINITY : v;
        i = icol;
    }
    sv[col] = v;
    si[col] = i;
    __syncthreads();

    for (int k = 2; k <= TOP_K_CHUNK_SIZE; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            const int ixj = col ^ j;
            if (ixj > col) {
                if ((col & k) == 0) {
                    top_k_compare_exchange(sv, si, col, ixj);
                } else {
                    top_k_compare_exchange(sv, si, ixj, col);
                }
            }
            __syncthreads();
        }
    }

    if (col < k_pad) {
        const size_t off = ((size_t) blockIdx.y * gridDim.x + blockIdx.x) * k_pad + col;
        cand_v[off] = sv[col];
        cand_i[off] = si[col];
    }
}


template<bool FINAL>
static __global__ void top_k_bitonic_merge(const float * __restrict__ cand_v,
                                           const int * __restrict__ cand_i,
                                           float * __restrict__ out_v,
                                           int * __restrict__ out_i,
                                           int * __restrict__ dst,
                                           const int n_cand,
                                           const int n_pad,
                                           const int k,
                                           const int k_pad) {
    const int tid = threadIdx.x;
    const int row = blockIdx.y;

    __shared__ float sv[TOP_K_MERGE_SIZE];
    __shared__ int   si[TOP_K_MERGE_SIZE];

    const float * row_v = cand_v + (size_t) row * n_cand;
    const int *   row_i = cand_i + (size_t) row * n_cand;
    const int     base  = blockIdx.x * TOP_K_MERGE_SIZE;

    for (int i = tid; i < n_pad; i += TOP_K_BLOCK_SIZE) {
        const int ig = base + i;
        if (ig < n_cand) {
            sv[i] = row_v[ig];
            si[i] = row_i[ig];
        } else {
            sv[i] = -INFINITY;
            si[i] = INT_MAX;
        }
    }
    __syncthreads();

    for (int kk = 2; kk <= n_pad; kk *= 2) {
        for (int j = kk / 2; j > 0; j /= 2) {
            for (int i = tid; i < n_pad; i += TOP_K_BLOCK_SIZE) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    if ((i & kk) == 0) {
                        top_k_compare_exchange(sv, si, i, ixj);
                    } else {
                        top_k_compare_exchange(sv, si, ixj, i);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (FINAL) {
        for (int i = tid; i < k; i += TOP_K_BLOCK_SIZE) {
            dst[(size_t) row * k + i] = si[i];
        }
    } else {
        const size_t off = ((size_t) row * gridDim.x + blockIdx.x) * k_pad;
        for (int i = tid; i < k_pad; i += TOP_K_BLOCK_SIZE) {
            out_v[off + i] = sv[i];
            out_i[off + i] = si[i];
        }
    }
}

static void top_k_bitonic_cuda(ggml_cuda_pool & pool,
                               const float *    src,
                               int *            dst,
                               const int        ncols,
                               const int        nrows,
                               const int        k,
                               cudaStream_t     stream) {
    const int k_pad    = top_k_next_power_of_2(k);
    const int n_chunks = (ncols + TOP_K_CHUNK_SIZE - 1) / TOP_K_CHUNK_SIZE;


    const size_t n_pairs = (size_t) nrows * n_chunks * k_pad;

    ggml_cuda_pool_alloc<float> cand_v_alloc(pool, 2 * n_pairs);
    ggml_cuda_pool_alloc<int>   cand_i_alloc(pool, 2 * n_pairs);
    float * cand_v[2] = { cand_v_alloc.get(), cand_v_alloc.get() + n_pairs };
    int *   cand_i[2] = { cand_i_alloc.get(), cand_i_alloc.get() + n_pairs };

    top_k_bitonic_chunk<<<dim3(n_chunks, nrows), TOP_K_BLOCK_SIZE, 0, stream>>>(
        src, cand_v[0], cand_i[0], ncols, k_pad);

    size_t n_cand_cur = (size_t) n_chunks * k_pad;
    int    cur        = 0;
    while (true) {
        const int n_chunks_merge = (int) ((n_cand_cur + TOP_K_MERGE_SIZE - 1) / TOP_K_MERGE_SIZE);
        const int n_pad = n_cand_cur > TOP_K_MERGE_SIZE ? TOP_K_MERGE_SIZE : top_k_next_power_of_2((int) n_cand_cur);

        if (n_chunks_merge == 1) {
            top_k_bitonic_merge<true><<<dim3(1, nrows), TOP_K_BLOCK_SIZE, 0, stream>>>(
                cand_v[cur], cand_i[cur], nullptr, nullptr, dst, (int) n_cand_cur, n_pad, k, k_pad);
            break;
        }

        top_k_bitonic_merge<false><<<dim3(n_chunks_merge, nrows), TOP_K_BLOCK_SIZE, 0, stream>>>(
            cand_v[cur], cand_i[cur], cand_v[cur ^ 1], cand_i[cur ^ 1], nullptr, (int) n_cand_cur, n_pad, k, k_pad);

        n_cand_cur = (size_t) n_chunks_merge * k_pad;
        cur ^= 1;
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static constexpr int SWIFT_TOP1_COLS    = 248320;
static constexpr int SWIFT_COMPACT_COLS = 120864;
static constexpr int SWIFT_TOP1_THREADS = 256;
static constexpr int SWIFT_TOP1_TILE    = 2 * SWIFT_TOP1_THREADS;
static constexpr int SWIFT_TOP1_BLOCKS  = SWIFT_TOP1_COLS / SWIFT_TOP1_TILE;
static_assert(SWIFT_TOP1_COLS % SWIFT_TOP1_TILE == 0, "draft rows must contain whole tiles");
static_assert(SWIFT_TOP1_BLOCKS <= SWIFT_TOP1_TILE, "partial maxima must fit one tile");

struct swift_top1_pair {
    float value;
    int   index;
};

static __device__ __forceinline__ swift_top1_pair swift_top1_best(swift_top1_pair a, swift_top1_pair b) {
    return top_k_better(b.value, b.index, a.value, a.index) ? b : a;
}

static __device__ __forceinline__ swift_top1_pair swift_top1_warp(swift_top1_pair best) {
#    pragma unroll
    for (int d = WARP_SIZE / 2; d > 0; d >>= 1) {
        const float v = ggml_cuda_shfl_xor(best.value, d, WARP_SIZE);
        const int   i = ggml_cuda_shfl_xor(best.index, d, WARP_SIZE);
        best          = swift_top1_best(best, { v, i });
    }
    return best;
}

// The compact projection ends in a partial tile. Preserve the original
// column indices when comparing tile winners, including ties.
template <bool FINAL, int COLS = SWIFT_TOP1_COLS>
static __global__ void swift_top1_reduce(const float * __restrict__ src,
                                         swift_top1_pair * __restrict__ partial,
                                         int * __restrict__ dst) {
    constexpr int blocks = (COLS + SWIFT_TOP1_TILE - 1) / SWIFT_TOP1_TILE;
    static_assert(blocks <= SWIFT_TOP1_TILE, "partial maxima must fit one tile");
    constexpr int              nwarps = SWIFT_TOP1_THREADS / WARP_SIZE;
    __shared__ swift_top1_pair winners[nwarps];
    const int                  tid  = threadIdx.x;
    const int                  lane = tid % WARP_SIZE;
    const int                  warp = tid / WARP_SIZE;
    const swift_top1_pair      pad  = { -INFINITY, INT_MAX };
    swift_top1_pair            best = pad;
#    pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int idx = blockIdx.x * SWIFT_TOP1_TILE + tid + j * SWIFT_TOP1_THREADS;
        if (FINAL) {
            if (idx < blocks) {
                best = swift_top1_best(best, partial[idx]);
            }
        } else if (COLS % SWIFT_TOP1_TILE == 0 || idx < COLS) {
            const float v = src[idx];
            // Match top_k_bitonic_chunk, including all-NaN and all-(-inf) rows.
            best          = swift_top1_best(best, { isnan(v) ? -INFINITY : v, idx });
        }
    }
    best = swift_top1_warp(best);
    if (lane == 0) {
        winners[warp] = best;
    }
    __syncthreads();
    if (warp == 0) {
        best = lane < nwarps ? winners[lane] : pad;
        best = swift_top1_warp(best);
        if (lane == 0) {
            if (FINAL) {
                dst[0] = best.index;
            } else {
                partial[blockIdx.x] = best;
            }
        }
    }
}
#endif

// Exact k<=64: an ordered key with a reversed index preserves ties including +0/-0.
// Inputs and outputs of each merge are descending lists of 64. No atomics.
using swift_key = unsigned long long;

static __device__ __forceinline__ swift_key swift_key_of(float v, unsigned int id) {
    if (isnan(v)) {
        v = -INFINITY;
    }
    unsigned b = __float_as_uint(v);
    // Match the exact f32 comparison mode of the bitonic reference, also under -ftz=true.
    if (v == 0.0f) {
        b = 0;
    }
    b ^= (b >> 31) ? ~0u : (1u << 31);
    return (swift_key(b) << 32) | (~id);
}

static __device__ __forceinline__ swift_key swift_half_merge(swift_key x) {
#pragma unroll
    for (int s = 16; s; s >>= 1) {
        const swift_key y = __shfl_xor_sync(0xffffffffu, x, s);
        if (((threadIdx.x & s) == 0) ? (y > x) : (y < x)) {
            x = y;
        }
    }
    return x;
}

template <int PASS>
static __global__ void __launch_bounds__(1024, 1) swift_sorted64(const float *     logits,
                                                                 const swift_key * in,
                                                                 swift_key *       out,
                                                                 int *             ids,
                                                                 int               k) {
    constexpr int        n   = PASS == 0 ? 248320 : PASS == 1 ? 243 * 64 : 16 * 64;
    const unsigned       i   = threadIdx.x;
    const unsigned       off = blockIdx.x * 1024 + i;
    const unsigned       idx = blockIdx.y * n + off;
    __shared__ swift_key buf[1024];
    swift_key            x = 0;
    if (off < n) {
        if constexpr (PASS == 0) {
            x = swift_key_of(logits[idx], off);
        } else {
            x = in[idx];
        }
    }
    if constexpr (PASS == 0) {
        // Sort each warp. Merge adjacent warps as complementary halves.
#pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
            for (int stride = size / 2; stride; stride >>= 1) {
                const swift_key y  = __shfl_xor_sync(0xffffffffu, x, stride);
                const bool      hi = ((i & stride) == 0) == ((i & size) == 0);
                if (hi ? (y > x) : (y < x)) {
                    x = y;
                }
            }
        }
        buf[i] = x;
        __syncthreads();
        swift_key y = buf[i ^ 32];
        if ((i & 32) ? (y < x) : (y > x)) {
            x = y;
        }
        x = swift_half_merge(x);
    }
#pragma unroll
    for (int gap = 64; gap <= 512; gap *= 2) {
        // Within each surviving 64, pair a sorted prefix with the next
        // prefix reversed, discard the lower half and sort the upper half.
        __syncthreads();
        if ((i & (gap - 1)) < 64) {
            buf[i] = x;
        }
        __syncthreads();
        const bool active = (i & (2 * gap - 1)) < 64;
        if (active) {
            swift_key y = buf[i ^ (gap | 63)];
            if (y > x) {
                x = y;
            }
        }
        __syncthreads();
        if (active) {
            buf[i] = x;
        }
        __syncthreads();
        if (active) {
            swift_key y = buf[i ^ 32];
            if ((i & 32) ? (y < x) : (y > x)) {
                x = y;
            }
            x = swift_half_merge(x);
        }
    }
    if constexpr (PASS == 2) {
        if (i < unsigned(k)) {
            ids[blockIdx.y * k + i] = int(~unsigned(x));
        }
    } else {
        if (i < 64) {
            out[(blockIdx.y * gridDim.x + blockIdx.x) * 64 + i] = x;
        }
    }
}

// For each row, only groups containing one of the 64 largest maxima
// can contain a top-64 token. A discarded group has at least 64 distinct
// witnesses ahead of every one of its keys, including on exact ties.
// Use the original score and inverted full token ID in all comparisons.
template <int COLS = SWIFT_TOP1_COLS>
static __global__ void swift_max12(const float * logits, swift_key * keys) {
    const int      lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned i = blockIdx.x * 256 + threadIdx.x;
    swift_key      x = swift_key_of(logits[blockIdx.y * COLS + i], i);
#pragma unroll
    for (int t = 16; t; t /= 2) {
        const swift_key other = __shfl_xor_sync(0xffffffffu, x, t);
        if (other > x) {
            x = other;
        }
    }
    __shared__ swift_key part[8];
    if (!lane) {
        part[warp] = x;
    }
    __syncthreads();
    if (!warp) {
        x = part[lane & 7];
#pragma unroll
        for (int t = 4; t; t /= 2) {
            const swift_key other = __shfl_xor_sync(0xffffffffu, x, t);
            if (other > x) {
                x = other;
            }
        }
        if (!lane) {
            keys[blockIdx.y * (COLS / 256) + blockIdx.x] = x;
        }
    }
}

template <int PASS, int COLS = SWIFT_TOP1_COLS>
static __global__ void __launch_bounds__(1024, 1) swift_sort12(const float *     logits,
                                                               const swift_key * in,
                                                               swift_key *       out,
                                                               int *             ids,
                                                               int               k) {
    const unsigned       i   = threadIdx.x;
    const unsigned       off = blockIdx.x * 1024 + i;
    __shared__ swift_key buf[1024];
    swift_key            x = 0;
    if constexpr (PASS == 0) {
        if (i < (COLS / 256)) {
            x = in[blockIdx.y * (COLS / 256) + i];
        }
    } else if constexpr (PASS == 1) {
        const unsigned winner = ~unsigned(in[blockIdx.y * 64 + off / 256]);
        const unsigned idx    = (winner & ~255u) + (off & 255u);
        x                     = swift_key_of(logits[blockIdx.y * COLS + idx], idx);
    } else {
        x = in[blockIdx.y * 1024 + i];
    }
    if constexpr (PASS < 2) {
        // Sort each warp. Merge adjacent warps as complementary halves.
#pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
#pragma unroll
            for (int stride = size / 2; stride; stride >>= 1) {
                const swift_key y  = __shfl_xor_sync(0xffffffffu, x, stride);
                const bool      hi = ((i & stride) == 0) == ((i & size) == 0);
                if (hi ? (y > x) : (y < x)) {
                    x = y;
                }
            }
        }
        buf[i] = x;
        __syncthreads();
        swift_key y = buf[i ^ 32];
        if ((i & 32) ? (y < x) : (y > x)) {
            x = y;
        }
        x = swift_half_merge(x);
    }
#pragma unroll
    for (int gap = 64; gap <= 512; gap *= 2) {
        // Within each surviving 64, pair a sorted prefix with the next
        // prefix reversed, discard the lower half and sort the upper half.
        __syncthreads();
        if ((i & (gap - 1)) < 64) {
            buf[i] = x;
        }
        __syncthreads();
        const bool active = (i & (2 * gap - 1)) < 64;
        if (active) {
            swift_key y = buf[i ^ (gap | 63)];
            if (y > x) {
                x = y;
            }
        }
        __syncthreads();
        if (active) {
            buf[i] = x;
        }
        __syncthreads();
        if (active) {
            swift_key y = buf[i ^ 32];
            if ((i & 32) ? (y < x) : (y > x)) {
                x = y;
            }
            x = swift_half_merge(x);
        }
    }
    if constexpr (PASS == 2) {
        if (i < unsigned(k)) {
            ids[blockIdx.y * k + i] = int(~unsigned(x));
        }
    } else {
        if (i < 64) {
            out[(blockIdx.y * gridDim.x + blockIdx.x) * 64 + i] = x;
        }
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (k == 2048 && ncols >= 8192 && ncols <= 262144 && nrows >= 1 && nrows <= 3 &&
            src0->op == GGML_OP_LIGHTNING_INDEXER && src0->src[0]->ne[0] == 128 && src0->src[0]->ne[1] == 4 &&
            (ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_VOLTA ||
             ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_AMPERE_GA10X)) {
        static const bool enabled = [] {
            const char * value = std::getenv("THUNDER_NEMO_TOPK_DECODE");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (enabled) {
            top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream, true, true);
            return;
        }
    }
    if (k == 2048 && ncols >= 4096 && ncols <= 1048576 && nrows >= 16 &&
            src0->op == GGML_OP_LIGHTNING_INDEXER && src0->src[0]->ne[0] == 128 && src0->src[0]->ne[1] == 4 &&
            (ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_VOLTA ||
             ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_AMPERE_GA10X)) {
        static const bool enabled = [] {
            const char * value = std::getenv("THUNDER_NEMO_INDEX_TOPK");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (enabled) {
            top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream, true);
            return;
        }
    }
    // Nano has exactly 1,024 groups of 256 logits. Keep the 64 winning
    // groups, then rank them with the same score and full token ID keys.
    constexpr int nano_vocab = 262144;
    if (ncols == nano_vocab && nrows >= 1 && nrows <= 4 && k >= 1 && k <= 64 &&
            ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_VOLTA) {
        static const bool enabled = [] {
            const char * flag = std::getenv("THUNDER_NEMO_LOGITS");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        if (enabled) {
            if (nrows == 1 && k == 1) {
                constexpr int blocks = nano_vocab / SWIFT_TOP1_TILE;
                ggml_cuda_pool_alloc<swift_top1_pair> partial(pool, blocks);
                swift_top1_reduce<false, nano_vocab><<<blocks, SWIFT_TOP1_THREADS, 0, stream>>>(src0_d, partial.get(), dst_d);
                swift_top1_reduce<true, nano_vocab><<<1, SWIFT_TOP1_THREADS, 0, stream>>>(src0_d, partial.get(), dst_d);
            } else {
                ggml_cuda_pool_alloc<swift_key> keys(pool, nrows * (1024 + 64));
                swift_key * a = keys.get();
                swift_key * b = a + nrows * 1024;
                swift_max12<nano_vocab><<<dim3(1024, nrows), 256, 0, stream>>>(src0_d, a);
                swift_sort12<0, nano_vocab><<<dim3(1, nrows), 1024, 0, stream>>>(nullptr, a, b, nullptr, int(k));
                swift_sort12<1, nano_vocab><<<dim3(16, nrows), 1024, 0, stream>>>(src0_d, b, a, nullptr, int(k));
                swift_sort12<2, nano_vocab><<<dim3(1, nrows), 1024, 0, stream>>>(nullptr, a, nullptr, dst_d, int(k));
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (nrows == 1 && ncols == SWIFT_COMPACT_COLS && k == 1 &&
        ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_VOLTA &&
        std::strcmp(src0->name, "swift16_compact_logits") == 0) {
        static const bool enabled = [] {
            const char * flag = swift_cuda_v22_setting("THUNDER_SWIFT_COMPACT16", nullptr);
            const char * top1 = swift_cuda_v22_setting("THUNDER_SWIFT_TOP1", "1");
            return flag && std::strcmp(flag, "1") == 0 && top1 && std::strcmp(top1, "1") == 0;
        }();
        if (enabled) {
            constexpr int blocks = (SWIFT_COMPACT_COLS + SWIFT_TOP1_TILE - 1) / SWIFT_TOP1_TILE;
            ggml_cuda_pool_alloc<swift_top1_pair> partial(pool, blocks);
            swift_top1_reduce<false, SWIFT_COMPACT_COLS>
                <<<blocks, SWIFT_TOP1_THREADS, 0, stream>>>(src0_d, partial.get(), dst_d);
            swift_top1_reduce<true, SWIFT_COMPACT_COLS>
                <<<1, SWIFT_TOP1_THREADS, 0, stream>>>(src0_d, partial.get(), dst_d);
            CUDA_CHECK(cudaGetLastError());
            static const bool announced = [] {
                GGML_LOG_WARN("Swift compact16: two-pass SM70 top-1 active\n");
                return true;
            }();
            GGML_UNUSED(announced);
            return;
        }
    }
    if (nrows == 1 && ncols == SWIFT_TOP1_COLS && k == 1) {
        // Read once per process, before any CUDA graph captures this path.
        static const bool enabled = []() {
            const char * flag = swift_cuda_setting("THUNDER_SWIFT_TOP1", "1");
            return flag && flag[0] == '1' && flag[1] == '\0';
        }();
        if (enabled) {
            ggml_cuda_pool_alloc<swift_top1_pair> partial(pool, SWIFT_TOP1_BLOCKS);
            swift_top1_reduce<false>
                <<<SWIFT_TOP1_BLOCKS, SWIFT_TOP1_THREADS, 0, stream>>>(src0_d, partial.get(), dst_d);
            swift_top1_reduce<true><<<1, SWIFT_TOP1_THREADS, 0, stream>>>(src0_d, partial.get(), dst_d);
            return;
        }
    }
#endif

    if (ncols == 248320 && nrows == 4 && k >= 2 && k <= 64 &&
        ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_VOLTA) {
        static const bool enabled = [] {
            const char * f = swift_cuda_setting("THUNDER_SWIFT_SORT", "1");
            return f && f[0] == '1' && !f[1];
        }();
        if (enabled) {
            static const bool announced = [&] {
                GGML_LOG_WARN("Swift: verify top-k %d, 4x248320\n", int(k));
                return true;
            }();
            GGML_UNUSED(announced);
            ggml_cuda_pool_alloc<swift_key> keys(pool, 4 * (243 + 16) * 64);
            swift_key *                     a = keys.get(), *b = a + 4 * 243 * 64;
            static const bool               sort12 = [] {
                const char * f = swift_cuda_v21_setting("THUNDER_SWIFT_SORT12", "1");
                return f && !strcmp(f, "1");
            }();
            if (sort12) {
                swift_max12<><<<dim3(970, 4), 256, 0, stream>>>(src0_d, a);
                swift_sort12<0><<<dim3(1, 4), 1024, 0, stream>>>(nullptr, a, b, nullptr, int(k));
                swift_sort12<1><<<dim3(16, 4), 1024, 0, stream>>>(src0_d, b, a, nullptr, int(k));
                swift_sort12<2><<<dim3(1, 4), 1024, 0, stream>>>(nullptr, a, nullptr, dst_d, int(k));
                static const bool notice = []() {
                    GGML_LOG_WARN("Swift sort12: exact grouped top-k active\n");
                    return true;
                }();
                GGML_UNUSED(notice);
            } else {
                swift_sorted64<0><<<dim3(243, 4), 1024, 0, stream>>>(src0_d, nullptr, a, nullptr, int(k));
                swift_sorted64<1><<<dim3(16, 4), 1024, 0, stream>>>(nullptr, a, b, nullptr, int(k));
                swift_sorted64<2><<<dim3(1, 4), 1024, 0, stream>>>(nullptr, b, nullptr, dst_d, int(k));
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (ncols > 1024 && k <= 64 && nrows <= 65535) {
        top_k_bitonic_cuda(pool, src0_d, dst_d, (int) ncols, (int) nrows, (int) k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
