#include <cstdlib>
#include <type_traits>

// copied and adapted from
// https://github.com/ggerganov/llama.cpp/blob/b2899/ggml-cuda/mmvq.cu
// Each warp computes `rows` consecutive rows of one routed expert (rows = 1 is
// llama.cpp's original one-row-per-warp layout). Several rows per warp give each
// lane independent dot products to keep in flight, and the lanes of a warp read
// the same activation blocks for all of them; that matters for MoE decode, where
// every (token, expert) pair is its own small matrix-vector product (e.g.
// Qwen3.8-Flash-Next's 640-wide IQ4_NL down projections: 20 blocks per row).
template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda, int rows>
static __global__ void moe_vec_q(const void* __restrict__ vx,
                                 const void* __restrict__ vy,
                                 scalar_t* __restrict__ dst,
                                 const int* topk_ids, const int topk,
                                 const int ncols, const int nrows,
                                 const int token_stride) {
  const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * rows;

  const auto token = blockIdx.z / topk;
  const auto expert = (topk_ids)[blockIdx.z];

  if (row0 >= nrows) {
    return;
  }

  const int blocks_per_row = ncols / qk;
  const int blocks_per_warp = vdr * WARP_SIZE / qi;

  // partial sums for each thread
  float tmp[rows];
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    tmp[r] = 0.0f;
  }

  const block_q_t* x = ((const block_q_t*)vx) + expert * nrows * blocks_per_row;
  const block_q8_1* y =
      (const block_q8_1*)(((const int*)vy) + token * token_stride);

  // x block quant index when casting the quants to int
  const int iqs = vdr * (threadIdx.x % (qi / vdr));

  for (auto i = threadIdx.x / (qi / vdr); i < blocks_per_row;
       i += blocks_per_warp) {
    const int iby = i * (qk / QK8_1);  // y block index that aligns with x
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      if (rows == 1 || row0 + r < nrows) {
        tmp[r] += vec_dot_q_cuda(&x[(row0 + r) * blocks_per_row + i], &y[iby], iqs);
      }
    }
  }

  // sum up partial sums and write back results
#pragma unroll
  for (int r = 0; r < rows; ++r) {
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      tmp[r] += VLLM_SHFL_XOR_SYNC(tmp[r], mask);
    }
  }

  if (threadIdx.x == 0) {
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      if (rows == 1 || row0 + r < nrows) {
        dst[blockIdx.z * nrows + row0 + r] = tmp[r];
      }
    }
  }
}

// Rows per warp for moe_vec_q: 4 for the i-quants, 1 (llama.cpp's layout)
// otherwise. Measured on Qwen3.8-Flash-Next's IQ2_S/IQ3_XXS gate_up and IQ4_NL
// down experts (RTX 3090, CUDA graph replay, us per call): 1 token w13 26.1 ->
// 24.2, w2 28.0 -> 26.3; 3 tokens 65.9 -> 55.5 / 71.1 -> 63.7; 12 tokens
// 247 -> 198 / 271 -> 244. The other types were not measured.
// VLLM_GGUF_MOE_VEC_ROWS (1, 2 or 4) overrides it for experiments.
template <typename block_q_t>
static int moe_vec_rows() {
  constexpr bool iquant =
      std::is_same_v<block_q_t, block_iq2_xxs> || std::is_same_v<block_q_t, block_iq2_xs> ||
      std::is_same_v<block_q_t, block_iq2_s> || std::is_same_v<block_q_t, block_iq3_xxs> ||
      std::is_same_v<block_q_t, block_iq3_s> || std::is_same_v<block_q_t, block_iq1_s> ||
      std::is_same_v<block_q_t, block_iq1_m> || std::is_same_v<block_q_t, block_iq4_nl> ||
      std::is_same_v<block_q_t, block_iq4_xs>;
  constexpr int fallback = iquant ? 4 : 1;
  static const int rows = [] {
    const char* v = std::getenv("VLLM_GGUF_MOE_VEC_ROWS");
    const int r = v ? std::atoi(v) : fallback;
    return (r == 1 || r == 2 || r == 4) ? r : fallback;
  }();
  return rows;
}

template <typename scalar_t, int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda>
static void moe_vec_launch(const void* vx, const void* vy, scalar_t* dst,
                           const int* topk_ids, const int top_k,
                           const int tokens, const int ncols, const int nrows,
                           const int token_stride, cudaStream_t stream) {
  const int rows = moe_vec_rows<block_q_t>();
  const int rows_per_block = GGML_CUDA_MMV_Y * rows;
  const dim3 block_nums((nrows + rows_per_block - 1) / rows_per_block, 1,
                        tokens * top_k);
  const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
  switch (rows) {
    case 4:
      moe_vec_q<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 4>
          <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k,
                                                  ncols, nrows, token_stride);
      break;
    case 2:
      moe_vec_q<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 2>
          <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k,
                                                  ncols, nrows, token_stride);
      break;
    default:
      moe_vec_q<scalar_t, qk, qi, block_q_t, vdr, vec_dot_q_cuda, 1>
          <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k,
                                                  ncols, nrows, token_stride);
  }
}

template <typename scalar_t>
static void moe_vec_q4_0_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_q4_1_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK4_0, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_q5_0_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_q5_1_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_q8_0_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_q2_K_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_q3_K_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_q4_K_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_q5_K_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_q6_K_q8_1_cuda(const void* vx, const void* vy,
                                   scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens,
                                   const int ncols, const int nrows,
                                   const int token_stride,
                                   cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_iq2_xxs_q8_1_cuda(const void* vx, const void* vy,
                                      scalar_t* dst, const int* topk_ids,
                                      const int top_k, const int tokens,
                                      const int ncols, const int nrows,
                                      const int token_stride,
                                      cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI2_XXS, block_iq2_xxs, 1, vec_dot_iq2_xxs_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_iq2_xs_q8_1_cuda(const void* vx, const void* vy,
                                     scalar_t* dst, const int* topk_ids,
                                     const int top_k, const int tokens,
                                     const int ncols, const int nrows,
                                     const int token_stride,
                                     cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI2_XS, block_iq2_xs, 1, vec_dot_iq2_xs_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_iq2_s_q8_1_cuda(const void* vx, const void* vy,
                                    scalar_t* dst, const int* topk_ids,
                                    const int top_k, const int tokens,
                                    const int ncols, const int nrows,
                                    const int token_stride,
                                    cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI2_S, block_iq2_s, 1, vec_dot_iq2_s_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_iq3_xxs_q8_1_cuda(const void* vx, const void* vy,
                                      scalar_t* dst, const int* topk_ids,
                                      const int top_k, const int tokens,
                                      const int ncols, const int nrows,
                                      const int token_stride,
                                      cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI3_XXS, block_iq3_xxs, 1, vec_dot_iq3_xxs_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_iq1_s_q8_1_cuda(const void* vx, const void* vy,
                                    scalar_t* dst, const int* topk_ids,
                                    const int top_k, const int tokens,
                                    const int ncols, const int nrows,
                                    const int token_stride,
                                    cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI1_S, block_iq1_s, 1, vec_dot_iq1_s_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_iq1_m_q8_1_cuda(const void* vx, const void* vy,
                                    scalar_t* dst, const int* topk_ids,
                                    const int top_k, const int tokens,
                                    const int ncols, const int nrows,
                                    const int token_stride,
                                    cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI1_M, block_iq1_m, 1, vec_dot_iq1_m_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_iq4_nl_q8_1_cuda(const void* vx, const void* vy,
                                     scalar_t* dst, const int* topk_ids,
                                     const int top_k, const int tokens,
                                     const int ncols, const int nrows,
                                     const int token_stride,
                                     cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK4_NL, QI4_NL, block_iq4_nl, VDR_Q4_0_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_iq4_xs_q8_1_cuda(const void* vx, const void* vy,
                                     scalar_t* dst, const int* topk_ids,
                                     const int top_k, const int tokens,
                                     const int ncols, const int nrows,
                                     const int token_stride,
                                     cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI4_XS, block_iq4_xs, 1, vec_dot_iq4_xs_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}

template <typename scalar_t>
static void moe_vec_iq3_s_q8_1_cuda(const void* vx, const void* vy,
                                    scalar_t* dst, const int* topk_ids,
                                    const int top_k, const int tokens,
                                    const int ncols, const int nrows,
                                    const int token_stride,
                                    cudaStream_t stream) {
  moe_vec_launch<scalar_t, QK_K, QI3_XS, block_iq3_s, 1, vec_dot_iq3_s_q8_1>(
      vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows, token_stride, stream);
}
