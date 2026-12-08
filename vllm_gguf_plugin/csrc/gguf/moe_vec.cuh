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
  // Padded token slots carry expert id -1 (vLLM's MoE padding mask): their
  // rows are written as zeros instead of reading W[-1].
  if (expert < 0) {
    if (threadIdx.x == 0) {
#pragma unroll
      for (int r = 0; r < rows; ++r) {
        if (rows == 1 || row0 + r < nrows) {
          dst[blockIdx.z * nrows + row0 + r] = 0;
        }
      }
    }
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

// ---------------------------------------------------------------------------------------------------------------
// Grouped MoE vec for the i-quants (IQ2_S, IQ3_XXS, IQ4_NL).
//
// moe_vec_q gives every (route, row) pair its own dot product, so a decode batch whose tokens share experts (MTP
// verification: consecutive tokens of one sequence share about a third of their routes) decodes the same quant
// blocks once per route, and on sm_86 these kernels are bound by the decode work (grid lookups, sign handling),
// not by DRAM. Here a block owns one (row group, distinct expert): the first route slot of an expert finds the
// other routes to it in-kernel (warp ballots over topk_ids, so the launch stays CUDA-graph safe) and each later
// slot exits; every weight sub-block is decoded once into registers and dotted with each routed activation row.
// The decoders also replace __vsub4/__vcmpeq4 sign handling (emulated on sm_86) with a carry-free integer form,
// and IQ4_NL looks its 16-entry table up with __byte_perm instead of byte loads.
//
// Lanes split into H groups; group g handles rows g, g + H, ... of the warp's rows, so short rows (IQ4_NL: 640
// columns = 20 blocks of 32) still keep every lane busy. Sums run in a different order than moe_vec_q (results
// differ by float rounding, not bit-identical).

// Negates the int8 lanes of `g` selected by the low 4 bits of `s`. Grid bytes are positive, so ~v + 1 never
// carries out of its byte and a plain 32-bit add does the per-byte subtraction.
static __device__ __forceinline__ int moe_vec_apply_signs4(const uint32_t g, const uint32_t s) {
  const uint32_t b = ((s & 0xf) * 0x00204081u) & 0x01010101u;
  return (int)((g ^ (b * 0xffu)) + b);
}

// Same for a 0x00 / 0xff byte mask `m` (ksigns64 halves).
static __device__ __forceinline__ int moe_vec_apply_mask4(const uint32_t g, const uint32_t m) {
  return (int)((g ^ m) + (m & 0x01010101u));
}

// kvalues_iq4nl lookup of the 8 nibbles of `q4` (llama.cpp's get_int_from_table_16): .x low nibbles, .y high.
static __device__ __forceinline__ int2 moe_vec_iq4nl_lookup(const uint32_t q4) {
  constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
  uint32_t tmp[2];
  const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
  for (uint32_t i = 0; i < 2; ++i) {
    const uint32_t shift = 16 * i;
    const uint32_t lo = __byte_perm(t0, t1, q4 >> shift);
    const uint32_t hi = __byte_perm(t2, t3, q4 >> shift);
    tmp[i] = __byte_perm(lo, hi, sel >> shift);
  }
  return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// A thread's share of one quant block (tpb threads per block): load() decodes it, dot() takes one activation
// block (the q8_1 blocks aligned with the quant block).
struct MoeVecDecIQ2S {
  using block_t = block_iq2_s;
  static constexpr int qk = QK_K, tpb = 8;
  int w[8];
  float s1, s2;
  __device__ __forceinline__ void load(const block_t* b, const int t) {
    const uint16_t* qs16 = (const uint16_t*)(b->qs + 4 * t);
    const uint16_t* sg16 = (const uint16_t*)(b->qs + QK_K / 8 + 4 * t);
    const uint32_t qs4 = qs16[0] | ((uint32_t)qs16[1] << 16);
    const uint32_t sg4 = sg16[0] | ((uint32_t)sg16[1] << 16);
    const int qh = b->qh[t];
    const int sc = b->scales[t];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint64_t g = iq2s_grid[((qs4 >> (8 * l)) & 0xff) | ((qh << (8 - 2 * l)) & 0x300)];
      const uint32_t sgb = (sg4 >> (8 * l)) & 0xff;
      w[2 * l + 0] = moe_vec_apply_signs4((uint32_t)g, sgb);
      w[2 * l + 1] = moe_vec_apply_signs4((uint32_t)(g >> 32), sgb >> 4);
    }
    const float d = __half2float(b->d) * 0.25f;
    s1 = d * (0.5f + (sc & 0xf));
    s2 = d * (0.5f + (sc >> 4));
  }
  __device__ __forceinline__ float dot(const block_q8_1* yb, const int t) const {
    const block_q8_1* y = yb + t;
    const int* q = (const int*)y->qs;
    int a = 0, c = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) a = __dp4a(w[k], q[k], a);
#pragma unroll
    for (int k = 4; k < 8; ++k) c = __dp4a(w[k], q[k], c);
    return __low2float(y->ds) * (s1 * a + s2 * c);
  }
};

struct MoeVecDecIQ3XXS {
  using block_t = block_iq3_xxs;
  static constexpr int qk = QK_K, tpb = 8;
  int w[8];
  float s;
  __device__ __forceinline__ void load(const block_t* b, const int t) {
    const uint16_t* q3 = (const uint16_t*)(b->qs + 8 * t);
    const uint16_t* gas = (const uint16_t*)(b->qs + QK_K / 4) + 2 * t;
    uint32_t aux32 = gas[0] | ((uint32_t)gas[1] << 16);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t qq = q3[l];
      const uint64_t sg = ksigns64[aux32 & 127];
      w[2 * l + 0] = moe_vec_apply_mask4(iq3xxs_grid[qq & 0xff], (uint32_t)sg);
      w[2 * l + 1] = moe_vec_apply_mask4(iq3xxs_grid[qq >> 8], (uint32_t)(sg >> 32));
      aux32 >>= 7;
    }
    s = __half2float(b->d) * (0.5f + aux32) * 0.5f;
  }
  __device__ __forceinline__ float dot(const block_q8_1* yb, const int t) const {
    const block_q8_1* y = yb + t;
    const int* q = (const int*)y->qs;
    int a = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) a = __dp4a(w[k], q[k], a);
    return __low2float(y->ds) * s * a;
  }
};

struct MoeVecDecIQ4NL {
  using block_t = block_iq4_nl;
  static constexpr int qk = QK4_NL, tpb = 2;
  int w[4];
  float d;
  __device__ __forceinline__ void load(const block_t* b, const int t) {
    const uint16_t* q4 = (const uint16_t*)b->qs + 4 * t;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
      const int2 v = moe_vec_iq4nl_lookup(q4[2 * l] | ((uint32_t)q4[2 * l + 1] << 16));
      w[2 * l + 0] = v.x;
      w[2 * l + 1] = v.y;
    }
    d = __half2float(b->d);
  }
  __device__ __forceinline__ float dot(const block_q8_1* yb, const int t) const {
    const int* q = (const int*)yb->qs + 2 * t;
    int a = 0;
    a = __dp4a(w[0], q[0], a);
    a = __dp4a(w[2], q[1], a);
    a = __dp4a(w[1], q[4], a);
    a = __dp4a(w[3], q[5], a);
    return __low2float(yb->ds) * d * a;
  }
};

// Routes one block takes at a time; more routes to one expert (prefill-sized batches) run in further rounds.
constexpr int MOE_VEC_GROUP_MAXM = 8;

// One warp's `rows` rows of `x` (one expert) against the `m` <= M activation rows of the routes in `list`.
template <typename scalar_t, typename Dec, int rows, int H, int M>
static __device__ __forceinline__ void moe_vec_grouped_rows(
    const typename Dec::block_t* __restrict__ x, const void* __restrict__ vy, scalar_t* __restrict__ dst,
    const int* list, const int m, const int topk, const int bpr, const int nrows, const int row0,
    const int token_stride) {
  constexpr int glanes = WARP_SIZE / H;
  constexpr int bslots = glanes / Dec::tpb;
  constexpr int rpg = rows / H;
  static_assert(rows % H == 0 && glanes % Dec::tpb == 0, "bad grouped moe_vec layout");
  const int lane = threadIdx.x;
  const int grp = lane / glanes;
  const int t = lane % Dec::tpb;
  const int bslot = (lane % glanes) / Dec::tpb;
  const block_q8_1* yrow[M];
#pragma unroll
  for (int j = 0; j < M; ++j)
    yrow[j] = (const block_q8_1*)(((const int*)vy) + (size_t)(j < m ? list[j] / topk : 0) * token_stride);
  float acc[rpg][M];
#pragma unroll
  for (int r = 0; r < rpg; ++r)
#pragma unroll
    for (int j = 0; j < M; ++j) acc[r][j] = 0.0f;
  for (int i = bslot; i < bpr; i += bslots) {
    Dec dec[rpg];
#pragma unroll
    for (int r = 0; r < rpg; ++r)
      dec[r].load(&x[(size_t)min(row0 + grp + r * H, nrows - 1) * bpr + i], t);
#pragma unroll
    for (int j = 0; j < M; ++j) {
      if (j < m) {
        const block_q8_1* yb = yrow[j] + i * (Dec::qk / QK8_1);
#pragma unroll
        for (int r = 0; r < rpg; ++r) acc[r][j] += dec[r].dot(yb, t);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < rpg; ++r)
#pragma unroll
    for (int j = 0; j < M; ++j)
#pragma unroll
      for (int mask = glanes / 2; mask > 0; mask >>= 1) acc[r][j] += VLLM_SHFL_XOR_SYNC(acc[r][j], mask);
  if (lane % glanes == 0) {
#pragma unroll
    for (int r = 0; r < rpg; ++r) {
      const int row = row0 + grp + r * H;
      if (row < nrows) {
#pragma unroll
        for (int j = 0; j < M; ++j)
          if (j < m) dst[(size_t)list[j] * nrows + row] = acc[r][j];
      }
    }
  }
}

// Grid (row groups, 1, tokens * top_k); block (WARP_SIZE, nwarps). Routes r = token * top_k + k; output row r.
template <typename scalar_t, typename Dec, int rows, int nwarps, int H>
static __global__ void __launch_bounds__(WARP_SIZE* nwarps)
    moe_vec_grouped(const void* __restrict__ vx, const void* __restrict__ vy, scalar_t* __restrict__ dst,
                    const int* __restrict__ topk_ids, const int topk, const int ncols, const int nrows,
                    const int token_stride, const int nroutes) {
  __shared__ int s_list[MOE_VEC_GROUP_MAXM];
  __shared__ int s_count, s_next, s_skip;
  const int z = blockIdx.z;
  const int expert = topk_ids[z];
  const int lane = threadIdx.x;
  if (threadIdx.y == 0) {
    // The first route slot of an expert owns it.
    bool skip = false;
    for (int base = 0; base < z && !skip; base += WARP_SIZE) {
      const int k = base + lane;
      skip = __ballot_sync(0xffffffffu, k < z && topk_ids[k] == expert) != 0;
    }
    if (lane == 0) s_skip = skip;
  }
  __syncthreads();
  if (s_skip) return;

  const int row0 = (blockIdx.x * nwarps + threadIdx.y) * rows;
  const int bpr = ncols / Dec::qk;
  const typename Dec::block_t* x = ((const typename Dec::block_t*)vx) + (size_t)expert * nrows * bpr;
  for (int start = z; start < nroutes;) {
    if (threadIdx.y == 0) {
      // Collect the next (up to MAXM) routes to this expert at or after `start`.
      int count = 0, next = nroutes;
      for (int base = start; base < nroutes; base += WARP_SIZE) {
        const int k = base + lane;
        const unsigned hits = __ballot_sync(0xffffffffu, k < nroutes && topk_ids[k] == expert);
        const int nh = __popc(hits);
        const int take = min(nh, MOE_VEC_GROUP_MAXM - count);
        const int rank = __popc(hits & ((1u << lane) - 1));
        if (((hits >> lane) & 1u) && rank < take) s_list[count + rank] = k;
        count += take;
        if (take < nh) {
          // The first route not taken starts the next round.
          unsigned rest = hits;
          for (int q = 0; q < take; ++q) rest &= rest - 1;
          next = base + __ffs(rest) - 1;
          break;
        }
      }
      if (lane == 0) {
        s_count = count;
        s_next = next;
      }
    }
    __syncthreads();
    const int m = s_count;
    if (row0 < nrows) {
      if (m == 1)
        moe_vec_grouped_rows<scalar_t, Dec, rows, H, 1>(x, vy, dst, s_list, 1, topk, bpr, nrows, row0, token_stride);
      else if (m == 2)
        moe_vec_grouped_rows<scalar_t, Dec, rows, H, 2>(x, vy, dst, s_list, 2, topk, bpr, nrows, row0, token_stride);
      else if (m <= 4)
        moe_vec_grouped_rows<scalar_t, Dec, rows, H, 4>(x, vy, dst, s_list, m, topk, bpr, nrows, row0, token_stride);
      else
        moe_vec_grouped_rows<scalar_t, Dec, rows, H, MOE_VEC_GROUP_MAXM>(x, vy, dst, s_list, m, topk, bpr, nrows,
                                                                         row0, token_stride);
    }
    start = s_next;
    __syncthreads();  // s_list is rewritten next round
  }
}

// Grouped path on unless VLLM_GGUF_MOE_VEC_GROUPED=0 (read once per process).
static bool moe_vec_grouped_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("VLLM_GGUF_MOE_VEC_GROUPED");
    return !(v && v[0] == '0');
  }();
  return on;
}

template <typename scalar_t, typename Dec, int rows, int nwarps, int H>
static void moe_vec_grouped_launch(const void* vx, const void* vy, scalar_t* dst, const int* topk_ids,
                                   const int top_k, const int tokens, const int ncols, const int nrows,
                                   const int token_stride, cudaStream_t stream) {
  constexpr int rows_per_block = rows * nwarps;
  const dim3 block_nums((nrows + rows_per_block - 1) / rows_per_block, 1, tokens * top_k);
  const dim3 block_dims(WARP_SIZE, nwarps, 1);
  moe_vec_grouped<scalar_t, Dec, rows, nwarps, H><<<block_nums, block_dims, 0, stream>>>(
      vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride, tokens * top_k);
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
  if (moe_vec_grouped_enabled()) {
    moe_vec_grouped_launch<scalar_t, MoeVecDecIQ2S, 4, 4, 2>(vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows,
                                                              token_stride, stream);
    return;
  }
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
  if (moe_vec_grouped_enabled()) {
    moe_vec_grouped_launch<scalar_t, MoeVecDecIQ3XXS, 4, 4, 2>(vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows,
                                                              token_stride, stream);
    return;
  }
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
  if (moe_vec_grouped_enabled()) {
    moe_vec_grouped_launch<scalar_t, MoeVecDecIQ4NL, 4, 4, 4>(vx, vy, dst, topk_ids, top_k, tokens, ncols, nrows,
                                                              token_stride, stream);
    return;
  }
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

// NVFP4 experts: one lane per 16-value sub-block (8 bytes of E2M1 codes, one
// UE4M3 scale), with the (row, block, sub-block) tasks of `rows` rows laid out
// over the warp's lanes so every iteration is full; the generic moe_vec_q puts
// two lanes on a 64-value block and runs a partial last iteration on rows of
// 36 (Inkling 2 Mini gate_up) or 18 (down) blocks. The E2M1 table lives in
// immediates and the scale decode is built from bits. Same products and the
// same q8_1 activations as vec_dot_nvfp4_q8_1, summed in another order.
// RTX 3090, Inkling 2 Mini layer 8 (CUDA graph replay, us per call, top-8 of
// 128, generic / this): gate_up [2304x2304] n1 34.8 / 31.6, n8 255 / 240;
// down [2304x1152] n1 24.9 / 21.1, n8 170 / 132.
static __device__ __forceinline__ float nvfp4_ue4m3_half_bits(const uint32_t x) {
  // == nvfp4_ue4m3_to_fp32_half: 0x00 and 0x7F -> 0, 0xFF -> 240, bit 7 ignored.
  const uint32_t e = (x >> 3) & 0xF, m = x & 7;
  const float v = e ? __uint_as_float(((e + 119) << 23) | (m << 20)) : (float)m * 0x1p-10f;
  return x == 0x7F ? 0.0f : v;
}

// 8 four-bit E2M1 codes -> 2 * value as int8: .x at the low nibbles, .y at the
// high ones (get_int2_from_table_16 with kvalues_mxfp4 as immediates).
static __device__ __forceinline__ int2 nvfp4_e2m1x8(const uint32_t q4) {
  constexpr uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
  const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
  uint32_t tmp[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t sh = 16 * i;
    const uint32_t lo = __byte_perm(t0, t1, q4 >> sh);
    const uint32_t hi = __byte_perm(t2, t3, q4 >> sh);
    tmp[i] = __byte_perm(lo, hi, sel >> sh);
  }
  return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

template <typename scalar_t, int rows, int nwarps>
static __global__ void __launch_bounds__(32 * nwarps)
    moe_vec_nvfp4(const void* __restrict__ vx, const void* __restrict__ vy,
                  scalar_t* __restrict__ dst, const int* __restrict__ topk_ids,
                  const int topk, const int ncols, const int nrows,
                  const int token_stride) {
  const int row0 = (blockIdx.x * nwarps + threadIdx.y) * rows;
  if (row0 >= nrows) {
    return;
  }
  const int z = blockIdx.z;
  const int expert = topk_ids[z];
  const int lane = threadIdx.x;
  const int nr = min(rows, nrows - row0);
  if (expert < 0) {  // padded slot: zero rows, never read W[-1]
    if (lane < nr) {
      dst[(size_t)z * nrows + row0 + lane] = scalar_t(0.0f);
    }
    return;
  }
  const int token = z / topk;
  const int bpr = ncols / QK_NVFP4;
  const int tpr = bpr * (QK_NVFP4 / QK_NVFP4_SUB);
  const int ntasks = nr * tpr;
  const char* xbase = (const char*)vx +
                      ((size_t)expert * nrows + row0) * bpr * sizeof(block_nvfp4);
  const block_q8_1* y =
      (const block_q8_1*)((const int*)vy + (size_t)token * token_stride);
  float acc[rows];
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    acc[r] = 0.0f;
  }
  for (int t = lane; t < ntasks; t += WARP_SIZE) {
    const int r = t / tpr;
    const int rem = t - r * tpr;
    const int blk = rem >> 2, sub = rem & 3;
    const char* b = xbase + ((size_t)r * bpr + blk) * sizeof(block_nvfp4);
    const uint32_t q0 = *(const uint32_t*)(b + 4 + 8 * sub);
    const uint32_t q1 = *(const uint32_t*)(b + 8 + 8 * sub);
    const uint32_t dcode = (uint32_t)(uint8_t)b[sub];
    const int2 v0 = nvfp4_e2m1x8(q0), v1 = nvfp4_e2m1x8(q1);
    const int sb = blk * 4 + sub;  // 16-value sub-block index along the row
    const block_q8_1* yb = y + (sb >> 1);
    const int* yq = (const int*)yb->qs + ((sb & 1) << 2);
    int sumi = __dp4a(v0.x, yq[0], 0);
    sumi = __dp4a(v1.x, yq[1], sumi);
    sumi = __dp4a(v0.y, yq[2], sumi);
    sumi = __dp4a(v1.y, yq[3], sumi);
    const float v = nvfp4_ue4m3_half_bits(dcode) * __low2float(yb->ds) * (float)sumi;
#pragma unroll
    for (int rr = 0; rr < rows; ++rr) {
      acc[rr] += (rr == r) ? v : 0.0f;
    }
  }
#pragma unroll
  for (int r = 0; r < rows; ++r) {
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      acc[r] += VLLM_SHFL_XOR_SYNC(acc[r], mask);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      if (r < nr) {
        dst[(size_t)z * nrows + row0 + r] = scalar_t(acc[r]);
      }
    }
  }
}

template <typename scalar_t>
static void moe_vec_nvfp4_q8_1_cuda(const void* vx, const void* vy,
                                    scalar_t* dst, const int* topk_ids,
                                    const int top_k, const int tokens,
                                    const int ncols, const int nrows,
                                    const int token_stride,
                                    cudaStream_t stream) {
  // Rows per warp: 2 when two rows' sub-blocks fill whole warp iterations
  // (Inkling gate_up: 144 sub-blocks per row), else 4 (down: 72).
  constexpr int nwarps = 4;
  const int tpr = ncols / QK_NVFP4_SUB;
  const int rows = (2 * tpr) % WARP_SIZE == 0 ? 2 : 4;
  const dim3 block_nums((nrows + rows * nwarps - 1) / (rows * nwarps), 1,
                        tokens * top_k);
  const dim3 block_dims(WARP_SIZE, nwarps, 1);
  if (rows == 2) {
    moe_vec_nvfp4<scalar_t, 2, nwarps><<<block_nums, block_dims, 0, stream>>>(
        vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
  } else {
    moe_vec_nvfp4<scalar_t, 4, nwarps><<<block_nums, block_dims, 0, stream>>>(
        vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride);
  }
}
