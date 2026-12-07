// Small-batch Q6_K matrix-vector product with token-interleaved activations.
//
// mul_mat_vec_q gives every (row, vector) its own dot product, so a batch of M vectors (MTP verification, a few
// decode streams) decodes every weight block M times and issues M separate activation loads per weight int. On
// sm_86 that makes it decode- and load-bound well above DRAM time (Q6_K [10240x2560], 21.5 MB: 25.8 us to stream
// the bytes, mul_mat_vec_q 35 us at M=1 and 73 us at M=4; the tensor-core MMQ is 45 us from M=2 up).
//
// Here the activations are quantized to q8_1 in an interleaved layout, the M vectors' copies of each int side by
// side, so a lane loads its int for all M vectors with one vector load; each weight sub-block is decoded once into
// signed int8x4 words and dotted with all M vectors. Weights are decoded as ((w ^ 0x20) << 2): w - 32 sign-extended
// from 6 bits and scaled by 4 (no per-byte subtraction, which sm_86 emulates); the 1/4 folds into the float scale.
// Same shapes: 27.6 us at M=1, 30.6 us at M=4, 46 us at M=8.
//
// Layout for vector j (< Mp, Mp = 1, 2, 4 or 8), q8_1 block b (32 values), int k (0..7) of the block:
//   yq[(b * 8 + k) * Mp + j]  the 4 quantized values as an int,
//   yd[b * Mp + j]            the block scale (rounded through half, as quantize_q8_1 stores it).
// Vectors j >= nvecs are not written; their (garbage) products are computed but never stored.

#include <cstdlib>

constexpr int MMVQ_IL_MAX_VECS = 8;

static int mmvq_il_padded_vecs(const int nvecs) {
  return nvecs <= 1 ? 1 : nvecs <= 2 ? 2 : nvecs <= 4 ? 4 : 8;
}

// Ints of the interleaved activation buffer: yq then yd.
static int64_t mmvq_il_buffer_ints(const int64_t padded_cols, const int nvecs) {
  return padded_cols / QK8_1 * mmvq_il_padded_vecs(nvecs) * (QI8_1 + 1);
}

// Opt-in: VLLM_GGUF_MMVQ_IL=1 (read once per process; quantization/linear.py
// reads it too and sends Q6_K batches of up to MMVQ_IL_MAX_VECS rows here).
static bool mmvq_il_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("VLLM_GGUF_MMVQ_IL");
    return v && v[0] != '\0' && v[0] != '0';
  }();
  return on;
}

// One thread per value, one warp per q8_1 block; same rounding as quantize_q8_1.
template <typename scalar_t, int Mp>
static __global__ void quantize_q8_1_il(const scalar_t* __restrict__ x, int* __restrict__ yq,
                                        float* __restrict__ yd, const int kx, const int kx_padded) {
  const int ix = blockDim.x * blockIdx.x + threadIdx.x;
  if (ix >= kx_padded) {
    return;  // whole warps: kx_padded is a multiple of 512
  }
  const int iy = blockIdx.y;
  const int ib = ix / QK8_1;
  const int iqs = ix % QK8_1;
  const float xi = ix < kx ? static_cast<float>(x[(size_t)iy * kx + ix]) : 0.0f;
  float amax = fabsf(xi);
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, VLLM_SHFL_XOR_SYNC_WIDTH(amax, mask, 32));
  }
  const float d = amax / 127;
  const int q = amax == 0.0f ? 0 : (int)roundf(xi / d);
  const int b0 = q & 0xff;
  const int b1 = __shfl_down_sync(0xffffffffu, b0, 1);
  const int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
  const int b3 = __shfl_down_sync(0xffffffffu, b0, 3);
  if (iqs % 4 == 0) {
    yq[((size_t)ib * QI8_1 + iqs / 4) * Mp + iy] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  if (iqs == 0) {
    yd[(size_t)ib * Mp + iy] = __half2float(__float2half(d));
  }
}

template <int M> struct MmvqIlInts;
template <> struct MmvqIlInts<1> {
  static __device__ __forceinline__ void load(const int* p, int* o) { o[0] = p[0]; }
};
template <> struct MmvqIlInts<2> {
  static __device__ __forceinline__ void load(const int* p, int* o) {
    const int2 v = *(const int2*)p;
    o[0] = v.x; o[1] = v.y;
  }
};
template <> struct MmvqIlInts<4> {
  static __device__ __forceinline__ void load(const int* p, int* o) {
    const int4 v = *(const int4*)p;
    o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
  }
};
template <> struct MmvqIlInts<8> {
  static __device__ __forceinline__ void load(const int* p, int* o) {
    MmvqIlInts<4>::load(p, o);
    MmvqIlInts<4>::load(p + 4, o + 4);
  }
};
template <int M> struct MmvqIlFloats;
template <> struct MmvqIlFloats<1> {
  static __device__ __forceinline__ void load(const float* p, float* o) { o[0] = p[0]; }
};
template <> struct MmvqIlFloats<2> {
  static __device__ __forceinline__ void load(const float* p, float* o) {
    const float2 v = *(const float2*)p;
    o[0] = v.x; o[1] = v.y;
  }
};
template <> struct MmvqIlFloats<4> {
  static __device__ __forceinline__ void load(const float* p, float* o) {
    const float4 v = *(const float4*)p;
    o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
  }
};
template <> struct MmvqIlFloats<8> {
  static __device__ __forceinline__ void load(const float* p, float* o) {
    MmvqIlFloats<4>::load(p, o);
    MmvqIlFloats<4>::load(p + 4, o + 4);
  }
};

// A warp computes `rows` rows; its 32 lanes cover one q6_K block per iteration (lane = vec_dot_q6_K_q8_1's iqs).
template <typename scalar_t, int rows, int nwarps, int M>
static __global__ void __launch_bounds__(WARP_SIZE* nwarps)
    mul_mat_vec_q6_K_il(const void* __restrict__ vx, const int* __restrict__ yq, const float* __restrict__ yd,
                        scalar_t* __restrict__ dst, const int ncols, const int nrows, const int nvecs) {
  const int row0 = (blockIdx.x * nwarps + threadIdx.y) * rows;
  if (row0 >= nrows) {
    return;
  }
  const int iqs = threadIdx.x;
  const int bpr = ncols / QK_K;
  const block_q6_K* x = (const block_q6_K*)vx + (size_t)row0 * bpr;
  const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
  const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
  const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
  const int qh_int = (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4);
  const int uq = iqs % QI8_1;
  float acc[rows][M];
#pragma unroll
  for (int r = 0; r < rows; ++r)
#pragma unroll
    for (int j = 0; j < M; ++j) acc[r][j] = 0.0f;
#pragma unroll 2
  for (int i = 0; i < bpr; ++i) {
    int w0[rows], w1[rows];
    float f0[rows], f1[rows];
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      // Rows past nrows re-read the last row; their results are not stored.
      const block_q6_K* b = x + (size_t)min(r, nrows - 1 - row0) * bpr + i;
      const int vl = get_int_from_uint8(b->ql, iqs);
      const int vh = get_int_from_uint8(b->qh, qh_int) >> vh_shift;
      w0[r] = (((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030)) ^ 0x20202020) << 2;
      w1[r] = ((((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030)) ^ 0x20202020) << 2;
      const float d = __half2float(b->d) * 0.25f;
      f0[r] = d * b->scales[scale_offset];
      f1[r] = d * b->scales[scale_offset + 4];
    }
    const int b0 = i * (QK_K / QK8_1) + bq8_offset;
    int u0[M], u1[M];
    float d0[M], d1[M];
    MmvqIlInts<M>::load(yq + ((size_t)b0 * QI8_1 + uq) * M, u0);
    MmvqIlInts<M>::load(yq + ((size_t)(b0 + 2) * QI8_1 + uq) * M, u1);
    MmvqIlFloats<M>::load(yd + (size_t)b0 * M, d0);
    MmvqIlFloats<M>::load(yd + (size_t)(b0 + 2) * M, d1);
#pragma unroll
    for (int j = 0; j < M; ++j)
#pragma unroll
      for (int r = 0; r < rows; ++r)
        acc[r][j] += d0[j] * f0[r] * (float)__dp4a(w0[r], u0[j], 0) +
                     d1[j] * f1[r] * (float)__dp4a(w1[r], u1[j], 0);
  }
#pragma unroll
  for (int r = 0; r < rows; ++r)
#pragma unroll
    for (int j = 0; j < M; ++j)
#pragma unroll
      for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) acc[r][j] += VLLM_SHFL_XOR_SYNC(acc[r][j], mask);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      if (row0 + r < nrows) {
#pragma unroll
        for (int j = 0; j < M; ++j)
          if (j < nvecs) dst[(size_t)j * nrows + row0 + r] = acc[r][j];
      }
    }
  }
}

template <typename scalar_t, int Mp>
static void mul_mat_vec_q6_K_il_launch(const scalar_t* x, const void* vw, int* yq, scalar_t* dst, const int ncols,
                                       const int nrows, const int nvecs, cudaStream_t stream) {
  const int kx_padded = (ncols + 512 - 1) / 512 * 512;
  float* yd = (float*)(yq + (size_t)kx_padded / QK8_1 * QI8_1 * Mp);
  const dim3 qblocks((kx_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE, nvecs, 1);
  quantize_q8_1_il<scalar_t, Mp><<<qblocks, CUDA_QUANTIZE_BLOCK_SIZE, 0, stream>>>(x, yq, yd, ncols, kx_padded);
  // RTX 3090: one row per warp up to 4 vectors, two at 8 (more reuse of each activation load).
  constexpr int rows = Mp == 8 ? 2 : 1;
  constexpr int nwarps = 4;
  const int nblocks = (nrows + rows * nwarps - 1) / (rows * nwarps);
  mul_mat_vec_q6_K_il<scalar_t, rows, nwarps, Mp>
      <<<nblocks, dim3(WARP_SIZE, nwarps, 1), 0, stream>>>(vw, yq, yd, dst, ncols, nrows, nvecs);
}

// x: [nvecs, ncols] activations; yq: mmvq_il_buffer_ints(padded, nvecs) ints of scratch; dst: [nvecs, nrows].
template <typename scalar_t>
static void mul_mat_vec_q6_K_il_cuda(const scalar_t* x, const void* vw, int* yq, scalar_t* dst, const int ncols,
                                     const int nrows, const int nvecs, cudaStream_t stream) {
  switch (mmvq_il_padded_vecs(nvecs)) {
    case 1:
      mul_mat_vec_q6_K_il_launch<scalar_t, 1>(x, vw, yq, dst, ncols, nrows, nvecs, stream);
      break;
    case 2:
      mul_mat_vec_q6_K_il_launch<scalar_t, 2>(x, vw, yq, dst, ncols, nrows, nvecs, stream);
      break;
    case 4:
      mul_mat_vec_q6_K_il_launch<scalar_t, 4>(x, vw, yq, dst, ncols, nrows, nvecs, stream);
      break;
    default:
      mul_mat_vec_q6_K_il_launch<scalar_t, 8>(x, vw, yq, dst, ncols, nrows, nvecs, stream);
  }
}
