// Activation quantization for the MMA MMQ path, templated on the input dtype,
// with an optional row gather (MoE) and sums taken over the quantized values.
//
// Derived from llamacpp/quantize.cu `quantize_mmq_q8_1` (see
// llamacpp/LLAMA_CPP_VERSION.txt). Upstream's version takes `const float *` and
// loads via `float4`, so feeding it bf16/fp16 activations meant staging the
// whole M x K matrix through an fp32 buffer first -- 142 MB for the largest FFN
// at M=2048, which is most of what this path was supposed to save over
// dequantize-then-cuBLAS.
//
// This lives OUTSIDE llamacpp/ deliberately: that directory is verbatim so
// re-vendoring stays a copy rather than a merge. Only the load is changed; the
// q8_1 block layout, the scale/sum reductions and the write-back are upstream's,
// and the layout constants come from the vendored headers rather than being
// duplicated here, so a layout change upstream is a compile error rather than
// silent corruption.
//
// RE-VENDOR CHECKLIST: if `quantize_mmq_q8_1` or `block_q8_1_mmq` changes
// upstream, re-derive this kernel. `mmq_mma.cu` static_asserts what it can, but
// the kernel body itself has to be eyeballed.

#include "llamacpp/common.cuh"
#include "llamacpp/mmq.cuh"
#include "llamacpp/quantize.cuh"

#include "mmq_mma.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace gguf_mma {
namespace {

// Load four consecutive elements as floats. For 16-bit types this is one 8-byte
// vector load, matching the coalescing upstream gets from float4 on fp32.
template <typename src_t>
__device__ __forceinline__ float4 load4(const src_t * p);

template <>
__device__ __forceinline__ float4 load4<float>(const float * p) {
    return *((const float4 *) p);
}

template <>
__device__ __forceinline__ float4 load4<__half>(const __half * p) {
    const __half2 * h2 = (const __half2 *) p;
    const float2 a = __half22float2(h2[0]);
    const float2 b = __half22float2(h2[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

template <>
__device__ __forceinline__ float4 load4<__nv_bfloat16>(const __nv_bfloat16 * p) {
    const __nv_bfloat162 * b2 = (const __nv_bfloat162 *) p;
    const float2 a = __bfloat1622float2(b2[0]);
    const float2 b = __bfloat1622float2(b2[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

// Row loaders: four consecutive activation values of source row `row` starting
// at column i0, as floats.
template <typename src_t>
struct RowLoader {
    const src_t * x;
    int64_t s01;
    __device__ __forceinline__ float4 operator()(int64_t row, int64_t i0) const {
        return load4<src_t>(x + row*s01 + i0);
    }
};

// silu(gate) * up from an fp32 gate||up row (vLLM's silu_and_mul, with the
// gate in the first `width` columns and up in the next `width`).
struct SiluAndMulLoader {
    const float * x;
    int64_t s01;
    int64_t width;
    __device__ __forceinline__ float4 operator()(int64_t row, int64_t i0) const {
        const float4 g = load4<float>(x + row*s01 + i0);
        const float4 u = load4<float>(x + row*s01 + width + i0);
        return make_float4(g.x / (1.0f + expf(-g.x)) * u.x, g.y / (1.0f + expf(-g.y)) * u.y,
                           g.z / (1.0f + expf(-g.z)) * u.z, g.w / (1.0f + expf(-g.w)) * u.w);
    }
};

// Body follows llamacpp/quantize.cu; the operand load, the row lookup and the
// sum (see below) differ. The channel/sample dimensions are dropped. Output
// column j reads source row `ids[j] / ids_div` when `ids` is set (the MoE
// gather: routes grouped by expert, divided by top_k when every route of a
// token shares one activation row), else row j.
template <mmq_q8_1_ds_layout ds_layout, typename loader_t>
__global__ void quantize_mmq_q8_1_typed(
        const loader_t load, const int32_t * __restrict__ ids, const int ids_div,
        void * __restrict__ vy, const int64_t ne00, const int64_t ne0, const int ne1) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t) blockDim.x*blockIdx.y + threadIdx.x)*4;
    if (i0 >= ne0) {
        return;
    }

    const int64_t i01 = ids ? ids[blockIdx.x] / ids_div : blockIdx.x;

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t ib = (i0 / (4*QK8_1))*ne1 + blockIdx.x;
    const int64_t iqs = i0 % (4*QK8_1);

    const float4 xi = i0 < ne00 ? load(i01, i0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);

    // The sum feeds the weight-minimum term of the K-quants with mins (Q4_K,
    // Q5_K, ...): dmin * m * sum(x). Upstream sums the unquantized floats; we
    // sum the quantized values instead, so the min term sees the same
    // activations as the q4*q8 term. With the float sum the activation
    // rounding errors no longer cancel between the two terms (the q4 part is
    // all-positive, the min removes its offset): measured on Qwen4-35B-A3B
    // Q4_K/Q5_K experts this cut the GEMM's relative error from 1.2-1.6% to the
    // 0.56% of the mmvq kernels, which also sum quantized values. Q6_K/Q8_0
    // (layout D4) carry no sum and are unaffected.
    float sum;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int isum = (int) q.x + (int) q.y + (int) q.z + (int) q.w;
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            isum += __shfl_xor_sync(0xFFFFFFFF, isum, offset, WARP_SIZE);
        }
        sum = (float) isum * (amax / 127.0f);
    }

    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 != 0 || iqs >= 96) {
            return;
        }
        y[ib].d2s6[2 + iqs/16] = sum;
        if (iqs % 64 != 0) {
            return;
        }
        y[ib].d2s6[iqs/64] = 1.0f / d_inv;
        return;
    }

    if (iqs % 32 != 0) {
        return;
    }

    const float d = 1.0f / d_inv;
    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        y[ib].ds4[iqs/32] = make_half2(d, sum);
    } else {
        y[ib].d4[iqs/32] = d;
    }
}

template <typename loader_t>
void launch_typed(const loader_t & load, const int32_t * ids, int ids_div,
                  void * vy, ggml_type type_src0, int64_t K, int64_t M,
                  cudaStream_t stream) {
    const int64_t k_padded = GGML_PAD(K, MATRIX_ROW_PADDING);
    GGML_ASSERT(K % 4 == 0);
    GGML_ASSERT(k_padded % (4*QK8_1) == 0);

    const int64_t block_num_y =
        (k_padded + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(M, block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);

    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1_typed<MMQ_Q8_1_DS_LAYOUT_D4>
                <<<num_blocks, block_size, 0, stream>>>(load, ids, ids_div, vy, K, k_padded, M);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1_typed<MMQ_Q8_1_DS_LAYOUT_DS4>
                <<<num_blocks, block_size, 0, stream>>>(load, ids, ids_div, vy, K, k_padded, M);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1_typed<MMQ_Q8_1_DS_LAYOUT_D2S6>
                <<<num_blocks, block_size, 0, stream>>>(load, ids, ids_div, vy, K, k_padded, M);
            break;
        default:
            GGML_ABORT("unsupported q8_1 ds layout");
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void quantize_activations(const void * x, DType dtype, void * q8, int ggml_type_id,
                          int64_t M, int64_t K, cudaStream_t stream) {
    quantize_activations_gather(x, dtype, K, nullptr, 1, q8, ggml_type_id, M, K, stream);
}

void quantize_activations_gather(const void * x, DType dtype, int64_t row_stride,
                                 const int32_t * ids, int ids_div, void * q8,
                                 int ggml_type_id, int64_t M, int64_t K,
                                 cudaStream_t stream) {
    const ggml_type type = (ggml_type) ggml_type_id;
    switch (dtype) {
        case DType::F32:
            launch_typed(RowLoader<float>{(const float *) x, row_stride}, ids, ids_div, q8,
                         type, K, M, stream);
            break;
        case DType::F16:
            launch_typed(RowLoader<__half>{(const __half *) x, row_stride}, ids, ids_div, q8,
                         type, K, M, stream);
            break;
        case DType::BF16:
            launch_typed(RowLoader<__nv_bfloat16>{(const __nv_bfloat16 *) x, row_stride}, ids,
                         ids_div, q8, type, K, M, stream);
            break;
    }
}

void quantize_silu_and_mul_gather(const float * gate_up, int64_t row_stride,
                                  const int32_t * ids, void * q8, int ggml_type_id,
                                  int64_t M, int64_t K, cudaStream_t stream) {
    launch_typed(SiluAndMulLoader{gate_up, row_stride, K}, ids, 1, q8,
                 (ggml_type) ggml_type_id, K, M, stream);
}

}  // namespace gguf_mma
