// Interface to the vendored llama.cpp MMA (tensor-core) MMQ kernels.
//
// Deliberately free of any ggml type: `llamacpp/ggml-common.h` and the plugin's
// own `ggml-common.h` are different vintages of the same header and define the
// same block structs, so they must never meet in one translation unit. Callers
// see plain integers here; everything ggml stays inside mmq_mma.cu.
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace gguf_mma {

// Element type of the activations/output as seen by the caller.
enum class DType : int { F32 = 0, F16 = 1, BF16 = 2 };

// True when the vendored MMA kernels can serve this ggml type on this device.
// False for types we did not instantiate, or hardware without the MMA path,
// in which case the caller must keep using the legacy DP4A kernels.
bool supported(int ggml_type_id, int device);

// As supported(), for the MoE (expert-id) kernels, which additionally serve the
// i-quants (IQ1_S..IQ4_XS) and NVFP4: their tile loaders are upstream's and the
// q8_1 activation layout they need is the same D4/DS4 the quantizer already writes.
bool supported_moe(int ggml_type_id, int device);

// Bytes of scratch the q8_1 activation buffer needs for this shape.
size_t quantized_activation_bytes(int64_t M, int64_t K, int device);

// Quantize activations of any supported dtype straight to the q8_1 MMQ layout.
// Defined in mmq_mma_quantize.cu; reads `x` in place, so no fp32 staging.
void quantize_activations(const void * x, DType dtype, void * q8, int ggml_type_id,
                          int64_t M, int64_t K, cudaStream_t stream);

// As quantize_activations, but output column j reads source row
// `ids[j] / ids_div` (row stride `row_stride` elements) when `ids` is non-null.
void quantize_activations_gather(const void * x, DType dtype, int64_t row_stride,
                                 const int32_t * ids, int ids_div, void * q8,
                                 int ggml_type_id, int64_t M, int64_t K,
                                 cudaStream_t stream);

// C[M, N] = A[M, K] * dequant(W)[N, K]^T, with A quantized to q8_1 internally.
//
// `w` is the raw ggml-quantized weight, N rows of K values. `x` is the raw
// activation matrix in `dtype`. `y_f32` must be M*N floats and `q8` at least
// quantized_activation_bytes(). All are caller-owned device memory.
//
// The output is still fp32: the vendored kernel's dst type threads through
// mmq_args, mul_mat_q, the write-back function-pointer typedef and the stream-k
// fixup, so templating it would make llamacpp/mmq.cuh non-verbatim. Better
// upstreamed than forked.
void launch(const void * w, int ggml_type_id, const void * x, DType dtype,
            float * y_f32, void * q8, int64_t M, int64_t N, int64_t K,
            cudaStream_t stream);

// Convert the fp32 result to the caller's dtype.
void from_f32(const float * src, void * dst, DType dst_dtype, int64_t n,
              cudaStream_t stream);

// ---- MoE (llama.cpp mul_mat_id through MMQ) ----------------------------------
//
// A "route" is one (token, slot) pair of the router's top-k; route r = token *
// top_k + slot. moe_route turns topk_ids[tokens, top_k] (int32, contiguous) into
// llama.cpp's mm_ids_helper layout: ids_dst[routes] lists routes grouped by
// expert, and expert_bounds[E + 1] delimits each expert's slice of it. Every
// route lands in exactly one expert's slice, so every output row is written.
// Ids must lie in [0, n_experts).

void moe_route(const int32_t * topk_ids, int32_t * ids_dst, int32_t * expert_bounds,
               int n_experts, int64_t routes, cudaStream_t stream);

// As quantize_activations_gather (x_div 1), but the activation is
// silu(gate) * up of an fp32 gate||up row of width 2 * K.
void quantize_silu_and_mul_gather(const float * gate_up, int64_t row_stride,
                                  const int32_t * ids, void * q8, int ggml_type_id,
                                  int64_t M, int64_t K, cudaStream_t stream);

// Y[routes, N] (fp32, row = route) = X[src(route)] * dequant(W[expert(route)])^T
// with W the stacked experts [n_experts, N, K] (ggml blocks, contiguous). The
// activation row for route r is r / x_div: x_div = top_k when X holds one row
// per token (gate/up), 1 when it holds one row per route (down). `q8` must be at
// least quantized_activation_bytes(routes, K). `mmq_x` is the target tile width
// in routes (columns); <= 0 picks moe_default_mmq_x.
void launch_moe(const void * w, int ggml_type_id, const void * x, DType dtype,
                int64_t x_row_stride, int x_div, const int32_t * ids_dst,
                const int32_t * expert_bounds, float * y_f32, void * q8,
                int64_t n_experts, int64_t routes, int64_t tokens, int64_t N,
                int64_t K, int mmq_x, cudaStream_t stream);

// launch_moe with X = silu(gate) * up of the fp32 gate||up rows `gate_up`
// ([routes, 2 * K], one per route), fused into the activation quantization.
void launch_moe_silu_and_mul(const void * w, int ggml_type_id, const float * gate_up,
                             int64_t gate_up_row_stride, const int32_t * ids_dst,
                             const int32_t * expert_bounds, float * y_f32, void * q8,
                             int64_t n_experts, int64_t routes, int64_t tokens,
                             int64_t N, int64_t K, int mmq_x, cudaStream_t stream);

// Default tile width target for `routes` spread over `n_experts`.
int moe_default_mmq_x(int64_t routes, int64_t n_experts);

// out[t, :] = sum_k weights[t, k] * y[t * top_k + k, :], written as dst_dtype.
// `weights` is fp32 [tokens, top_k] contiguous; y is fp32 [tokens * top_k, H].
void moe_weighted_sum(const float * y, const float * weights, void * out,
                      DType dst_dtype, int64_t tokens, int64_t top_k, int64_t H,
                      cudaStream_t stream);

}  // namespace gguf_mma
