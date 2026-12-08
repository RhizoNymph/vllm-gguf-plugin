#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/util/Exception.h>

#include "../cuda_compat.h"
#include "../dispatch_utils.h"

#include "ggml-common.h"
#include "vecdotq.cuh"
#include "dequantize.cuh"
#include "mmvq.cuh"
#include "mmvq_il.cuh"
#include "mmq.cuh"
#include "moe.cuh"
#include "moe_vec.cuh"
#include "mmq_mma.h"

#include <torch/headeronly/util/Exception.h>

#include <algorithm>
#include <cstdlib>

using torch::headeronly::ScalarType;
using torch::stable::Tensor;
using torch::stable::accelerator::DeviceGuard;

static inline cudaStream_t get_current_cuda_stream(int32_t device_index) {
  void* raw_stream = nullptr;
  TORCH_ERROR_CODE_CHECK(
      aoti_torch_get_current_cuda_stream(device_index, &raw_stream));
  return static_cast<cudaStream_t>(raw_stream);
}

// Q8 gemv
template <typename scalar_t>
static __global__ void quantize_q8_1(const scalar_t* __restrict__ x,
                                     void* __restrict__ vy, const int kx,
                                     const int kx_padded) {
  const auto ix = blockDim.x * blockIdx.x + threadIdx.x;
  if (ix >= kx_padded) {
    return;
  }
  const auto iy = blockDim.y * blockIdx.y + threadIdx.y;
  const int i_padded = iy * kx_padded + ix;

  block_q8_1* y = (block_q8_1*)vy;

  const int ib = i_padded / QK8_1;   // block index
  const int iqs = i_padded % QK8_1;  // quant index

  const float xi = ix < kx ? static_cast<float>(x[iy * kx + ix]) : 0.0f;
  float amax = fabsf(xi);
  float sum = xi;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, VLLM_SHFL_XOR_SYNC_WIDTH(amax, mask, 32));
    sum += VLLM_SHFL_XOR_SYNC_WIDTH(sum, mask, 32);
  }

  const float d = amax / 127;
  const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

  y[ib].qs[iqs] = q;

  if (iqs > 0) {
    return;
  }

  y[ib].ds.x = __float2half(d);
  y[ib].ds.y = __float2half(sum);
}

template <typename scalar_t>
static void quantize_row_q8_1_cuda(const scalar_t* x, void* vy, const int kx,
                                   const int ky, cudaStream_t stream) {
  const int64_t kx_padded = (kx + 512 - 1) / 512 * 512;
  const int block_num_x =
      (kx_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
  constexpr int MAX_BLOCK_SIZE = 65535;
  for (int off = 0; off < ky; off += MAX_BLOCK_SIZE) {
    const int num_blocks_y = std::min(ky, off + MAX_BLOCK_SIZE) - off;
    const dim3 num_blocks(block_num_x, num_blocks_y, 1);
    const dim3 block_size(CUDA_DEQUANTIZE_BLOCK_SIZE, 1, 1);
    quantize_q8_1<<<num_blocks, block_size, 0, stream>>>(
        &x[off * kx], (int32_t*)vy + off * (kx_padded / 32 * 9), kx, kx_padded);
  }
}

// Elements per ggml block for the types ggml_get_to_cuda handles, 0 otherwise.
// The K-quant and i-quant dequantize kernels each write QK_K outputs per CUDA
// block (IQ4_NL included), the legacy ones a qk-element block.
static int64_t ggml_block_elems(int64_t type) {
  switch (type) {
    case 2:
    case 3:
    case 6:
    case 7:
    case 8:
      return 32;
    case 10:
    case 11:
    case 12:
    case 13:
    case 14:
    case 16:
    case 17:
    case 18:
    case 19:
    case 20:
    case 21:
    case 22:
    case 23:
    case 29:
      return 256;
    default:
      return 0;
  }
}

Tensor ggml_dequantize(Tensor W,  // quant weight
                       int64_t type, int64_t m, int64_t n,
                       std::optional<ScalarType> dtype) {
  const int32_t device_idx = W.get_device_index();
  const DeviceGuard device_guard(device_idx);
  const auto dtype_ = dtype.value_or(ScalarType::Half);
  // Each dequantize kernel writes every element of the ggml blocks it covers,
  // so the output is fully written as long as it is a whole number of blocks.
  const int64_t block = ggml_block_elems(type);
  STD_TORCH_CHECK(block > 0, "ggml_dequantize: unsupported quant type");
  STD_TORCH_CHECK((m * n) % block == 0,
                  "ggml_dequantize: size is not a whole number of ggml blocks");
  Tensor DW = torch::stable::new_empty(W, {m, n}, dtype_);
  cudaStream_t stream = get_current_cuda_stream(device_idx);

  VLLM_DISPATCH_FLOATING_TYPES(DW.scalar_type(), "ggml_dequantize", [&] {
    auto to_cuda = ggml_get_to_cuda<scalar_t>(type);
    to_cuda((void*)W.data_ptr(), (scalar_t*)DW.data_ptr(), m * n, stream);
  });

  return DW;
}

Tensor ggml_mul_mat_vec_a8(Tensor W,  // quant weight
                           Tensor X,  // input
                           int64_t type, int64_t row) {
  int64_t col = X.sizes()[1];
  int64_t vecs = X.sizes()[0];
  const int64_t padded = (col + 512 - 1) / 512 * 512;
  const int32_t device_idx = X.get_device_index();
  const DeviceGuard device_guard(device_idx);
  cudaStream_t stream = get_current_cuda_stream(device_idx);
  if (type == 14 && vecs >= 1 && vecs <= MMVQ_IL_MAX_VECS && mmvq_il_enabled()) {
    // Q6_K small batches: token-interleaved activations, weights decoded once
    // for all vectors (mmvq_il.cuh). Every output is written.
    Tensor Y = torch::stable::new_empty(W, {vecs, row}, X.scalar_type());
    Tensor scratch = torch::stable::new_empty(
        W, {mmvq_il_buffer_ints(padded, (int)vecs)}, ScalarType::Int);
    VLLM_DISPATCH_FLOATING_TYPES(X.scalar_type(), "ggml_mul_mat_vec_a8_il", [&] {
      mul_mat_vec_q6_K_il_cuda<scalar_t>(
          (scalar_t*)X.data_ptr(), (void*)W.data_ptr(), (int*)scratch.data_ptr(),
          (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
    });
    return Y;
  }
  // mul_mat_vec_q's grid covers every (vec, row) and each writes its dot product.
  Tensor Y = torch::stable::new_empty(W, {vecs, row}, X.scalar_type());
  Tensor quant_X =
      torch::stable::new_empty(W, {vecs, padded / 32 * 9}, ScalarType::Int);
  VLLM_DISPATCH_FLOATING_TYPES(X.scalar_type(), "ggml_mul_mat_vec_a8", [&] {
    quantize_row_q8_1_cuda<scalar_t>(
        (scalar_t*)X.data_ptr(), (void*)quant_X.data_ptr(), col, vecs, stream);
    switch (type) {
      case 2:
        mul_mat_vec_q4_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 3:
        mul_mat_vec_q4_1_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 6:
        mul_mat_vec_q5_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 7:
        mul_mat_vec_q5_1_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 8:
        mul_mat_vec_q8_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 10:
        mul_mat_vec_q2_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 11:
        mul_mat_vec_q3_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 12:
        mul_mat_vec_q4_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 13:
        mul_mat_vec_q5_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 14:
        mul_mat_vec_q6_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 16:
        mul_mat_vec_iq2_xxs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 17:
        mul_mat_vec_iq2_xs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 18:
        mul_mat_vec_iq3_xxs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 19:
        mul_mat_vec_iq1_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 20:
        mul_mat_vec_iq4_nl_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 21:
        mul_mat_vec_iq3_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 22:
        mul_mat_vec_iq2_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 23:
        mul_mat_vec_iq4_xs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 29:
        mul_mat_vec_iq1_m_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      case 40:  // NVFP4
        mul_mat_vec_nvfp4_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, vecs, stream);
        break;
      default:
        STD_TORCH_CHECK(false, "ggml_mul_mat_vec_a8: unsupported ggml type ",
                        type);
    }
  });
  return Y;
}

// Opt-in routing to the vendored llama.cpp MMA (tensor-core) MMQ kernels.
// Off by default: the legacy DP4A kernels below are what every existing
// deployment runs, and the MMA path currently needs fp32 staging buffers.
static bool mma_mmq_enabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("VLLM_GGUF_MMA_MMQ");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
  }();
  return enabled;
}

Tensor ggml_mul_mat_a8(Tensor W,  // quant weight
                       Tensor X,  // input
                       int64_t type, int64_t row) {
  int64_t col = X.sizes()[1];
  int64_t padded = (col + 512 - 1) / 512 * 512;
  int64_t batch = X.sizes()[0];
  const int32_t device_idx = X.get_device_index();
  const DeviceGuard device_guard(device_idx);
  // Both paths write every element: the MMA path converts a fully written fp32
  // result, and the DP4A mul_mat_q grid tiles all rows x columns, writing every
  // in-bounds element.
  Tensor Y = torch::stable::new_empty(W, {batch, row}, X.scalar_type());
  cudaStream_t stream = get_current_cuda_stream(device_idx);

  // The MMA kernels walk K in steps of MMQ_ITER_K (256) values, so a row that
  // is not a whole number of steps reads into the next row and, for the last
  // row, past the tensor: llama.cpp pads its allocations for that, ours are
  // not (e.g. a 640-wide shared-expert down projection), so those stay on the
  // DP4A kernels.
  if (mma_mmq_enabled() && col % 256 == 0 &&
      gguf_mma::supported(static_cast<int>(type), device_idx)) {
    // The vendored kernels are fp32 in / fp32 out, so activations and results
    // stage through float buffers. That is the current cost of this path;
    // templating upstream's quantize and write-back on the element type would
    // remove both.
    gguf_mma::DType dt;
    switch (X.scalar_type()) {
      case ScalarType::Half:
        dt = gguf_mma::DType::F16;
        break;
      case ScalarType::BFloat16:
        dt = gguf_mma::DType::BF16;
        break;
      default:
        dt = gguf_mma::DType::F32;
        break;
    }
    Tensor y_f32 = torch::stable::new_empty(W, {batch, row}, ScalarType::Float);
    const int64_t q8_bytes = static_cast<int64_t>(
        gguf_mma::quantized_activation_bytes(batch, col, device_idx));
    Tensor q8 = torch::stable::new_empty(W, {q8_bytes}, ScalarType::Byte);

    gguf_mma::launch(W.data_ptr(), static_cast<int>(type), X.data_ptr(), dt,
                     (float*)y_f32.data_ptr(), q8.data_ptr(), batch, row, col,
                     stream);
    gguf_mma::from_f32((const float*)y_f32.data_ptr(), Y.data_ptr(), dt,
                       batch * row, stream);
    return Y;
  }

  Tensor quant_X =
      torch::stable::new_empty(W, {batch, padded / 32 * 9}, ScalarType::Int);
  VLLM_DISPATCH_FLOATING_TYPES(X.scalar_type(), "ggml_mul_mat_a8", [&] {
    quantize_row_q8_1_cuda((scalar_t*)X.data_ptr(), (void*)quant_X.data_ptr(),
                           col, batch, stream);

    switch (type) {
      case 2:
        ggml_mul_mat_q4_0_q8_1_cuda(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, batch, padded, row, stream);
        break;
      case 3:
        ggml_mul_mat_q4_1_q8_1_cuda(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, batch, padded, row, stream);
        break;
      case 6:
        ggml_mul_mat_q5_0_q8_1_cuda(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, batch, padded, row, stream);
        break;
      case 7:
        ggml_mul_mat_q5_1_q8_1_cuda(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, batch, padded, row, stream);
        break;
      case 8:
        ggml_mul_mat_q8_0_q8_1_cuda(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, batch, padded, row, stream);
        break;
      case 10:
        ggml_mul_mat_q2_K_q8_1_cuda(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, batch, padded, row, stream);
        break;
      case 11:
        ggml_mul_mat_q3_K_q8_1_cuda(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, batch, padded, row, stream);
        break;
      case 12:
        ggml_mul_mat_q4_K_q8_1_cuda(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, batch, padded, row, stream);
        break;
      case 13:
        ggml_mul_mat_q5_K_q8_1_cuda(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, batch, padded, row, stream);
        break;
      case 14:
        ggml_mul_mat_q6_K_q8_1_cuda(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), col, row, batch, padded, row, stream);
        break;
      default:
        STD_TORCH_CHECK(false, "unsupported ggml quant type");
    }
  });
  return Y;
}

Tensor ggml_moe_a8(Tensor X,  // input
                   Tensor W,  // expert weights
                   Tensor sorted_token_ids, Tensor expert_ids,
                   Tensor num_tokens_post_padded, int64_t type, int64_t row,
                   int64_t top_k, int64_t tokens) {
  int64_t col = X.sizes()[1];
  int64_t padded = (col + 512 - 1) / 512 * 512;
  const int32_t device_idx = X.get_device_index();
  const DeviceGuard device_guard(device_idx);
  // Every (token, slot) appears once in sorted_token_ids and its output row is
  // written by the tile of its expert -- except that moe_q skips experts above
  // 255, so stacks with more experts keep the zero fill.
  Tensor Y = W.sizes()[0] <= 256
                 ? torch::stable::new_empty(W, {tokens * top_k, row},
                                            X.scalar_type())
                 : torch::stable::new_zeros(W, {tokens * top_k, row},
                                            X.scalar_type());
  cudaStream_t stream = get_current_cuda_stream(device_idx);
  Tensor quant_X =
      torch::stable::new_empty(W, {tokens, padded / 32 * 9}, ScalarType::Int);
  VLLM_DISPATCH_FLOATING_TYPES(X.scalar_type(), "ggml_moe_a8", [&] {
    quantize_row_q8_1_cuda((scalar_t*)X.data_ptr(), (void*)quant_X.data_ptr(),
                           col, tokens, stream);
    switch (type) {
      case 2:
        ggml_moe_q4_0_q8_1_cuda(
            (void*)quant_X.data_ptr(), (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(), W.stride(0), col, row,
            tokens, padded, row, top_k, sorted_token_ids.sizes()[0], stream);
        break;
      case 3:
        ggml_moe_q4_1_q8_1_cuda(
            (void*)quant_X.data_ptr(), (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(), W.stride(0), col, row,
            tokens, padded, row, top_k, sorted_token_ids.sizes()[0], stream);
        break;
      case 6:
        ggml_moe_q5_0_q8_1_cuda(
            (void*)quant_X.data_ptr(), (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(), W.stride(0), col, row,
            tokens, padded, row, top_k, sorted_token_ids.sizes()[0], stream);
        break;
      case 7:
        ggml_moe_q5_1_q8_1_cuda(
            (void*)quant_X.data_ptr(), (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(), W.stride(0), col, row,
            tokens, padded, row, top_k, sorted_token_ids.sizes()[0], stream);
        break;
      case 8:
        ggml_moe_q8_0_q8_1_cuda(
            (void*)quant_X.data_ptr(), (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(), W.stride(0), col, row,
            tokens, padded, row, top_k, sorted_token_ids.sizes()[0], stream);
        break;
      case 10:
        ggml_moe_q2_K_q8_1_cuda(
            (void*)quant_X.data_ptr(), (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(), W.stride(0), col, row,
            tokens, padded, row, top_k, sorted_token_ids.sizes()[0], stream);
        break;
      case 11:
        ggml_moe_q3_K_q8_1_cuda(
            (void*)quant_X.data_ptr(), (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(), W.stride(0), col, row,
            tokens, padded, row, top_k, sorted_token_ids.sizes()[0], stream);
        break;
      case 12:
        ggml_moe_q4_K_q8_1_cuda(
            (void*)quant_X.data_ptr(), (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(), W.stride(0), col, row,
            tokens, padded, row, top_k, sorted_token_ids.sizes()[0], stream);
        break;
      case 13:
        ggml_moe_q5_K_q8_1_cuda(
            (void*)quant_X.data_ptr(), (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(), W.stride(0), col, row,
            tokens, padded, row, top_k, sorted_token_ids.sizes()[0], stream);
        break;
      case 14:
        ggml_moe_q6_K_q8_1_cuda(
            (void*)quant_X.data_ptr(), (void*)W.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)sorted_token_ids.data_ptr(),
            (int*)expert_ids.data_ptr(),
            (int*)num_tokens_post_padded.data_ptr(), W.stride(0), col, row,
            tokens, padded, row, top_k, sorted_token_ids.sizes()[0], stream);
        break;
      default:
        STD_TORCH_CHECK(false, "unsupported ggml quant type");
    }
  });
  return Y;
}

Tensor ggml_moe_a8_vec(Tensor X,  // input
                       Tensor W,  // expert weights
                       Tensor topk_ids, int64_t top_k, int64_t type,
                       int64_t row, int64_t tokens) {
  int64_t col = X.sizes()[1];
  const int64_t padded = (col + 512 - 1) / 512 * 512;
  const int32_t device_idx = X.get_device_index();
  const DeviceGuard device_guard(device_idx);
  // moe_vec_q's grid covers every (route, row) and each writes its dot product.
  Tensor Y =
      torch::stable::new_empty(W, {tokens * top_k, row}, X.scalar_type());
  cudaStream_t stream = get_current_cuda_stream(device_idx);
  Tensor quant_X =
      torch::stable::new_empty(W, {tokens, padded / 32 * 9}, ScalarType::Int);
  VLLM_DISPATCH_FLOATING_TYPES(X.scalar_type(), "ggml_moe_vec_a8", [&] {
    quantize_row_q8_1_cuda<scalar_t>((scalar_t*)X.data_ptr(),
                                     (void*)quant_X.data_ptr(), col, tokens,
                                     stream);
    switch (type) {
      case 2:
        moe_vec_q4_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 3:
        moe_vec_q4_1_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 6:
        moe_vec_q5_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 7:
        moe_vec_q5_1_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 8:
        moe_vec_q8_0_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 10:
        moe_vec_q2_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 11:
        moe_vec_q3_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 12:
        moe_vec_q4_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 13:
        moe_vec_q5_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 14:
        moe_vec_q6_K_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 16:
        moe_vec_iq2_xxs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 17:
        moe_vec_iq2_xs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 18:
        moe_vec_iq3_xxs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 19:
        moe_vec_iq1_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 20:
        moe_vec_iq4_nl_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 21:
        moe_vec_iq3_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 22:
        moe_vec_iq2_s_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 23:
        moe_vec_iq4_xs_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 29:
        moe_vec_iq1_m_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      case 40:  // NVFP4
        moe_vec_nvfp4_q8_1_cuda<scalar_t>(
            (void*)W.data_ptr(), (void*)quant_X.data_ptr(),
            (scalar_t*)Y.data_ptr(), (int*)topk_ids.data_ptr(), top_k, tokens,
            col, row, quant_X.stride(0), stream);
        break;
      default:
        STD_TORCH_CHECK(false, "ggml_moe_a8_vec: unsupported ggml type ", type);
    }
  });
  return Y;
}

static gguf_mma::DType mma_dtype(ScalarType t) {
  switch (t) {
    case ScalarType::Half:
      return gguf_mma::DType::F16;
    case ScalarType::BFloat16:
      return gguf_mma::DType::BF16;
    case ScalarType::Float:
      return gguf_mma::DType::F32;
    default:
      STD_TORCH_CHECK(false, "ggml MMA MoE: unsupported activation dtype");
  }
}

bool ggml_moe_mma_supported(int64_t type) {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return false;
  }
  return gguf_mma::supported_moe(static_cast<int>(type), device);
}

// topk_ids [tokens, top_k] int32 in [0, num_experts) -> int32
// [tokens * top_k + num_experts + 1]: ids_dst (routes grouped by expert)
// followed by expert_bounds.
Tensor ggml_moe_mma_route(Tensor topk_ids, int64_t num_experts) {
  STD_TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be [tokens, top_k]");
  STD_TORCH_CHECK(topk_ids.scalar_type() == ScalarType::Int,
                  "topk_ids must be int32");
  STD_TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids must be contiguous");
  const int64_t routes = topk_ids.numel();
  const int32_t device_idx = topk_ids.get_device_index();
  const DeviceGuard device_guard(device_idx);
  // Every element is written: each route lands in exactly one expert's slice
  // and every expert writes its lower bound, the last one also the upper.
  Tensor route = torch::stable::new_empty(
      topk_ids, {routes + num_experts + 1}, ScalarType::Int);
  int32_t* base = (int32_t*)route.data_ptr();
  gguf_mma::moe_route((const int32_t*)topk_ids.data_ptr(), base, base + routes,
                      static_cast<int>(num_experts), routes,
                      get_current_cuda_stream(device_idx));
  return route;
}

// Activation applied to X before the GEMM, fused into its quantization.
enum class MoEMMAInput : int64_t {
  kPlain = 0,       // X is the activation (bf16/fp16/fp32)
  kSiluAndMul = 1,  // X is fp32 gate||up [routes, 2K]: silu(gate) * up
};

// Y[routes, N] fp32 = act(X)[route / x_div] @ dequant(W[expert(route)])^T,
// with x_div = top_k when X has one row per token, 1 when it has one per route.
Tensor ggml_moe_mma(Tensor X, Tensor W, Tensor route, int64_t type,
                    int64_t top_k, int64_t mmq_x, int64_t input) {
  STD_TORCH_CHECK(X.dim() == 2 && W.dim() == 3, "ggml_moe_mma: bad ranks");
  STD_TORCH_CHECK(W.is_contiguous(), "expert weights must be contiguous");
  STD_TORCH_CHECK(X.stride(1) == 1, "activations must be row-contiguous");
  STD_TORCH_CHECK(route.scalar_type() == ScalarType::Int, "route must be int32");
  const auto kind = static_cast<MoEMMAInput>(input);
  STD_TORCH_CHECK(kind == MoEMMAInput::kPlain || kind == MoEMMAInput::kSiluAndMul,
                  "ggml_moe_mma: unknown input kind");
  const int64_t n_experts = W.sizes()[0];
  const int64_t N = W.sizes()[1];
  const int64_t K =
      kind == MoEMMAInput::kSiluAndMul ? X.sizes()[1] / 2 : X.sizes()[1];
  const int64_t routes = route.numel() - n_experts - 1;
  STD_TORCH_CHECK(top_k > 0 && routes >= 0 && routes % top_k == 0,
                  "route does not match the expert count");
  const int64_t tokens = routes / top_k;
  int x_div;
  if (X.sizes()[0] == routes) {
    x_div = 1;
  } else {
    STD_TORCH_CHECK(kind == MoEMMAInput::kPlain && X.sizes()[0] == tokens,
                    "X must have one row per token or one per route");
    x_div = static_cast<int>(top_k);
  }
  if (kind == MoEMMAInput::kSiluAndMul) {
    STD_TORCH_CHECK(X.scalar_type() == ScalarType::Float && X.sizes()[1] % 2 == 0,
                    "silu_and_mul input must be fp32 gate||up");
  }
  const int32_t device_idx = X.get_device_index();
  const DeviceGuard device_guard(device_idx);
  STD_TORCH_CHECK(gguf_mma::supported_moe(static_cast<int>(type), device_idx),
                  "ggml_moe_mma: unsupported quant type for the MMA kernels");
  cudaStream_t stream = get_current_cuda_stream(device_idx);
  // Every row is written: each route belongs to exactly one expert slice.
  Tensor Y = torch::stable::new_empty(W, {routes, N}, ScalarType::Float);
  if (routes == 0) {
    return Y;
  }
  const int64_t q8_bytes = static_cast<int64_t>(
      gguf_mma::quantized_activation_bytes(routes, K, device_idx));
  Tensor q8 = torch::stable::new_empty(W, {q8_bytes}, ScalarType::Byte);
  const int32_t* ids_dst = (const int32_t*)route.data_ptr();
  if (kind == MoEMMAInput::kSiluAndMul) {
    gguf_mma::launch_moe_silu_and_mul(
        W.data_ptr(), static_cast<int>(type), (const float*)X.data_ptr(),
        X.stride(0), ids_dst, ids_dst + routes, (float*)Y.data_ptr(),
        q8.data_ptr(), n_experts, routes, tokens, N, K,
        static_cast<int>(mmq_x), stream);
  } else {
    gguf_mma::launch_moe(W.data_ptr(), static_cast<int>(type), X.data_ptr(),
                         mma_dtype(X.scalar_type()), X.stride(0), x_div,
                         ids_dst, ids_dst + routes, (float*)Y.data_ptr(),
                         q8.data_ptr(), n_experts, routes, tokens, N, K,
                         static_cast<int>(mmq_x), stream);
  }
  return Y;
}

// out[t] = sum_k topk_weights[t, k] * Y[t * top_k + k], in `dtype`.
Tensor ggml_moe_weighted_sum(Tensor Y, Tensor topk_weights, ScalarType dtype) {
  STD_TORCH_CHECK(Y.scalar_type() == ScalarType::Float && Y.is_contiguous(),
                  "Y must be contiguous fp32");
  STD_TORCH_CHECK(topk_weights.scalar_type() == ScalarType::Float &&
                      topk_weights.is_contiguous() && topk_weights.dim() == 2,
                  "topk_weights must be contiguous fp32 [tokens, top_k]");
  const int64_t tokens = topk_weights.sizes()[0];
  const int64_t top_k = topk_weights.sizes()[1];
  const int64_t H = Y.sizes()[1];
  STD_TORCH_CHECK(Y.sizes()[0] == tokens * top_k, "Y rows != tokens * top_k");
  STD_TORCH_CHECK(H % 4 == 0, "hidden size must be a multiple of 4");
  const int32_t device_idx = Y.get_device_index();
  const DeviceGuard device_guard(device_idx);
  Tensor out = torch::stable::new_empty(Y, {tokens, H}, dtype);
  if (tokens == 0) {
    return out;
  }
  gguf_mma::moe_weighted_sum((const float*)Y.data_ptr(),
                             (const float*)topk_weights.data_ptr(),
                             out.data_ptr(), mma_dtype(dtype), tokens, top_k, H,
                             get_current_cuda_stream(device_idx));
  return out;
}

int64_t ggml_moe_get_block_size(int64_t type) {
  switch (type) {
    case 2:
      return MOE_X_Q4_0;
    case 3:
      return MOE_X_Q4_1;
    case 6:
      return MOE_X_Q5_0;
    case 7:
      return MOE_X_Q5_1;
    case 8:
      return MOE_X_Q8_0;
    case 10:
      return MOE_X_Q2_K;
    case 11:
      return MOE_X_Q3_K;
    case 12:
      return MOE_X_Q4_K;
    case 13:
      return MOE_X_Q5_K;
    case 14:
      return MOE_X_Q6_K;
    case 16:
    case 17:
    case 18:
    case 19:
    case 20:
    case 21:
    case 22:
    case 23:
    case 29:
      return MOE_X_Q2_K;
  }
  return 0;
}
