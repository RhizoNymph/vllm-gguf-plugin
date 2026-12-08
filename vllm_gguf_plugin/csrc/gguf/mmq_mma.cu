// Launcher for the vendored llama.cpp MMA (tensor-core) MMQ kernels.
//
// Why this exists: the plugin's own mmq.cuh was copied from llama.cpp b2899 and
// is DP4A-only with a 4-token-deep output tile, so it re-reads the whole weight
// matrix M/4 times and pins at ~5.7 TFLOP/s regardless of batch size. Upstream
// has since rewritten MMQ around int8 tensor-core MMA with a tile up to 128
// tokens wide. This routes prefill-shaped GEMMs at that kernel instead.
//
// Handles the 2-D case (ggml_mul_mat_a8) and, through llama.cpp's mul_mat_id
// machinery (the ids_dst/expert_bounds arguments of mul_mat_q, fed by our own
// routing kernel in the layout of llamacpp/mmid.cu), stacked-expert MoE GEMMs
// (ggml_moe_mma).

#include "llamacpp/common.cuh"
#include "llamacpp/mmq.cuh"
#include "llamacpp/quantize.cuh"

#include "mmq_mma.h"
#include "moe_mma_case.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <climits>
#include <cmath>

namespace gguf_mma {

namespace {

// ggml type ids the plugin can route here. Mirrors the DECL_MMQ_CASE template
// instances actually compiled in template-instances/ -- adding a type means
// adding an instance file, or the link fails rather than silently degrading.
constexpr ggml_type kSupported[] = {
    GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
};

// The MoE kernels serve these on top of kSupported. Mirrors the
// DECL_MMQ_MOE_CASE instances in moe_mma_instances/ (the dense path has no
// i-quant instances; its callers only send MMQ_QUANT_TYPES).
constexpr ggml_type kSupportedMoeOnly[] = {
    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
    GGML_TYPE_IQ3_S,   GGML_TYPE_IQ1_S,  GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
    GGML_TYPE_NVFP4,
};

template <typename dst_t>
__global__ void convert_from_f32(const float * __restrict__ src,
                                 dst_t * __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = (dst_t) src[i];
    }
}

// out[t, h] = sum_k w[t, k] * y[t * top_k + k, h], four h per thread.
template <typename dst_t>
__global__ void weighted_sum_f32(const float * __restrict__ y,
                                 const float * __restrict__ w,
                                 dst_t * __restrict__ out, const int top_k,
                                 const int64_t H) {
    const int64_t t = blockIdx.x;
    const int64_t h = ((int64_t) blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (h >= H) {
        return;
    }
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const float wk = w[t * top_k + k];
        const float4 v = *((const float4 *) (y + (t * top_k + k) * H + h));
        acc.x += wk * v.x;
        acc.y += wk * v.y;
        acc.z += wk * v.z;
        acc.w += wk * v.w;
    }
    dst_t * o = out + t * H + h;
    o[0] = (dst_t) acc.x;
    o[1] = (dst_t) acc.y;
    o[2] = (dst_t) acc.z;
    o[3] = (dst_t) acc.w;
}

// Routing: one block per expert lists, in route order, the routes (token *
// top_k + slot) whose id is that expert, at its slice of ids_dst, and writes
// the slice's start to expert_bounds. Same output as llama.cpp's mm_ids_helper
// (mmid.cu), which runs one warp per expert and keeps a per-token shared-memory
// list: at 8192 tokens that took 0.37 ms on a 3090, this takes ~0.05 ms and has
// no token limit. Deterministic: the order within a slice is route order.
constexpr int kRouteBlock = 256;
constexpr int kRoutePerThread = 8;

__global__ void __launch_bounds__(kRouteBlock)
route_by_expert(const int32_t * __restrict__ ids, int32_t * __restrict__ ids_dst,
                int32_t * __restrict__ expert_bounds, const int routes) {
    using Reduce = cub::BlockReduce<int, kRouteBlock>;
    using Scan = cub::BlockScan<int, kRouteBlock>;
    __shared__ union {
        typename Reduce::TempStorage reduce;
        typename Scan::TempStorage scan;
    } tmp;
    __shared__ int slice_start;

    const int expert = blockIdx.x;

    // Pass 1: routes of lower experts precede this expert's slice.
    int below = 0;
    for (int r = threadIdx.x; r < routes; r += kRouteBlock) {
        below += ids[r] < expert;
    }
    below = Reduce(tmp.reduce).Sum(below);
    if (threadIdx.x == 0) {
        slice_start = below;
    }
    __syncthreads();
    const int start = slice_start;

    // Pass 2: each thread owns kRoutePerThread consecutive routes of a tile;
    // an exclusive scan of the match counts gives every match its position.
    int written = 0;
    for (int base = 0; base < routes; base += kRouteBlock * kRoutePerThread) {
        const int r0 = base + threadIdx.x * kRoutePerThread;
        bool match[kRoutePerThread];
        int count = 0;
#pragma unroll
        for (int i = 0; i < kRoutePerThread; ++i) {
            match[i] = r0 + i < routes && ids[r0 + i] == expert;
            count += match[i];
        }
        int offset = 0;
        int tile_total = 0;
        Scan(tmp.scan).ExclusiveSum(count, offset, tile_total);
        int pos = start + written + offset;
#pragma unroll
        for (int i = 0; i < kRoutePerThread; ++i) {
            if (match[i]) {
                ids_dst[pos++] = r0 + i;
            }
        }
        written += tile_total;
        __syncthreads();  // tmp.scan is reused by the next tile
    }

    if (threadIdx.x == 0) {
        expert_bounds[expert] = start;
        if (expert == (int) gridDim.x - 1) {
            expert_bounds[gridDim.x] = start + written;
        }
    }
}

// launch_mul_mat_q takes ggml_backend_cuda_context& and, with stream-k on,
// really does use ctx.pool() for the fixup scratch (see the single-slot pool in
// mmq_mma_shim.cu). Heap-allocated and intentionally never freed:
// ~ggml_backend_cuda_context is declared in common.cuh but defined in
// ggml-cuda.cu, which we do not vendor, so calling it would not link.
ggml_backend_cuda_context & cuda_ctx() {
    static ggml_backend_cuda_context * const ctx =
        new ggml_backend_cuda_context(ggml_cuda_get_device());
    return *ctx;
}

dim3 grid_for(int64_t n, int block) {
    return dim3((unsigned) ((n + block - 1) / block), 1, 1);
}

// The switch mirrors llama.cpp's ggml_cuda_mul_mat_q_switch_type, restricted to
// the instantiated types. `ctx` is never dereferenced: use_stream_k is false, and
// launch_mul_mat_q only touches ctx.pool() inside the stream-k branch.
void dispatch_type(ggml_backend_cuda_context & ctx, const mmq_args & args,
                   cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_Q4_0: mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, args, stream); break;
        case GGML_TYPE_Q4_1: mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, args, stream); break;
        case GGML_TYPE_Q5_0: mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, args, stream); break;
        case GGML_TYPE_Q5_1: mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, args, stream); break;
        case GGML_TYPE_Q8_0: mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream); break;
        case GGML_TYPE_Q2_K: mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, args, stream); break;
        case GGML_TYPE_Q3_K: mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, args, stream); break;
        case GGML_TYPE_Q4_K: mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream); break;
        case GGML_TYPE_Q5_K: mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream); break;
        case GGML_TYPE_Q6_K: mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream); break;
        default: GGML_ABORT("unsupported ggml type for MMA MMQ: %d", (int) args.type_x);
    }
}

void dispatch_type_moe(ggml_backend_cuda_context & ctx, const mmq_args & args,
                       int mmq_x_target, cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_Q4_0: mul_mat_q_moe_case<GGML_TYPE_Q4_0>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_Q4_1: mul_mat_q_moe_case<GGML_TYPE_Q4_1>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_Q5_0: mul_mat_q_moe_case<GGML_TYPE_Q5_0>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_Q5_1: mul_mat_q_moe_case<GGML_TYPE_Q5_1>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_Q8_0: mul_mat_q_moe_case<GGML_TYPE_Q8_0>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_Q2_K: mul_mat_q_moe_case<GGML_TYPE_Q2_K>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_Q3_K: mul_mat_q_moe_case<GGML_TYPE_Q3_K>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_Q4_K: mul_mat_q_moe_case<GGML_TYPE_Q4_K>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_Q5_K: mul_mat_q_moe_case<GGML_TYPE_Q5_K>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_Q6_K: mul_mat_q_moe_case<GGML_TYPE_Q6_K>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_IQ2_XXS: mul_mat_q_moe_case<GGML_TYPE_IQ2_XXS>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_IQ2_XS: mul_mat_q_moe_case<GGML_TYPE_IQ2_XS>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_IQ2_S: mul_mat_q_moe_case<GGML_TYPE_IQ2_S>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_IQ3_XXS: mul_mat_q_moe_case<GGML_TYPE_IQ3_XXS>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_IQ3_S: mul_mat_q_moe_case<GGML_TYPE_IQ3_S>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_IQ1_S: mul_mat_q_moe_case<GGML_TYPE_IQ1_S>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_IQ4_NL: mul_mat_q_moe_case<GGML_TYPE_IQ4_NL>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_IQ4_XS: mul_mat_q_moe_case<GGML_TYPE_IQ4_XS>(ctx, args, mmq_x_target, stream); break;
        case GGML_TYPE_NVFP4: mul_mat_q_moe_case<GGML_TYPE_NVFP4>(ctx, args, mmq_x_target, stream); break;
        default: GGML_ABORT("unsupported ggml type for MMA MMQ: %d", (int) args.type_x);
    }
}

}  // namespace

bool supported(int ggml_type_id, int device) {
    const int cc = ggml_cuda_info().devices[device].cc;
    // The whole point is the MMA path; without it the vendored kernel falls back
    // to its own DP4A variant, which is no better than what the plugin already
    // has and is not worth the extra buffers.
    if (!turing_mma_available(cc)) {
        return false;
    }
    for (ggml_type t : kSupported) {
        if ((int) t == ggml_type_id) {
            return true;
        }
    }
    return false;
}

bool supported_moe(int ggml_type_id, int device) {
    if (supported(ggml_type_id, device)) {
        return true;
    }
    if (!turing_mma_available(ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    for (ggml_type t : kSupportedMoeOnly) {
        if ((int) t == ggml_type_id) {
            return true;
        }
    }
    return false;
}

size_t quantized_activation_bytes(int64_t M, int64_t K, int device) {
    const int cc = ggml_cuda_info().devices[device].cc;
    const int64_t k_padded = GGML_PAD(K, MATRIX_ROW_PADDING);
    // Same expression as ggml_cuda_mul_mat_q. The trailing term is slack the
    // kernel may write past the last full tile.
    return (size_t) (M * k_padded) * sizeof(block_q8_1) / QK8_1 +
           (size_t) get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);
}

void launch(const void * w, int ggml_type_id, const void * x, DType dtype,
            float * y_f32, void * q8, int64_t M, int64_t N, int64_t K,
            cudaStream_t stream) {
    const ggml_type type = (ggml_type) ggml_type_id;
    const int64_t k_padded = GGML_PAD(K, MATRIX_ROW_PADDING);

    // Reads bf16/fp16 activations directly (mmq_mma_quantize.cu) rather than
    // going through an M*K fp32 staging buffer.
    quantize_activations(x, dtype, q8, ggml_type_id, M, K, stream);

    // Rows of the weight are ggml blocks, so the row stride is in blocks.
    const int64_t stride_row_x = K / ggml_blck_size(type);
    const int64_t stride_col_y = M * k_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));

    const mmq_args args = {
        (const char *) w, type, (const int *) q8, /*ids_dst=*/nullptr,
        /*expert_bounds=*/nullptr, y_f32,
        /*ncols_x=*/K, /*nrows_x=*/N, /*ncols_dst=*/M,
        /*stride_row_x=*/stride_row_x, /*ncols_y=*/M, /*nrows_dst=*/N,
        /*nchannels_x=*/1, /*nchannels_y=*/1,
        /*stride_channel_x=*/N * stride_row_x, /*stride_channel_y=*/stride_col_y,
        /*stride_channel_dst=*/M * N,
        /*nsamples_x=*/1, /*nsamples_y=*/1,
        /*stride_sample_x=*/N * stride_row_x, /*stride_sample_y=*/stride_col_y,
        /*stride_sample_dst=*/M * N,
        // Matches llama.cpp's own condition. Without stream-k the plain tiling
        // path collapses as M grows -- measured 60.5 TFLOP/s at M=128 falling to
        // 5.1 at M=2048, i.e. slower than the DP4A kernel it replaces. It is not
        // an optional tuning knob on this hardware.
        /*use_stream_k=*/turing_mma_available(
            ggml_cuda_info().devices[ggml_cuda_get_device()].cc),
        /*ncols_max=*/M};

    dispatch_type(cuda_ctx(), args, stream);
    CUDA_CHECK(cudaGetLastError());
}

int moe_default_mmq_x(int64_t routes, int64_t n_experts) {
    // Tile width that covers a typical busy expert in one tile: the mean
    // columns per expert plus four standard deviations of a Poisson count, plus
    // a little. Narrower wastes tiles on the busy experts, wider wastes MMA work
    // on padding. Measured on Qwen4-35B-A3B (256 experts, top-8), the best
    // width was 8-16 at 2 routes/expert, 32 at 8, 64 at 32 and 128 from 128 up;
    // this lands on or next to each (see notes/gguf-moe-mma.md).
    const double mean = (double) routes / (double) std::max<int64_t>(n_experts, 1);
    const double target = mean + 4.0 * std::sqrt(mean) + 4.0;
    return (int) std::min(std::max(target, 8.0), 128.0);
}

void moe_route(const int32_t * topk_ids, int32_t * ids_dst, int32_t * expert_bounds,
               int n_experts, int64_t routes, cudaStream_t stream) {
    GGML_ASSERT(routes < INT_MAX);
    if (n_experts == 0) {
        return;
    }
    route_by_expert<<<n_experts, kRouteBlock, 0, stream>>>(topk_ids, ids_dst, expert_bounds,
                                                           (int) routes);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// The vendored kernel computes dst and activation offsets in 32-bit ints.
void check_int32_extent(int64_t routes, int64_t N, int64_t K) {
    const int64_t k_padded = GGML_PAD(K, MATRIX_ROW_PADDING);
    GGML_ASSERT(routes * N < INT_MAX && "MoE MMA: routes * rows exceeds int32");
    GGML_ASSERT(routes * k_padded / QK8_1 * (int64_t) sizeof(block_q8_1) / (int64_t) sizeof(int) < INT_MAX &&
                "MoE MMA: quantized activations exceed int32 indexing");
}

void launch_moe_q8(const void * w, ggml_type type, const void * q8, const int32_t * ids_dst,
                   const int32_t * expert_bounds, float * y_f32, int64_t n_experts,
                   int64_t routes, int64_t tokens, int64_t N, int64_t K, int mmq_x,
                   cudaStream_t stream) {
    if (mmq_x <= 0) {
        mmq_x = moe_default_mmq_x(routes, n_experts);
    }
    const int64_t stride_row_x = K / ggml_blck_size(type);
    const int64_t stride_channel_x = N * stride_row_x;

    // Same arguments ggml_cuda_mul_mat_q builds for the ids case (ne02 = experts,
    // ne_get_rows = routes, ne12 = tokens). With ids the kernel ignores the y/dst
    // channel strides: it offsets y by expert_bounds and scatters dst rows by
    // ids_dst.
    const mmq_args args = {
        (const char *) w, type, (const int *) q8, ids_dst, expert_bounds, y_f32,
        /*ncols_x=*/K, /*nrows_x=*/N, /*ncols_dst=*/routes,
        /*stride_row_x=*/stride_row_x, /*ncols_y=*/routes, /*nrows_dst=*/N,
        /*nchannels_x=*/n_experts, /*nchannels_y=*/n_experts,
        /*stride_channel_x=*/stride_channel_x, /*stride_channel_y=*/0,
        /*stride_channel_dst=*/0,
        /*nsamples_x=*/1, /*nsamples_y=*/1,
        /*stride_sample_x=*/n_experts * stride_channel_x, /*stride_sample_y=*/0,
        /*stride_sample_dst=*/0,
        /*use_stream_k=*/turing_mma_available(
            ggml_cuda_info().devices[ggml_cuda_get_device()].cc),
        /*ncols_max=*/tokens};

    dispatch_type_moe(cuda_ctx(), args, mmq_x, stream);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void launch_moe(const void * w, int ggml_type_id, const void * x, DType dtype,
                int64_t x_row_stride, int x_div, const int32_t * ids_dst,
                const int32_t * expert_bounds, float * y_f32, void * q8,
                int64_t n_experts, int64_t routes, int64_t tokens, int64_t N,
                int64_t K, int mmq_x, cudaStream_t stream) {
    check_int32_extent(routes, N, K);
    // Compact, expert-sorted q8_1 activations: column j is route ids_dst[j].
    quantize_activations_gather(x, dtype, x_row_stride, ids_dst, x_div, q8,
                                ggml_type_id, routes, K, stream);
    launch_moe_q8(w, (ggml_type) ggml_type_id, q8, ids_dst, expert_bounds, y_f32,
                  n_experts, routes, tokens, N, K, mmq_x, stream);
}

void launch_moe_silu_and_mul(const void * w, int ggml_type_id, const float * gate_up,
                             int64_t gate_up_row_stride, const int32_t * ids_dst,
                             const int32_t * expert_bounds, float * y_f32, void * q8,
                             int64_t n_experts, int64_t routes, int64_t tokens,
                             int64_t N, int64_t K, int mmq_x, cudaStream_t stream) {
    check_int32_extent(routes, N, K);
    quantize_silu_and_mul_gather(gate_up, gate_up_row_stride, ids_dst, q8, ggml_type_id,
                                 routes, K, stream);
    launch_moe_q8(w, (ggml_type) ggml_type_id, q8, ids_dst, expert_bounds, y_f32,
                  n_experts, routes, tokens, N, K, mmq_x, stream);
}

void moe_weighted_sum(const float * y, const float * weights, void * out,
                      DType dst_dtype, int64_t tokens, int64_t top_k, int64_t H,
                      cudaStream_t stream) {
    GGML_ASSERT(H % 4 == 0);
    constexpr int block = 128;
    const dim3 grid((unsigned) tokens, (unsigned) ((H / 4 + block - 1) / block), 1);
    switch (dst_dtype) {
        case DType::F32:
            weighted_sum_f32<<<grid, block, 0, stream>>>(y, weights, (float *) out,
                                                         (int) top_k, H);
            break;
        case DType::F16:
            weighted_sum_f32<<<grid, block, 0, stream>>>(y, weights, (__half *) out,
                                                         (int) top_k, H);
            break;
        case DType::BF16:
            weighted_sum_f32<<<grid, block, 0, stream>>>(y, weights,
                                                         (__nv_bfloat16 *) out,
                                                         (int) top_k, H);
            break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void from_f32(const float * src, void * dst, DType dst_dtype, int64_t n,
              cudaStream_t stream) {
    constexpr int block = 256;
    switch (dst_dtype) {
        case DType::F32:
            CUDA_CHECK(cudaMemcpyAsync(dst, src, n * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            break;
        case DType::F16:
            convert_from_f32<<<grid_for(n, block), block, 0, stream>>>(
                src, (__half *) dst, n);
            break;
        case DType::BF16:
            convert_from_f32<<<grid_for(n, block), block, 0, stream>>>(
                src, (__nv_bfloat16 *) dst, n);
            break;
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace gguf_mma
