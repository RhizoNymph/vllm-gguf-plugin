// mul_mat_q dispatch for MoE (mul_mat_id) with a caller-chosen tile width.
//
// Upstream's mul_mat_q_case picks the tile width mmq_x from args.ncols_max,
// which for MoE is the token count: the most columns any one expert could get.
// With top-k routing over many experts the typical expert gets far fewer
// (tokens * top_k / n_experts), so a 128-wide tile is mostly padding and the
// tensor cores spend most of their time on it -- on Qwen4-35B-A3B (256 experts,
// top-8) at 256 tokens that made the MMA path no faster than the DP4A kernel.
// Correctness does not depend on mmq_x: each expert still gets
// ceil(ncols_max / mmq_x) tiles and empty ones are skipped, so a narrower tile
// only trades padding for more (cheap, mostly empty) tiles.
//
// Lives outside llamacpp/ so that directory stays verbatim; it only calls the
// vendored launch_mul_mat_q. Instantiated per type in moe_mma_instances/ so the
// kernels compile in parallel, like upstream's template-instances.
#pragma once

#include "llamacpp/common.cuh"
#include "llamacpp/mmq.cuh"

namespace gguf_mma {

// Smallest tile width >= mmq_x_target that the device supports (granularity,
// shared memory), capped at the largest one. Host-side mirror of the checks in
// upstream's mul_mat_q_case.
template <ggml_type type>
int moe_pick_mmq_x(int mmq_x_target) {
    const int    id        = ggml_cuda_get_device();
    const int    cc        = ggml_cuda_info().devices[id].cc;
    const size_t smpbo     = ggml_cuda_info().devices[id].smpbo;
    const int    warp_size = ggml_cuda_info().devices[id].warp_size;
    const int    nwarps    = mmq_get_nwarps_host(cc, warp_size);
    const int    mmq_x_max = get_mmq_x_max_host(cc);
    const int    mmq_y     = get_mmq_y_host(cc);

    int best = 0;
    for (int mmq_x = 8; mmq_x <= mmq_x_max; mmq_x += 8) {
        if (mmq_x % mmq_get_granularity_host(mmq_x, cc) != 0 ||
            mmq_get_nbytes_shared<type>(mmq_x, mmq_y, cc, warp_size, nwarps) > smpbo) {
            continue;
        }
        best = mmq_x;
        if (mmq_x >= mmq_x_target) {
            break;
        }
    }
    GGML_ASSERT(best > 0);
    return best;
}

template <ggml_type type>
void mul_mat_q_moe_case(ggml_backend_cuda_context & ctx, const mmq_args & args,
                        int mmq_x_target, cudaStream_t stream) {
    switch (moe_pick_mmq_x<type>(mmq_x_target)) {
        case   8: launch_mul_mat_q<type,   8>(ctx, args, stream); break;
        case  16: launch_mul_mat_q<type,  16>(ctx, args, stream); break;
        case  24: launch_mul_mat_q<type,  24>(ctx, args, stream); break;
        case  32: launch_mul_mat_q<type,  32>(ctx, args, stream); break;
        case  40: launch_mul_mat_q<type,  40>(ctx, args, stream); break;
        case  48: launch_mul_mat_q<type,  48>(ctx, args, stream); break;
        case  56: launch_mul_mat_q<type,  56>(ctx, args, stream); break;
        case  64: launch_mul_mat_q<type,  64>(ctx, args, stream); break;
        case  72: launch_mul_mat_q<type,  72>(ctx, args, stream); break;
        case  80: launch_mul_mat_q<type,  80>(ctx, args, stream); break;
        case  88: launch_mul_mat_q<type,  88>(ctx, args, stream); break;
        case  96: launch_mul_mat_q<type,  96>(ctx, args, stream); break;
        case 104: launch_mul_mat_q<type, 104>(ctx, args, stream); break;
        case 112: launch_mul_mat_q<type, 112>(ctx, args, stream); break;
        case 120: launch_mul_mat_q<type, 120>(ctx, args, stream); break;
        case 128: launch_mul_mat_q<type, 128>(ctx, args, stream); break;
        default: GGML_ABORT("unexpected mmq_x");
    }
}

#define DECL_MMQ_MOE_CASE(type)                                                   \
    template void mul_mat_q_moe_case<type>(ggml_backend_cuda_context & ctx,      \
                                           const mmq_args & args, int mmq_x_target, \
                                           cudaStream_t stream)

extern DECL_MMQ_MOE_CASE(GGML_TYPE_Q4_0);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_Q4_1);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_Q5_0);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_Q5_1);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_Q8_0);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_Q2_K);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_Q3_K);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_Q4_K);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_Q5_K);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_Q6_K);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_IQ2_XXS);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_IQ2_XS);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_IQ2_S);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_IQ3_XXS);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_IQ3_S);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_IQ1_S);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_IQ4_NL);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_IQ4_XS);
extern DECL_MMQ_MOE_CASE(GGML_TYPE_NVFP4);

}  // namespace gguf_mma
