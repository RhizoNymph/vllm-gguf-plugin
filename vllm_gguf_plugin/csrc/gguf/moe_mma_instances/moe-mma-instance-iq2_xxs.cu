// One mul_mat_q_moe_case instance per file so the kernels compile in parallel.

#include "../moe_mma_case.cuh"

namespace gguf_mma {
DECL_MMQ_MOE_CASE(GGML_TYPE_IQ2_XXS);
}  // namespace gguf_mma
