# Tensor-core MoE prefill (llama.cpp MMA MMQ with expert ids)

## Scope

- A GGUF fused-MoE kernel path (`GGUFMoEKernel.MMA`) for device-resident
  experts in the standard and K quants (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K..Q6_K)
  the i-quants (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL,
  IQ4_XS) and NVFP4 on sm_75+ GPUs, built on the vendored llama.cpp tensor-core MMQ
  kernel and its `mul_mat_id` (expert ids) mode.
- The zeroed tail after the last expert row that the MMA kernels read when a
  row is not a whole number of 256-value MMQ steps (`pad_for_mma`).
- The batch-size thresholds between the vec, MMA and dequantize-grouped paths.
- The q8_1 activation quantizer the MMA kernels read (shared with the dense
  MMA path, `ggml_mul_mat_a8` under `VLLM_GGUF_MMA_MMQ=1`).
- Dropping zero fills of op outputs that the kernels fully overwrite
  (`ggml_dequantize`, `ggml_mul_mat_vec_a8`, `ggml_mul_mat_a8`,
  `ggml_moe_a8`, `ggml_moe_a8_vec`).

## Non-scope

- Host-resident (UVA-offloaded) experts: unchanged, see
  `gguf_moe_uva_offload.md`.
- i-quants in the dense MMA path (`ggml_mul_mat_a8` under
  `VLLM_GGUF_MMA_MMQ=1`): no dense i-quant instances; callers only send it
  `MMQ_QUANT_TYPES`.
- IQ1_M (no llama.cpp MMQ kernel): unchanged vec / grouped selection.
- The legacy DP4A MoE MMQ (`ggml_moe_a8`, `moe.cuh`): kept, and still selected
  when the MMA kernels cannot serve a layer.
- Editing anything in `csrc/gguf/llamacpp/`: it stays a verbatim vendor copy.

## Data / control flow

`_fused_moe_gguf` (custom op) asks `select_moe_kernel` for a path, passing
`mma_available` = both expert types served by the MMA kernels on this device
(`ops.ggml_moe_mma_available`, cached per (types, device)) and `grouped_vec` =
both expert types served by the grouped vec kernel (`grouped_vec_available`:
IQ2_S, IQ3_XXS, IQ4_NL, unless `VLLM_GGUF_MOE_VEC_GROUPED=0`; see
gguf_moe_vec_grouped.md). With MMA available and the experts resident:

| routes per expert (`tokens * top_k / experts`) | path |
| --- | --- |
| < `MMA_MIN_ROUTES_PER_EXPERT` (0.75; 1.4 when either expert type is an i-quant; 3.0 with `grouped_vec`; 2.4 when either is NVFP4) | VEC |
| < `MMA_GROUPED_ROUTES_PER_EXPERT` (144) | MMA |
| otherwise | DEQUANT_GROUPED |

For Qwen4-35B-A3B (256 experts, top-8) that is vec up to 23 tokens, MMA for
24..4607 tokens, grouped from 4608. For Qwen3.8-Flash-Next (512 experts,
top-10, IQ2_S/IQ3_XXS gate/up, IQ4_NL/Q4_0 down) it is vec up to 71 tokens
(the i-quant tile loaders decode grid lookups, so MMA pays more per tile: vec
2.97 / MMA 3.14 ms per layer at 64 tokens, 4.56 / 3.79 at 96), MMA for
72..7372 tokens. With the grouped vec kernel on both expert types (all but
Flash-Next's three Q4_0-down layers and its IQ4_XS gate/up layer) vec runs up
to 153 tokens: ms per layer vec / MMA, layer 5 2.09 / 3.32 at 96 tokens,
2.76 / 3.72 at 128, 4.17 / 4.20 at 192; layer 20 2.89 / 3.53 at 128, 4.32 /
4.02 at 192. Without MMA the previous rules apply (DP4A MMQ above 64
tokens, grouped from 24 routes/expert; i-quants have no DP4A MMQ, so vec /
grouped). The selector also requires `has_mma_tail` for both expert tensors
(see below).

`run_gguf_moe(MMA)` -> `moe_kernels._mma`:

1. Casts `topk_ids` to contiguous int32 and `topk_weights` to contiguous fp32
   (padded slots were already clamped to expert 0 / weight 0 by
   `mask_padded_slots`); splits batches above `MMA_MAX_CHUNK_TOKENS` (16384)
   into chunks (the vendored kernel indexes with 32-bit ints).
2. `ggml_moe_mma_route(topk_ids, E)` -> one int32 tensor:
   `ids_dst[routes]` (route = token * top_k + slot, grouped by expert, route
   order inside an expert) followed by `expert_bounds[E + 1]`. This is the
   layout of llama.cpp's `mm_ids_helper`, produced by our own
   `route_by_expert` kernel (one 256-thread block per expert: count lower
   experts, then a block scan places matches), which is ~7x faster at 8192
   tokens and has no token limit.
3. `ggml_moe_mma(x, w13, route, type, top_k)`: the quantizer gathers
   activation row `ids_dst[j] / top_k` into compact column j of a q8_1 MMQ
   buffer, then `mul_mat_q` runs with `ids_dst` / `expert_bounds` (stream-k
   over experts x row tiles x column tiles, empty tiles skipped) and scatters
   fp32 rows to `ids_dst[j]`: output `[routes, 2I]` in route order.
4. `ggml_moe_mma(gate_up, w2, route, type, top_k, input=SILU_AND_MUL)`: the
   quantizer computes `silu(gate) * up` from the fp32 gate/up row of route
   `ids_dst[j]` and quantizes it (no activation tensor is materialized); same
   GEMM -> fp32 `[routes, H]`. Other activations run `make_activation` on the
   fp32 rows and use `input=PLAIN`.
5. `ggml_moe_weighted_sum(y, topk_weights, x.dtype)` -> `[tokens, H]`.

Tile width: upstream picks `mmq_x` from the token count (the most columns one
expert could get), i.e. 128 from 128 tokens up, while a typical expert gets
`tokens * top_k / E` columns. `moe_mma_case.cuh` dispatches
`launch_mul_mat_q<type, mmq_x>` itself with
`mmq_x = clamp(mean + 4 sqrt(mean) + 4, 8, 128)` (mean = routes per expert),
rounded up to a width the device supports. Correctness does not depend on it.

Row tail: the MMA kernels walk K in steps of `MMQ_ITER_K` (256 values), so
when a row is not a whole number of steps (Flash-Next's down projections: K =
640 = 2.5 steps of IQ4_NL / Q4_0) every row's last step reads into the next
row, where the zero-padded q8_1 activations cancel it, and the last row of
the tensor reads past its end. llama.cpp pads each quantized allocation by the
row size of `512 - K % 512` values and zeroes it; `pad_for_mma` does the same
for a packed expert tensor (copy into storage with a zeroed tail, returned
unchanged when the storage already has one) and
`GGUFMoEMethod.process_weights_after_loading` applies it to device-resident
experts. i-quants and NVFP4 use the q8_1 D4 layout (IQ1_S: DS4), which the
quantizer already writes. Inkling 2 Mini's NVFP4 down projections (K = 1152)
get the tail.

NVFP4 (Inkling 2 Mini, layers 0-19, 128 experts top-8, RTX 3090): replacing
the Triton grouped kernel (34 ms per call at 503 tokens, 93% of prefill)
took end-to-end prefill from 160 to ~1450 tok/s at 2.7k-29k tokens.

Measured on Qwen3.8-Flash-Next layer 5 (IQ2_S gate/up, IQ4_NL down, RTX 3090,
ms per layer call): 512 tokens vec 24.9 / MMA 5.9 / grouped 16.1; 2048 tokens
MMA 9.1 / grouped 19.8; 8192 MMA 25.3 / grouped 30.5; relative error vs the
bf16 grouped path 1.19% (vec 1.24%). End to end (3x RTX 3090, PP=3, 2048-token
chunks): prefill 3300 -> 4264 tok/s at 30k tokens, a 933-token uncached
prompt 956 -> 581 ms.

Quantizer sums: K-quants with mins (Q4_K, Q5_K, Q2_K, Q4_1, Q5_1, ...) need
`sum(x)` per 32 (16) values for the min term. Upstream stores the sum of the
float activations; `mmq_mma_quantize.cu` stores `d * sum(q)`, the sum of the
quantized values, so the min term sees the same rounded activations as the
`q * q8` term and the rounding errors cancel as in mmvq. Single-GEMM relative
error on Qwen4 Q4_K/Q5_K experts: 1.2-1.6% -> 0.53% (mmvq 0.56%).

## Files

| file | role |
| --- | --- |
| `vllm_gguf_plugin/quantization/moe_kernels.py` | `GGUFMoEKernel.MMA`, thresholds, `select_moe_kernel(..., mma_available, grouped_vec)`, `GROUPED_VEC_TYPES` / `grouped_vec_available`, `_mma` / `_mma_chunk`, `make_activation(...).fused_silu_and_mul` |
| `vllm_gguf_plugin/quantization/fused_moe.py` | `_moe_mma_available` (cached) and `grouped_vec_available` fed to the selector |
| `vllm_gguf_plugin/ops.py` | `ggml_moe_mma_available`, `ggml_moe_mma_route`, `ggml_moe_mma`, `ggml_moe_weighted_sum`, `MOE_MMA_INPUT_*`, fake impls |
| `vllm_gguf_plugin/csrc/torch_bindings.cpp` | op schemas |
| `vllm_gguf_plugin/csrc/gguf/gguf_kernel.cu` | torch ops (`ggml_moe_mma_supported`, `ggml_moe_mma_route`, `ggml_moe_mma`, `ggml_moe_weighted_sum`); zero-fill removal |
| `vllm_gguf_plugin/csrc/gguf/mmq_mma.h` | ggml-free interface: `moe_route`, `launch_moe`, `launch_moe_silu_and_mul`, `moe_weighted_sum`, `quantize_*_gather`, `moe_default_mmq_x` |
| `vllm_gguf_plugin/csrc/gguf/mmq_mma.cu` | `route_by_expert`, `launch_moe*` (mmq_args for the ids case), `weighted_sum_f32`, shared `cuda_ctx()` |
| `vllm_gguf_plugin/csrc/gguf/mmq_mma_quantize.cu` | q8_1 MMQ-layout quantizer: row loaders (plain dtype, fp32 silu_and_mul), optional `ids / div` gather, quantized-value sums |
| `vllm_gguf_plugin/csrc/gguf/moe_mma_case.cuh` | `mul_mat_q_moe_case<type>(args, mmq_x_target)` |
| `vllm_gguf_plugin/csrc/gguf/moe_mma_instances/*.cu` | one explicit instance per type (parallel compile), i-quants included |
| `vllm_gguf_plugin/csrc/gguf/mmq_mma.cu` (`supported_moe`, `kSupportedMoeOnly`) | types the MoE kernels serve: the dense set plus the i-quants and NVFP4 |
| `vllm_gguf_plugin/csrc/gguf/mmq_mma_shim.cu` | stream-k fixup pool, now preallocated at its maximum size |
| `tests/test_moe_vec_threshold.py` | grouped-vec types and the 3-routes-per-expert switch |
| `tests/test_moe_mma.py` | selection (incl. the i-quant threshold), routing layout, numerics vs fp32 reference (K and i-quants), fused silu, padding, chunking, CUDA-graph replay, unzeroed outputs fully written, `mma_tail_bytes` / `pad_for_mma` / the loading hook, a poisoned tail past a 640-wide row never reaching the output |

## Invariants and constraints

- `topk_ids` passed to the route op lie in `[0, E)`; every route then lands in
  exactly one expert slice, so `ggml_moe_mma` writes every output row and its
  output is allocated without a fill.
- A packed expert tensor fed to the MMA kernels has `mma_tail_bytes` zeroed
  bytes after its last row (`has_mma_tail`); otherwise the selector falls back
  to vec / grouped.
- `routes * max(N, K_padded)` stays below 2^31 per call (asserted;
  `MMA_MAX_CHUNK_TOKENS` keeps Qwen-sized layers far below it).
- No host syncs and no allocation outside the torch caching allocator on the
  MMA path except the stream-k fixup buffer, which is allocated once at its
  maximum size (`nsm * 128 * 128` floats) the first time the pool is created,
  so it never reallocates (no `cudaFree`) while a CUDA graph is captured.
  The path replays correctly in CUDA graphs (tested at 16, 48, 200 tokens).
- Results are deterministic: routing keeps route order inside an expert.
- Outputs allocated with `new_empty`: `ggml_dequantize` requires a whole
  number of ggml blocks and a known type (checked); `ggml_mul_mat_vec_a8`,
  `ggml_mul_mat_a8`, `ggml_moe_a8_vec` grids cover every element and an
  unknown type now raises instead of returning zeros; `ggml_moe_a8` keeps the
  zero fill for stacks above 256 experts (its kernel skips expert ids > 255).
