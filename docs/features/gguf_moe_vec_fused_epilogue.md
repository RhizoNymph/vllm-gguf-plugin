# Fused epilogue of the GGUF MoE vec path

## Scope

- The elementwise work around the two vec GEMMs of `GGUFMoEKernel.VEC`
  (decode-sized batches) for SiLU and SiTU experts without clamps: per-expert
  gate/up scaling, the gated activation, the router weighting with per-expert
  down scales, and the top-k sum, as two Triton launches
  (`triton/moe_epilogue.py`).
- Skipping the padded-slot masking on that path.

## Non-scope

- The MMA, MMQ, dequantize-grouped and naive paths (unchanged; they still take
  `mask_padded_slots` and `make_activation`).
- Activations with clamps or SwiGLU alpha/beta, CPU tensors, int64 router ids:
  these keep the unfused path.
- The vec GEMM kernels themselves.

## Data / control flow

`run_gguf_moe(kernel=VEC, ...)` with `FUSED_VEC_EPILOGUE` (default on;
`VLLM_GGUF_MOE_VEC_FUSED=0` turns it off), a CUDA input, int32 ids and a
fusable activation calls `_vec_fused`:

1. `ops.ggml_moe_a8_vec(x, w13, ids, top_k, ...)`: gate||up rows per route.
   `ids` are the router's ids as given (padded slots = -1: `moe_vec_q` writes
   zero rows for them), clamped to 0 only when either expert type takes the
   grouped vec kernel (`GROUPED_VEC_TYPES`), which needs valid ids.
2. `gated_act_rows(gate_up, topk_ids, w13_scale, act)`: per route row,
   `act(gate * s, up * s)` in fp32 with `s` the route's expert gate/up scale
   (1 without scales), cast to the activation dtype.
3. `ops.ggml_moe_a8_vec(h, w2, ids, 1, ...)`: down rows per route.
4. `weighted_route_sum(y, topk_weights, topk_ids, w2_scale)`: per token
   `sum_k w[t, k] * s2[e] * y[t*K+k]` in fp32; slots with id < 0 are skipped
   (their rows are never read into the sum).

Unfused, the same call was ~16 kernels besides the GEMMs (mask, scale gathers,
casts, scale multiplies, activation, router multiply, `moe_sum`).

Measured (RTX 3090, Inkling 2 Mini, CUDA graph replay, us per layer call,
unfused / fused): NVFP4 layer 8 n=1 86 / 65, n=4 229 / 168, n=8 430 / 373;
Q5_K/Q5_0 layer 21 n=1 73 / 64; IQ4_XS/IQ4_NL layer 23 n=1 78 / 70. Accuracy
against an fp32 reference with dequantized experts (NVFP4 layer 8, 4 tokens):
unfused 1.26%, fused 1.19% relative error (the fused path rounds less: the
scale and router weights are applied in fp32).

## Files

| File | Role / key exports |
|---|---|
| `vllm_gguf_plugin/triton/moe_epilogue.py` | `gated_act_rows`, `weighted_route_sum`, `ACT_SILU`, `ACT_SITU` |
| `vllm_gguf_plugin/quantization/moe_kernels.py` | `FUSED_VEC_EPILOGUE`, `_fused_vec_activation`, `_vec_fused`, dispatch in `run_gguf_moe` |
| `tests/test_moe_vec_fused_epilogue.py` | GPU: both kernels vs torch (dtypes, scales, padded slots never read), the vec path with and without the epilogue (K quant, grouped IQ4_NL) |

## Invariants and constraints

- Route rows are in `topk_ids.reshape(-1)` (token, slot) order on both GEMMs
  and in both kernels.
- A padded slot (id < 0) contributes nothing to the output and its rows are
  never read into the sum, even if they hold non-finite values.
- The grouped vec kernel never sees a negative id.
- SiTU matches vLLM's `situ_and_mul` formula: `(beta/2) tanh(g/beta) (1 +
  tanh(g/2))` times `linear_beta tanh(u/linear_beta)` (or `u` when
  `linear_beta` is unset), computed in fp32.
