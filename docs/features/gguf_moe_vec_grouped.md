# MoE vec kernel: grouped by expert for IQ2_S, IQ3_XXS and IQ4_NL experts

## Scope

- `moe_vec_grouped` (csrc/gguf/moe_vec.cuh): the GGUF MoE matrix-vector path for
  decode-sized batches when the expert type is IQ2_S, IQ3_XXS or IQ4_NL. One
  block owns one (row group, distinct expert); each weight sub-block is decoded
  once and dotted with every routed activation row of that expert.
- The type decoders it uses (`MoeVecDecIQ2S`, `MoeVecDecIQ3XXS`,
  `MoeVecDecIQ4NL`).

## Non-scope

- Other expert types keep `moe_vec_q` (several rows per warp, see
  gguf_moe_vec_rows.md).
- Kernel selection between vec / MMA / grouped dequant (moe_kernels.py).
- The dense mmvq kernel.

## Data / control flow

`ggml_moe_a8_vec` -> `moe_vec_<iq2_s|iq3_xxs|iq4_nl>_q8_1_cuda` ->
`moe_vec_grouped_launch` (unless `VLLM_GGUF_MOE_VEC_GROUPED=0`, read once per
process). Grid x = row groups of `rows * nwarps` rows, z = `tokens * top_k`
route slots (route r = token * top_k + k, output row r, activation row
r / top_k); block (32, nwarps). Layouts: IQ2_S / IQ3_XXS rows 4, nwarps 4,
H 2; IQ4_NL rows 4, nwarps 4, H 4.

1. Warp 0 ballots over `topk_ids[0, z)`: if an earlier slot routes to the same
   expert, the block exits (that slot owns the expert).
2. Rounds: warp 0 ballots over `topk_ids[start, nroutes)` and collects up to
   `MOE_VEC_GROUP_MAXM` (8) routes to the expert into shared memory, plus the
   first route left for the next round; all warps sync.
3. `moe_vec_grouped_rows<Dec, rows, H, M>` (M = 1, 2, 4 or 8 by the round's
   route count): lanes split into H groups, group g takes rows g, g + H, ...;
   within a group `tpb` lanes share a quant block (one sub-block each) and the
   rest walk the row's blocks. Per block: `Dec::load` decodes the sub-block
   into int8x4 registers once, `Dec::dot` runs it against each route's q8_1
   activations. Lanes of a group reduce with xor shuffles; the group's first
   lane writes `dst[route * nrows + row]`.

Decoder details: signs are applied with a carry-free integer form
(`(g ^ m) + (m & 0x01010101)`, valid because grid bytes are positive) instead of
`__vcmpeq4` / `__vsub4`, which sm_86 emulates; IQ4_NL looks up its 16 values
with `__byte_perm` on four constant words instead of byte loads.

Why: on sm_86 the per-route kernel is bound by decode work, not DRAM (a
16-byte streaming read of the same IQ2_S bytes takes 14 us for one token's
10 routes, the kernel 23 us), and MTP verification batches repeat experts:
on Qwen3.8-Flash-Next one sequence's 4-token verify step touches 0.65-0.70
distinct experts per route. RTX 3090, Flash-Next experts, CUDA graph replay,
us per call, `moe_vec_q` -> grouped (35% synthetic route overlap at 4 tokens):

| | 1 token | 4 tokens |
| --- | --- | --- |
| IQ2_S gate_up (layer 5) | 22.4 -> 20.1 | 67.8 -> 53.6 |
| IQ3_XXS gate_up (layer 20) | 25.1 -> 23.2 | 82.2 -> 59.7 |
| IQ4_NL down | 23.7 -> 13.8 | 77.6 -> 36.8 |

End to end (Flash-Next, PP=3, MTP k=3): single stream 111 -> 121 tok/s, fixed
prompts 140 -> 158 tok/s, 4 streams 368 -> 463 tok/s.

## Files

| file | role |
| --- | --- |
| `vllm_gguf_plugin/csrc/gguf/moe_vec.cuh` | decoders, `moe_vec_grouped_rows`, `moe_vec_grouped`, `moe_vec_grouped_launch`, `moe_vec_grouped_enabled`; the IQ2_S / IQ3_XXS / IQ4_NL launchers dispatch to it |
| `tests/test_moe_vec_grouped.py` | matches `moe_vec_q` within float rounding (random and shared routes, multi-round 40-token batches, the down projection's one-route-per-row call); deterministic |

## Invariants and constraints

- CUDA-graph safe: grouping happens in-kernel from `topk_ids`; grid size
  depends only on `tokens * top_k` and the weight shape.
- Every route slot's output row is written exactly once, by the block of the
  expert's first slot (in the round that collected it).
- Not bit-identical to `moe_vec_q` (different summation order), but
  deterministic run to run.
- Requires positive grid bytes for the sign trick (true for the IQ2_S and
  IQ3_XXS grids) and `ncols` a multiple of the quant block.
