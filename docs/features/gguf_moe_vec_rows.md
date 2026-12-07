# MoE vec kernel: several rows per warp for i-quant experts

## Scope

- `moe_vec_q` (csrc/gguf/moe_vec.cuh), the GGUF MoE matrix-vector kernel used
  for decode-sized batches: each warp now computes `rows` consecutive output
  rows of one routed (token, expert) pair; `rows` is 4 for the i-quants and 1
  (llama.cpp's original layout) for every other type.

## Non-scope

- Kernel selection between vec / MMQ / MMA / grouped (unchanged).
- The dense mmvq kernel.

## Data / control flow

`ggml_moe_a8_vec` -> `moe_vec_<type>_q8_1_cuda` -> `moe_vec_launch<...>`:
`rows = moe_vec_rows<block_type>()` (4 for block_iq1_s/iq1_m/iq2_xxs/iq2_xs/
iq2_s/iq3_xxs/iq3_s/iq4_nl/iq4_xs, else 1; `VLLM_GGUF_MOE_VEC_ROWS` = 1, 2 or
4 overrides it, read once per process); grid x = rows / (GGML_CUDA_MMV_Y *
rows), one block per (token, slot) in z, block (32, GGML_CUDA_MMV_Y). Each
lane accumulates `rows` independent dot products over the same activation
blocks, then each is reduced across the warp and lane 0 writes the rows.

Why: one MoE route is a small matrix-vector product (Qwen3.8-Flash-Next's
640-wide IQ4_NL down projection is 20 blocks per row), so a warp per row has
little to keep in flight. RTX 3090, Flash-Next layer 5 (IQ2_S gate/up, IQ4_NL
down), CUDA graph replay, us per call (gate_up / down):

| tokens (x10 routes) | rows 1 | rows 2 | rows 4 |
| --- | --- | --- | --- |
| 1 | 26.1 / 28.0 | 24.2 / 26.6 | 24.2 / 26.3 |
| 3 | 65.9 / 71.1 | 58.6 / 65.6 | 55.5 / 63.7 |
| 12 | 247.5 / 270.6 | 217.4 / 252.1 | 197.8 / 243.5 |

Layer 20 (IQ3_XXS gate/up) is similar. End to end (Flash-Next, PP=3, MTP k=2):
single stream 97 -> 103 tok/s, fixed prompts 118 -> 125 tok/s.

## Files

| file | role |
| --- | --- |
| `vllm_gguf_plugin/csrc/gguf/moe_vec.cuh` | `moe_vec_q<..., rows>`, `moe_vec_rows<block_t>()`, `moe_vec_launch` |
| `tests/test_moe_vec_rows.py` | outputs bit-identical for rows 1, 2, 4 (subprocesses, per type and batch) |

## Invariants and constraints

- Each output row's dot product is summed in the same order whatever `rows`
  is, so results are bit-identical across settings.
- Rows past `nrows` in a warp's last group are neither computed nor written.
