# Dense GGUF GEMMs at small batch: mmvq vs the tensor-core MMQ

## Scope

- Which kernel a dense GGUF linear uses for 2..31 rows (MTP verification,
  a few concurrent decodes, short prompt tails) when the opt-in dense
  tensor-core path is on (`VLLM_GGUF_MMA_MMQ=1`).
- Keeping weights whose rows are not whole 256-value MMA steps off that path.
- The opt-in interleaved Q6_K mmvq (`VLLM_GGUF_MMVQ_IL=1`, csrc/gguf/mmvq_il.cuh)
  for 1..8 rows.

## Non-scope

- The default (`VLLM_GGUF_MMA_MMQ` unset): mmvq / DP4A MMQ thresholds are
  unchanged.
- Prefill-sized batches: from `VLLM_GGUF_MMQ_SAFE` rows, dequantize + cuBLAS (or
  the opt-in W8A8 GEMM, see `gguf_w8a8_prefill.md`) instead of MMQ; mmvq's own
  threshold is checked before it. The full precedence is in
  `select_dense_gemm`.
- MoE experts (see `gguf_moe_mma.md`).

## Data / control flow

`_fused_mul_mat_gguf(x, weight, type)` dispatches on `select_dense_gemm`
(quantization/linear.py):

1. `_mmvq_max_rows(weight, type)`: the largest batch that takes mmvq.
   - With `VLLM_GGUF_MMA_MMQ=1`, a type in `_MMA_MIN_ROWS` and whole MMA steps
     per row (`_whole_mma_steps`: row length % 256 == 0): `large - 1` for
     weights of at least 4 MiB, `small - 1` otherwise, with (large, small) =
     Q6_K (2, 6), Q8_0 (4, 8).
   - With `VLLM_GGUF_MMVQ_IL=1` and a Q6_K weight: 8 (checked first).
   - Otherwise the old rule: i-quants 8 (> 5120 rows) / 16, others 2 / 6.
2. Up to that many rows: `ggml_mul_mat_vec_a8` (mmvq). From `VLLM_GGUF_MMQ_SAFE`
   rows: dequantize + cuBLAS. In between: `ggml_mul_mat_a8`, which takes the
   tensor-core MMQ when `VLLM_GGUF_MMA_MMQ=1`, the type is supported, and the
   row length is a multiple of 256 (else the DP4A MMQ).

Why: mmvq redoes its dequantize-and-dot work for every row, while the MMA
kernel's cost is flat from 2 to 16 rows. RTX 3090, Qwen3.8-Flash-Next shapes,
us per call (CUDA graph replay):

| weight | M1 vec / mma | M2 | M3 | M8 |
| --- | --- | --- | --- | --- |
| Q6_K [10240x2560] | 37 / 45 | 50 / 45 | 63 / 45 | 141 / 46 |
| Q6_K [248320x2560] (LM head) | 741 / 764 | 1102 / 765 | 1426 / 773 | 3293 / 783 |
| Q6_K [640x2560] | 6.5 / 13.7 | 8.7 / 13.6 | 10.8 / 13.6 | 20.3 / 13.5 |
| Q8_0 [10240x2560] | 35 / 48 | 40 / 48 | 45 / 48 | 108 / 49 |
| Q8_0 [2560x640] | 4.4 / 13.2 | 5.6 / 13.2 | 6.9 / 13.2 | 13.0 / 13.1 |

(The Q8_0 [2560x640] row was measured before the row-tail guard; that weight
now stays on the DP4A MMQ, but it sets the small-weight threshold for Q8_0.)

The MMA path's fixed cost (~13 us: activation quantize, GEMM, fp32 -> bf16
convert) is why small weights switch later. End to end (Flash-Next, PP=3,
MTP k=2): 4 concurrent streams 153 -> 200 tok/s aggregate, single stream on
fixed prompts 111 -> 118 tok/s.

Interleaved Q6_K (`VLLM_GGUF_MMVQ_IL=1`): `ggml_mul_mat_vec_a8` with a Q6_K
weight and 1..8 rows quantizes the activations with `quantize_q8_1_il` into a
token-interleaved q8_1 layout (for q8_1 block b and int k, the Mp = 1/2/4/8
vectors' ints side by side, `yq[(b*8+k)*Mp + j]`, scales `yd[b*Mp + j]`) and
runs `mul_mat_vec_q6_K_il`: a warp walks one q6_K block per iteration (lane =
vec_dot_q6_K's iqs), decodes its 8 weights once as `((w ^ 0x20) << 2)` (w - 32
sign-extended from 6 bits, times 4; the 1/4 folds into the scale, no emulated
per-byte subtraction) and dots them with all Mp vectors, which it loads with
one int/int2/int4 load per int. Both the mmvq and the tensor-core MMQ were
bound by decode and load issue, not DRAM. RTX 3090, us per call, il / mmvq /
mma:

| weight (bytes) | stream roofline | M1 | M4 | M8 |
| --- | --- | --- | --- | --- |
| Q6_K [10240x2560] (21.5 MB) | 25.8 | 27.6 / 35.3 / 44.6 | 30.6 / 73.2 / 45.2 | 46.2 / 140.3 / 45.7 |
| Q6_K [2560x6144] (12.9 MB) | 15.9 | 19.4 / 22.8 / 32.6 | 21.4 / 48.2 / 32.9 | 28.1 / 86.1 / 33.1 |

End to end (Flash-Next, PP=3, MTP k=3, with the grouped MoE vec kernel):
single stream 119 -> 129 tok/s, fixed prompts 163 -> 176 tok/s, 2 streams
291 -> 339 tok/s. Results differ from mmvq by float rounding (same quantized
activations, different summation order); deterministic.

Row tail: the MMA kernels walk K in 256-value steps; a row that is not a whole
number of steps reads into the next row and, for the last row, past the
tensor (llama.cpp pads its allocations for that; ours are not). Such weights
(e.g. a 640-wide shared-expert down projection) stay on the DP4A MMQ. Before
this guard, `VLLM_GGUF_MMA_MMQ=1` produced NaN logits on Flash-Next.

## Files

| file | role |
| --- | --- |
| `vllm_gguf_plugin/quantization/linear.py` | `_MMA_MMQ`, `_MMA_MIN_ROWS`, `_MMA_LARGE_WEIGHT_BYTES`, `_whole_mma_steps`, `_mmvq_max_rows`, `GGUFDenseGemm`, `select_dense_gemm`, `_fused_mul_mat_gguf` |
| `vllm_gguf_plugin/quantization/linear.py` | `_MMVQ_IL`, `_MMVQ_IL_TYPES`, `_MMVQ_IL_MAX_ROWS` |
| `vllm_gguf_plugin/csrc/gguf/gguf_kernel.cu` | `ggml_mul_mat_a8`: MMA only when `col % 256 == 0`; `ggml_mul_mat_vec_a8`: interleaved Q6_K path |
| `vllm_gguf_plugin/csrc/gguf/mmvq_il.cuh` | `quantize_q8_1_il`, `mul_mat_vec_q6_K_il`, `mul_mat_vec_q6_K_il_cuda`, `mmvq_il_buffer_ints`, `mmvq_il_enabled` |
| `tests/test_mmq_dispatch.py` | thresholds with the env on/off per type and size, the 640-wide case |
| `tests/test_mmvq_il.py` | interleaved Q6_K matches mmvq within float rounding (1..8 rows, partial row counts), deterministic; dispatch takes Q6_K up to 8 rows |

## Invariants and constraints

- With `VLLM_GGUF_MMA_MMQ` and `VLLM_GGUF_MMVQ_IL` unset nothing changes.
- The interleaved kernel writes every output; vectors past `nvecs` in the
  padded layout are computed from unwritten scratch and never stored.
- A weight goes to the MMA kernels only with whole 256-value steps per row.
- Thresholds were measured on one GPU (RTX 3090) for Q6_K and Q8_0 only; the
  other types keep the old rule.
