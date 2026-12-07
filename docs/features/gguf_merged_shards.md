# Merged GGUF linear shards with mixed quant types

## Scope

- `GGUFLinearMethod._create_padded_weight_param` and `gguf_shard_weight`
  (vllm_gguf_plugin/quantization/linear.py): how a merged linear (QKV,
  gate/up) whose shards come from separate GGUF tensors stores them, and how
  the per-shard GEMM path reads them.

## Non-scope

- Shards that share one quant type: they take the single fused GEMM over the
  whole weight (unchanged).
- Loading and TP sharding of the individual shards.

## Data / control flow

Loading collects one byte tensor per shard in `weight.data_container`.
`process_weights_after_loading` -> `_create_padded_weight_param` allocates one
`[sum of rows, widest row]` uint8 parameter and records
`shard_offset_map[shard] = (start row, end row, row bytes)`:

- all shards one width: each shard fills whole rows `[start, end)`;
- different widths (mixed quant types, e.g. a Q4_K_M MTP head's Q4_K q/k and
  Q6_K v): the shards are packed back to back in the flat storage and
  `shard_byte_offset_map[shard]` records each one's first byte.

`apply` (and the diffusion dequant path in diffusion_config.py) take the
single fused GEMM when every shard has the same type; otherwise one GEMM per
shard on `gguf_shard_weight(weight, shard)`, which returns a contiguous
`[rows, row bytes]` view (packed storage, or whole padded rows). Before, the
mixed path sliced `weight[start:end, :bytes]` and copied it with
`.contiguous()` on every forward: on Qwen3.8-Flash-Next's MTP head that was
~18 MB of copies per draft step (39 us each on an RTX 3090).

## Files

| file | role |
| --- | --- |
| `vllm_gguf_plugin/quantization/linear.py` | `_create_padded_weight_param` (packing), `gguf_shard_weight`, `apply` |
| `vllm_gguf_plugin/quantization/diffusion_config.py` | mixed-type dequant path uses `gguf_shard_weight` |
| `tests/test_pack_mixed_shards.py` | mixed widths: contiguous views into the parameter's storage with the right bytes; one width: padded rows unchanged |

## Invariants and constraints

- `shard_offset_map` keeps its meaning (rows and row bytes per shard) for
  both layouts.
- With packed shards the 2D parameter's rows no longer hold shards; only
  `gguf_shard_weight` may read them.
