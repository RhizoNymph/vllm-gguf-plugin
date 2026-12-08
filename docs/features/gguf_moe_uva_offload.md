# GGUF MoE experts with UVA weight offload

## Scope

Serving GGUF fused-MoE layers whose routed experts live in pinned host memory
through vLLM's UVA weight offload (`--offload-backend uva --cpu-offload-params
experts --cpu-offload-gb N`), for any GGUF MoE model whose adapter maps
stacked expert tensors to `<module>.experts.0.<proj>.weight`:

- expert parameters sized from GGUF tensor infos before the model is built,
  so the offloader moves them and counts them against the budget;
- weight loading into the host copy;
- a kernel path that moves every host-resident expert across PCIe once per
  forward call for prefill-sized batches (dequantize, then grouped GEMM);
- the routed-expert SwiGLU clamp (`swiglu_limit`) and the other activation
  parameters of `FusedMoEConfig` in every GGUF MoE kernel path.

Not in scope: vLLM's offloader itself (budget policy, pinning, prefetch),
expert parallelism / EPLB for GGUF experts, unquantized (F16/BF16/F32) GGUF
experts under offload (they keep the lazy path and stay on the device), and
model-specific name mapping (adapters).

## Why the experts stayed on the device

`GGUFMoEMethod.create_weights` used to register `w13_weight` / `w2_weight` as
`GGUFUninitializedWeightParameter` (a torch `UninitializedParameter`); the
first expert tensor loaded materialized them, on the device. vLLM's
`UVAOffloader` wraps each decoder layer right after construction (inside
`make_layers`), while the parameters were still empty placeholders: it
offloaded nothing and the budget was never used, so every expert ended up in
VRAM. `device_loading_context` only re-offloads parameters replaced during
post-processing, which the GGUF MoE does not do.

## Data flow

```
GGUFModelLoader._prepare_adapter
  adapter.get_moe_expert_specs(files, model_config, name_map)
    default: read_gguf_tensor_infos(backbone)            # names, ggml types, ne
             build_moe_expert_specs(infos, name_map)      # per "<...>.experts"
  -> GGUFLoadPlan.moe_expert_specs
GGUFModelLoader.load_model
  quant_config.register_moe_expert_specs(specs, prefix)   # before init
  model __init__: configure_quant_config -> apply_vllm_mapper (renames keys)
    GGUFConfig.get_quant_method(RoutedExperts, prefix)
      GGUFMoEMethod(..., expert_spec=moe_expert_specs.get(prefix))
      create_weights: spec -> real uint8 w13/w2 (+ 1-byte weight-type params)
    make_layers -> UVAOffloader.wrap_modules: pins w13/w2, UVA views,
                   _vllm_is_uva_offloaded, cpu_offload_bytes += nbytes
  model.load_weights: per-expert copy into the (host) parameter
GGUFMoEMethod.apply -> torch.ops.vllm._fused_moe_gguf
  select_moe_kernel(tokens, top_k, experts, types, host_resident)
  run_gguf_moe(kernel, ..., activation config from FusedMoEConfig)
```

### Expert specs

`build_moe_expert_specs` keys specs by the HF-side module prefix
(`model.layers.3.mlp.experts`), recognising mapped names
`<module>.experts.0.{gate_proj,up_proj,gate_up_proj,down_proj,w1,w3,w2}.weight`.
Gate and up fuse into w13 (rows = gate rows + up rows); gate and up must share
type and shape (`GGUFMoESpecError` otherwise; the kernels have one w13 type).
w13 and w2 may have different types, and every layer has its own spec, so
per-layer mixes (IQ3_S gate/up + IQ4_XS down; Q6_K down in a few layers) work.
Q2_0 is recorded as its Q4_0 transcode, which is what the loader yields.
Layers with unquantized or incomplete expert tensors get no spec and keep the
lazily materialized parameters.

`GGUFConfig.moe_expert_specs` is renamed with the model's
`hf_to_vllm_mapper` like `linear_layouts`. An adapter whose
`transform_weights` changes an expert tensor's type or shape overrides
`get_moe_expert_specs`.

`GGUFMoEExpertSpec.w13_param_shape` / `w2_param_shape` give the rank-local
shapes: TP splits w13 rows and w2 packed columns (the w2 split must fall on
ggml block boundaries). They check the spec against the model's hidden and
intermediate sizes and raise `GGUFMoESpecError` on a mismatch.

### Loading into host memory

The sized parameters keep the GGUF MoE weight loader; vLLM's
`RoutedExperts.weight_loader` narrows the expert/shard slice and
`copy_`s the CPU tensor into it. For a UVA view the driver copies into the
pinned host memory directly (about 27 GB/s from pageable memory on node1, so
loading is not slowed). The weight-type parameters are real one-byte tensors
holding the spec's type; their loader rejects a checkpoint tensor of another
type.

### Kernel paths (`moe_kernels.py`, `moe_grouped.py`)

| kernel | reads per expert per call | used for |
|---|---|---|
| `VEC` (`ggml_moe_a8_vec`) | one per routed (token, slot) | decode / small batches |
| `MMA` (`ggml_moe_mma`) | one per tile of <= 128 routes | device-resident standard/K quants on sm_75+, `0.75 <= tokens*top_k/experts < 144` (see `gguf_moe_mma.md`) |
| `MMQ` (`ggml_moe_a8`) | one per token block | device-resident standard/K quants without the MMA kernels, > 64 tokens |
| `DEQUANT_GROUPED` | one | host-resident experts once `tokens*top_k >= experts`; device-resident IQ experts once `tokens*top_k >= 9*experts`; device-resident K quants once `tokens*top_k >= 144*experts` (MMA) or `>= 24*experts` (DP4A MMQ), or, without MMA, when a stacked tensor exceeds 2 GiB (CUDA MMQ uses 32-bit offsets and faults) |
| `NAIVE` | per token | unquantized experts |

Thresholds are in routes per expert (`tokens * top_k / experts`) because the
grouped path's cost scales with the expert count and the others with the
token count; the values are measured (below).

`DEQUANT_GROUPED` processes experts in chunks sized to
`VLLM_GGUF_MOE_DEQUANT_CHUNK_MB` (default 256 MB of dequantized weights). A
host-resident chunk is copied to a device staging buffer with
`cudaMemcpyAsync` on a side stream into two alternating buffers (copy engine,
full PCIe bandwidth; kernels reading through UVA get about half), overlapping
the previous chunk's compute, dequantized with `ops.ggml_dequantize` into the
activation dtype, and multiplied with vLLM's Triton fused-MoE kernel over the
rows routed to that chunk (`moe_align_block_size` with an expert map and
`ignore_invalid_experts=True`). Pass one runs gate/up for all chunks, the
activation runs once, pass two runs down with the router weights, and
`moe_sum` reduces the top-k slots. Each row is written by exactly one chunk.

Padded routing slots (expert id -1) are pointed at expert 0 with weight 0
before any kernel runs.

## Files

| file | role |
|---|---|
| `vllm_gguf_plugin/quantization/moe_expert_spec.py` | `GGUFTensorInfo`, `GGUFExpertTensorSpec`, `GGUFMoEExpertSpec`, `GGUFMoESpecError`, `read_gguf_tensor_infos`, `build_moe_expert_specs` |
| `vllm_gguf_plugin/quantization/config.py` | `GGUFConfig.moe_expert_specs`, `register_moe_expert_specs`, mapper renaming, spec handed to `GGUFMoEMethod` |
| `vllm_gguf_plugin/weights_adapter/base.py` | `BaseGGUFWeightsAdapter.get_moe_expert_specs` (generic default) |
| `vllm_gguf_plugin/loader.py` | `GGUFLoadPlan.moe_expert_specs`, registration before model init |
| `vllm_gguf_plugin/quantization/fused_moe.py` | `GGUFMoEMethod` (sized vs lazy weights, activation config, host-residency flags), `_fused_moe_gguf` custom op |
| `vllm_gguf_plugin/quantization/params.py` | `_gguf_moe_expected_weight_type_loader` |
| `vllm_gguf_plugin/quantization/moe_kernels.py` | `GGUFMoEKernel`, `select_moe_kernel`, `run_gguf_moe`, `make_activation`, thresholds |
| `vllm_gguf_plugin/quantization/moe_grouped.py` | `dequant_grouped_moe`, `DEQUANT_CHUNK_BYTES` |
| `benchmarks/bench_moe_offload.py` | per-layer timing, host vs device, vec vs grouped vs MMQ |
| `benchmarks/probe_uva_bandwidth.py` | copy-engine vs UVA-read bandwidths, load-copy rate |
| `benchmarks/e2e_offload_check.py` | vLLM `LLM` run with `--offload-backend uva` |
| `tests/test_moe_expert_spec.py`, `tests/test_moe_uva_offload.py`, `tests/test_moe_kernel_selection.py` | specs, offload accounting, correctness, clamp, grouped vs vec, CUDA graph |

## Invariants

- A layer with a spec allocates `w13_weight` `(local_experts, 2*I/tp,
  w13_row_bytes)` and `w2_weight` `(local_experts, hidden, w2_row_bytes/tp)`
  as `uint8` at construction; the loaded weight types must equal the spec's.
- gate and up of one layer share a ggml type (one w13 type per layer).
- The kernel path is chosen from shapes and placement only, inside the custom
  op; no path syncs with the host, so all are CUDA-graph capturable.
- Host residency is read from `_vllm_is_uva_offloaded` per weight; w13 and w2
  may differ (the offload budget is per parameter).
- `swiglu_limit`, `swiglu_alpha/beta` and the SITU betas come from the layer's
  `FusedMoEConfig` and reach every kernel path through one activation function.
- Without a spec the method behaves as before (lazy parameters).

## Measured

RTX 3090 on node1 (PCIe 3.0 x16), deployed image
`vllm-fork-gguf:78b118c276-682f266-c2156303`, one GLM-5.3-Flash-sized layer
(288 experts, top-8, hidden 4096, moe_intermediate 2048, IQ3_S gate/up +
IQ4_XS down = 3.36 GB packed), bf16 activations, swiglu_limit 10, uniform
random routing (`benchmarks/bench_moe_offload.py`).

| tokens | host vec | host grouped | device vec | device grouped |
|---:|---:|---:|---:|---:|
| 1 | **7.7 ms** | 254 ms | **0.23 ms** | 41 ms |
| 8 | **61 ms** | 254 ms | **1.4 ms** | 45 ms |
| 32 | **246 ms** | 254 ms | **5.8 ms** | 53 ms |
| 64 | 492 ms | **254 ms** | **11 ms** | 56 ms |
| 128 | 984 ms | **254 ms** | **23 ms** | 59 ms |
| 512 | 3936 ms | **255 ms** | 95 ms | **59 ms** |
| 2048 | ~15.7 s | **255 ms** | ~380 ms | **62 ms** |

Bold is what `select_moe_kernel` picks. Host grouped is copy-bound
(3.36 GB / 254 ms = 13.2 GB/s, the copy engine's 13.4 GB/s); without the
copy/compute overlap it was 292-312 ms. The vec kernel reads host experts at
12.2 GB/s. Device-resident Q4_K/Q6_K (200 experts): MMQ 10.8 / 35 / 135 ms at
128 / 512 / 2048 tokens vs grouped 41-43 ms. Chunk budget 256 vs 1024 MB made
no measurable difference. Loading copies into UVA views run at ~28 GB/s.

End to end, OLMoE-1B-7B Q4_0 GGUF with `--offload-backend uva
--cpu-offload-params experts --cpu-offload-gb 3` (CUDA graphs on): 3.09 GiB
offloaded, weights on the GPU 0.56 GiB (3.65 GiB without offload), greedy
outputs match the resident run except one late token.
