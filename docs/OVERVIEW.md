# Overview

`vllm-gguf-plugin` teaches vLLM to serve GGUF checkpoints out-of-tree. It ships
as a `vllm.general_plugins` entry point (`gguf = "vllm_gguf_plugin:register"`),
so importing vLLM is enough to activate it — there is no explicit setup call in
user code.

A GGUF file is not the shape vLLM expects. There is no `config.json`, no
`tokenizer.json`, no HF repo layout, and weights are quantised in ggml block
formats rather than safetensors. The plugin's job is to synthesise the missing
HF-shaped surfaces from GGUF metadata and to supply kernels that read ggml
blocks directly.

```yaml
Overview:
  description: >
    Out-of-tree GGUF support for vLLM: resolves a GGUF reference to a concrete
    file, synthesises an HF config and tokenizer from its metadata, registers a
    GGUF model loader and quantization backend, and dequantises ggml blocks via
    Triton/CUDA kernels.
  subsystems:
    registration: >
      register() in plugin.py wires everything into vLLM's registries:
      quantization config, model loader (load_format="gguf"), config parser
      (config_format="gguf"), plus monkey-patches over EngineArgs and the
      transformers GGUF loader. Every step is idempotent — register() may run
      more than once per process.
    reference_resolution: >
      Turns whatever the user passed (--model) into a concrete .gguf path:
      a local file, a directory containing one, a "dir:QUANT" spec, or a remote
      "repo:QUANT" that is downloaded. See docs/features/model_resolution.md.
    config_synthesis: >
      GGUFConfigParser hands pure-GGUF sources to transformers (>= 5.18), which
      builds the config from GGUF metadata natively for qwen35/qwen35moe;
      gemma4.py wraps transformers' load_gguf_checkpoint for gemma4 and merges
      the mapping keys transformers lacks. Adapters then map the model_type
      onto a vLLM architecture and fill fields ggml stores implicitly.
    tokenizer_synthesis: >
      A patched AutoTokenizer.from_pretrained (in gemma4.py) restates the
      GGUF reference in the (dir, gguf_file) form transformers needs, then
      repairs what its converters get wrong: BOS/EOS ids for gemma4, and —
      for every architecture — the CONTROL/USER_DEFINED tokens they drop
      from the added-token vocabulary. See docs/features/
      tokenizer_added_tokens.md.
    weight_loading: >
      GGUFModelLoader plus weights_adapter/* map ggml tensor names onto vLLM
      parameter names, handling per-architecture fusions (qkv, gate_up) and
      multimodal/mmproj sidecars. gguf_compat.py teaches gguf-py the ggml
      types it predates (Q1_0/Q2_0/F8_E4M3) and transcodes Q2_0 to Q4_0 and
      MXFP4 to Q5_0 (both bit-exact);
      adapters can record storage decisions on the quant config before the
      model is built (configure_quant_config), and the loader records every
      fused-MoE layer's packed expert types/shapes there
      (get_moe_expert_specs) so expert parameters exist at construction.
      Under pipeline parallelism an
      adapter can leave other ranks' tensors out of its name map
      (pipeline.py); the iterator never reads tensors outside the map.
    quantization: >
      quantization/* implements the GGUF quantization backend (linear, MoE,
      embeddings) over ggml block layouts; triton/ and csrc/ hold the
      dequantisation kernels. The CUDA vec kernel for small batches
      (csrc/gguf/mmvq.cuh) runs four rows per block (GGML_CUDA_MMV_Y) and up
      to eight input vectors per block (MMVQ_VECS_PER_BLOCK), so a batch of a
      few tokens (several decode streams, MTP verification) streams each
      weight block once; every (row, vector) is reduced exactly as in a
      one-vector launch, so results are bit-identical. ggml NVFP4 decodes on
      CUDA vector kernels (dense MMVQ, per-token MoE) and prefills on Triton
      (dequantize, grouped fused MoE); ops.py keeps a per-op table of the
      types each CUDA kernel serves. Dense GEMMs pick their kernel in
      quantization/linear.py select_dense_gemm (mmvq, MMQ / tensor-core MMQ,
      dequantize+cuBLAS from VLLM_GGUF_MMQ_SAFE rows, or the opt-in int8
      W8A8 GEMM in csrc/gguf/w8a8 in its place). MoE layers may carry per-expert
      output scales and SITU betas; merged linears with a dense shard beside
      quantized ones store them unpadded in one byte buffer.
  data_flow: >
    EngineArgs.create_model_config (patched) resolves the GGUF reference,
    forces quantization/load_format/config_format to "gguf", rewrites `model`
    to the containing directory, and pins `hf_config_path` and `tokenizer` to
    the resolved file. vLLM then asks the registered config parser for a
    config, AutoTokenizer (patched) for a tokenizer, and GGUFModelLoader for
    weights — each reading the same .gguf.

Features Index:
  model_resolution:
    description: >
      Resolving a GGUF reference to one concrete file, and keeping every
      downstream consumer (config, tokenizer, weights) pointed at that same
      file.
    entry_points: [vllm_gguf_plugin.plugin.register, EngineArgs.create_model_config]
    depends_on: []
    doc: docs/features/model_resolution.md
  hybrid_models:
    description: >
      Serving hybrid attention/recurrent GGUF models (Qwen3.5 gated-delta-net),
      where cache geometry depends on vLLM recognising the model as hybrid.
    entry_points: [vllm_gguf_plugin.weights_adapter.qwen3_5.Qwen35GGUFAdapter]
    depends_on: [model_resolution]
    doc: docs/features/hybrid_models.md
  tokenizer_added_tokens:
    description: >
      The added-token vocabulary of a GGUF-derived tokenizer: re-registering
      the CONTROL/USER_DEFINED tokens the transformers converters drop, so
      tokens like <think> encode to one id instead of being BPE-split, and
      naming bos/eos from GGUF metadata so the backend's <s>/</s> defaults
      never mint an id past the embedding matrix.
    entry_points:
      - vllm_gguf_plugin.tokenizer.restore_gguf_added_tokens
      - vllm_gguf_plugin.tokenizer.gguf_special_token_kwargs
    depends_on: [model_resolution]
    doc: docs/features/tokenizer_added_tokens.md
  qwen4exp:
    description: >
      Serving unsloth's Qwen3.8-Flash-Next and Qwen4-35B-A3B GGUFs (ggml
      qwen4exp) on vLLM's Qwen4Exp: config from the HF repo validated against
      GGUF metadata, hyper-connection / QSA indexer / PLE mapping, newer
      converters' fused [a | b] tensors split back into HF tensors, in-file MTP
      blocks skipped by the target and loaded as the Qwen4ExpMTP speculative
      draft (Qwen4ExpMtpGGUFAdapter), standalone "shared" MTP head GGUFs that
      borrow the target's embedding (the loader appends the target's shards),
      the Qwen4 MoE architecture kept (it selects vLLM's
      native qwen4 tokenizer mode), the PLE n-gram table kept packed in its
      GGUF type, the mmproj vision tower, and ggml Q2_0 served as exact Q4_0.
    entry_points:
      - vllm_gguf_plugin.weights_adapter.qwen4_exp.Qwen4ExpGGUFAdapter
      - vllm_gguf_plugin.weights_adapter.qwen4_exp.Qwen4ExpMtpGGUFAdapter
      - vllm_gguf_plugin.plugin._patch_engine_args (MTP draft config source)
      - vllm_gguf_plugin.loader.GGUFModelLoader._prepare_adapter (shared head + target shards)
      - vllm_gguf_plugin.quantization.ple_embedding.install_qwen4exp_ple_support
      - vllm_gguf_plugin.gguf_compat.ensure_new_ggml_types
    depends_on: [model_resolution, hybrid_models]
    doc: docs/features/qwen4exp.md
  gguf_moe_uva_offload:
    description: >
      GGUF fused-MoE experts under vLLM's UVA weight offload: expert tensor
      types/shapes recorded before model init (GGUFConfig.moe_expert_specs,
      adapter hook get_moe_expert_specs) so the experts are real, offloadable
      parameters; kernel choice by batch size and expert placement, with a
      dequantize-then-grouped-GEMM path that moves each host-resident expert
      over PCIe once per forward; swiglu clamp in every GGUF MoE path.
    entry_points:
      - vllm_gguf_plugin.weights_adapter.base.BaseGGUFWeightsAdapter.get_moe_expert_specs
      - vllm_gguf_plugin.quantization.config.GGUFConfig.register_moe_expert_specs
      - vllm_gguf_plugin.quantization.fused_moe.GGUFMoEMethod
      - vllm_gguf_plugin.quantization.moe_kernels.select_moe_kernel
    depends_on: [model_resolution]
    doc: docs/features/gguf_moe_uva_offload.md
  gguf_moe_mma:
    description: >
      Tensor-core MoE prefill: device-resident standard/K/i-quant experts run
      through the vendored llama.cpp MMA MMQ kernel in mul_mat_id mode (own
      routing kernel, tile width sized to routes per expert, silu_and_mul
      fused into the down GEMM's activation quantization, fused weighted
      top-k sum); vec / MMA / dequant-grouped thresholds by routes per expert;
      q8_1 sums taken over quantized values; a zeroed tail after the last
      expert row for rows that are not whole MMQ steps; no zero fills on fully
      written op outputs.
    entry_points:
      - vllm_gguf_plugin.quantization.moe_kernels.select_moe_kernel
      - vllm_gguf_plugin.quantization.moe_kernels.run_gguf_moe
      - vllm_gguf_plugin.ops.ggml_moe_mma
    depends_on: [gguf_moe_uva_offload]
    doc: docs/features/gguf_moe_mma.md
  glm5next:
    description: >
      Serving unsloth's GLM-5.3-Flash GGUF (ggml glm5-next, mmproj glm5v) on
      vLLM's Glm5NextForConditionalGeneration: config from
      zai-org/GLM-5.3-Flash validated against GGUF metadata, exact names per
      layer kind (KDA / sparse MLA / NextN), kv_b_proj rebuilt from
      attn_k_b + attn_v_b, dense tensors for modules built unquantized, and
      per-pipeline-rank tensor selection.
    entry_points:
      - vllm_gguf_plugin.weights_adapter.glm5next.Glm5NextGGUFAdapter
      - vllm_gguf_plugin.pipeline.keep_for_stage
    depends_on: [model_resolution, hybrid_models]
    doc: docs/features/glm5next.md
  gguf_moe_vec_rows:
    description: >
      The GGUF MoE vec kernel computes four rows per warp for i-quant experts
      (one for other types), bit-identical, 7-20% faster per call on
      Flash-Next's IQ2_S/IQ3_XXS/IQ4_NL experts.
    entry_points:
      - vllm_gguf_plugin.ops.ggml_moe_a8_vec
    depends_on: []
    doc: docs/features/gguf_moe_vec_rows.md
  gguf_dense_small_batch:
    description: >
      With VLLM_GGUF_MMA_MMQ=1, dense Q6_K/Q8_0 GEMMs of 2..31 rows go to the
      tensor-core MMQ (flat cost) instead of mmvq (cost per row), from 2 rows
      for weights >= 4 MiB; weights whose rows are not whole 256-value MMA
      steps stay on the DP4A MMQ. With VLLM_GGUF_MMVQ_IL=1, Q6_K batches of
      1..8 rows take an mmvq on token-interleaved activations that decodes each
      weight block once (beats both mmvq and the MMA).
    entry_points:
      - vllm_gguf_plugin.quantization.linear._fused_mul_mat_gguf
      - vllm_gguf_plugin.quantization.linear._mmvq_max_rows
    depends_on: []
    doc: docs/features/gguf_dense_small_batch.md
  gguf_w8a8_prefill:
    description: >
      Opt-in int8 tensor-core GEMM for prefill-sized GGUF linears
      (VLLM_GGUF_W8A8, VLLM_GGUF_W8A8_TYPES): per-call re-quantisation of the
      GGUF weight and of the activations to group-scaled int8, taking the
      place of dequantize+cuBLAS for M >= VLLM_GGUF_MMQ_SAFE (never below it,
      so mmvq / MMQ / the tensor-core MMQ keep their batches); applied per
      GEMM view, so one-type merged, packed mixed-type and flat-group shards
      all qualify when aligned and tileable.
    entry_points:
      - vllm_gguf_plugin.quantization.linear.select_dense_gemm
      - vllm_gguf_plugin.quantization.linear._fused_mul_mat_gguf
      - vllm_gguf_plugin.ops.ggml_mul_mat_w8a8
    depends_on: [gguf_dense_small_batch, gguf_merged_shards]
    doc: docs/features/gguf_w8a8_prefill.md
  gguf_merged_shards:
    description: >
      Merged linears whose GGUF shards have different quant types store the
      shards packed back to back, so the per-shard GEMMs read contiguous views
      instead of copying each shard on every forward.
    entry_points:
      - vllm_gguf_plugin.quantization.linear.GGUFLinearMethod.apply
      - vllm_gguf_plugin.quantization.linear.gguf_shard_weight
    depends_on: []
    doc: docs/features/gguf_merged_shards.md
  gguf_moe_vec_grouped:
    description: >
      For IQ2_S, IQ3_XXS and IQ4_NL experts the MoE vec path groups routes by
      expert in-kernel and decodes each weight block once for all of them,
      with cheaper sign and IQ4_NL table handling; 1.4-2x faster per call on
      Flash-Next's MTP verify batches.
    entry_points:
      - vllm_gguf_plugin.ops.ggml_moe_a8_vec
    depends_on: [gguf_moe_vec_rows]
    doc: docs/features/gguf_moe_vec_grouped.md
  gguf_moe_vec_fused_epilogue:
    description: >
      The MoE vec (decode) path's elementwise work (per-expert scales, SiLU /
      SiTU, router weighting, top-k sum) in two Triton launches instead of
      ~16 small kernels; padded slots skipped instead of masked.
    entry_points:
      - vllm_gguf_plugin.quantization.moe_kernels.run_gguf_moe
      - vllm_gguf_plugin.triton.moe_epilogue.gated_act_rows
      - vllm_gguf_plugin.triton.moe_epilogue.weighted_route_sum
    depends_on: [gguf_moe_mma]
    doc: docs/features/gguf_moe_vec_fused_epilogue.md
  inkling2:
    description: >
      Serving unsloth's Inkling-2-Mini GGUF (ggml inkling2, looped MoE) on the
      vLLM fork's Inkling2Loop QUANT_METHOD backend: config from the HF repo
      validated against backbone and mmproj metadata, exact GGUF -> HF names
      and llama.cpp conversions reversed, NVFP4 experts with per-expert
      scales (CUDA decode, Triton prefill), MXFP4 as exact Q5_0, a BF16 shard
      inside a quantized merged q_proj, the packed Q6_K/Q8_0 LM head by
      default (head_dtype reset to model at config parse), and the DSpark
      draft's name map.
    entry_points:
      - vllm_gguf_plugin.weights_adapter.inkling2.Inkling2GGUFAdapter
      - vllm_gguf_plugin.triton.fused_moe.fp4_quant.ggml_moe_nvfp4_triton
      - vllm_gguf_plugin.gguf_compat.transcode_mxfp4_to_q5_0
    depends_on: [model_resolution, nvfp4_kernels]
    doc: docs/features/inkling2.md
  nvfp4_kernels:
    description: >
      ggml NVFP4 GEMMs: CUDA matrix-vector kernels for decode (dense MMVQ and
      the per-(token, expert) MoE kernel, on llama.cpp's vec_dot_nvfp4_q8_1),
      Triton for prefill (grouped fused MoE above 64 tokens, dequantize +
      GEMM for dense), and the dispatch that chooses between them.
    entry_points:
      - vllm_gguf_plugin.quantization.fused_moe.select_moe_kernel
      - vllm_gguf_plugin.ops.ggml_moe_a8_vec
      - vllm_gguf_plugin.ops.ggml_mul_mat_vec_a8
    depends_on: []
    doc: docs/features/nvfp4_kernels.md
```

## Invariants

- `register()` is idempotent; each patch guards with a module-level flag or a
  registry lookup.
- Exactly one `.gguf` backs a served model. Config, tokenizer, and weights must
  all resolve to that same file — never re-derive it independently.
- The plugin does not set cache-geometry knobs (`block_size`,
  `mamba_block_size`). Those belong to vLLM, which computes them from the model
  once the architecture is described correctly.
- Repairing a synthesised tokenizer never changes its vocabulary. Added tokens
  are only re-registered at ids the tokenizer already resolves them to, and
  bos/eos are named from GGUF metadata before construction, so no token can be
  minted past `vocab_size` and index off the embedding matrix.
