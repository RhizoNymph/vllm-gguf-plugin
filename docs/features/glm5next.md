# GLM-5.3-Flash (glm5-next) GGUF

## Scope

Loading unsloth's `GLM-5.3-Flash-GGUF` (@ a38483c8; ggml architecture
`glm5-next`, mmproj projector `glm5v`) into vLLM's native
`Glm5NextForConditionalGeneration` (`vllm/models/glm5next/` in the fork):
exact name mapping for every tensor, the conversions llama.cpp's
`Glm5NextModel` converter applied, dequantizing the tensors of modules the
model builds unquantized, metadata validation against the HF config of
`zai-org/GLM-5.3-Flash` (@ 46a050be), per-rank tensor selection under
pipeline parallelism, and the MTP (NextN) block for the draft model.

Not in scope: building an HF config from `glm5-next` metadata (the config
comes from `zai-org/GLM-5.3-Flash`), the model's kernels (sparse MLA, the
k-pool indexer, KDA, mHC: the fork's), the GGUF MoE method (SwiGLU clamp,
UVA expert offload: `quantization/fused_moe.py`), and the routed experts'
ggml kernels.

## Serving

```
vllm serve /path/UD-IQ4_XS/GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf \
  --tokenizer zai-org/GLM-5.3-Flash \
  --pipeline-parallel-size 3
```

`--tokenizer` (or `--hf-config-path`) is required; a pure GGUF source is
rejected by `_reject_config_from_metadata_only` with that pointer (also for
unsloth's pre-rename shard 1, arch `glm5next`). `mmproj-BF16.gguf` beside
the backbone supplies the vision tower; without one, serve text only with
`--limit-mm-per-prompt '{"image": 0, "video": 0}'` (the tower is then not
built and no mmproj tensor is read).

## Data flow

1. `GGUFConfigParser.parse` loads the repo config (`Glm5NextConfig`,
   model_type `glm5_next`); `get_adapter_architecture` →
   `Glm5NextGGUFAdapter.architecture` = `Glm5NextForConditionalGeneration`.
   The repo's FP8 `quantization_config` is overridden by the plugin's `gguf`
   method (custom overrides are probed first).
2. `GGUFModelLoader._prepare_adapter`:
   * `patch_hf_config`: `Glm5NextGGUFMetadata.from_file(shard 1)` (rejects
     arch `glm5next` with a pointer to the current shard 1) and
     `validate_glm5next_config` compare every `glm5-next.*` key with the text
     config, plus the settings the GGUF does not store (all indexers `full`,
     `index_kpool_always_select_tail`, NoPE, one head count for KDA and
     MLA). `validate_glm5next_vision_config` does the same for the mmproj
     (`clip.*`). Every mismatch is reported (`Glm5NextConfigMismatch`).
   * `build_name_map`: reads the ggml types of the backbone (and mmproj when
     the tower is built), takes this process's `PipelineStage`
     (`pipeline.current_stage`, vLLM's `get_pp_indices`), and
     `build_load_plan` maps every tensor (`glm5next_targets`; unknown ones
     raise `UnmappedTensorsError`) and keeps only this rank's: its
     `blk.N` layers, `token_embd` on the first rank, `output*` on the last,
     the mmproj on the first, never `blk.45` (the main model drops the
     NextN block; the MTP draft, model_type `glm5_next_mtp`, keeps only
     it). The returned name map is GGUF name -> stream name.
   * `_get_unquantized_modules` (F32/BF16 GGUF tensors) plus
     `extra_unquantized_modules = ("kv_b_proj", "indexer.wk")`.
3. `gguf_quant_weights_iterator_multi` skips every tensor not in the name
   map before reading its data, so a rank reads only its own layers. It
   yields `weight_type` companions before packed tensors.
4. `transform_weights` → `glm5next_weights(plan)` applies the conversions
   below and yields HF checkpoint names.
5. vLLM's `Glm5NextForConditionalGeneration.load_weights` (Glm4v mapper:
   `model.language_model.` → `language_model.model.`, `model.visual.` →
   `visual.`) fuses `q/k/v/b/f_a/g_a_proj` into `in_proj_qkvbfg_a`, the convs
   into `conv1d`, `q_a_proj` + `kv_a_proj_with_mqa` into `fused_qkv_a_proj`,
   `gate/up` into `gate_up_proj`, and loads experts per expert into
   `w13_weight` / `w2_weight`.

## Tensor mapping

`L` = `model.language_model.layers.N.`. Layer kind from
`attention.head_count_kv` (0: KDA, 1: DSA; blocks past
`block_count - nextn_predict_layers` are NextN). Dense FFN below
`leading_dense_block_count` (3), MoE from there (NextN included).

| GGUF (`blk.N.`) | HF | Conversion |
|---|---|---|
| `attn_norm` / `ffn_norm` | `L input_layernorm` / `post_attention_layernorm` | |
| `hc_{attn,ffn}_fn.weight` (trunk) | `L hc_{attn,ffn}_fn` | Q8_0 → F32 |
| `hc_{attn,ffn}_{base,scale}.weight` | `L hc_…_{base,scale}` | |
| KDA `attn_{q,k,v,output}` | `L self_attn.{q,k,v,o}_proj` | |
| KDA `ssm_conv1d_{q,k,v}` | `L self_attn.{q,k,v}_conv1d` | `[C, 1, K]` |
| KDA `ssm_{f_a,f_b,g_a,g_b,beta}` | `L self_attn.{f_a,f_b,g_a,g_b,b}_proj` | |
| KDA `ssm_a` | `L self_attn.A_log` | `log(-ssm_a)` |
| KDA `ssm_dt.bias` / `ssm_norm` | `L self_attn.dt_bias` / `o_norm` | |
| DSA `attn_q_a`, `attn_q_a_norm`, `attn_q_b` | `L self_attn.q_a_proj`, `q_a_layernorm`, `q_b_proj` | |
| DSA `attn_kv_a_mqa`, `attn_kv_a_norm`, `attn_output` | `L self_attn.kv_a_proj_with_mqa`, `kv_a_layernorm`, `o_proj` | |
| DSA `attn_k_b` `[64, 512, 256]` + `attn_v_b` `[64, 256, 512]` | `L self_attn.kv_b_proj` `[32768, 512]` | dequantize, `cat(k_b.transpose(1, 2), v_b)`, BF16 |
| DSA `indexer.attn_q_b` | `L self_attn.indexer.wq_b` | |
| DSA `indexer.attn_k` | `L self_attn.indexer.wk` | Q8_0 → BF16 |
| DSA `indexer.proj` (F32) | `L self_attn.indexer.weights_proj` | |
| DSA `indexer.k_norm.{weight,bias}` | `L self_attn.indexer.k_norm.*` | |
| DSA `indexer_compressor_gate.weight` | `L self_attn.indexer.index_kpool_compress_gate` | Q8_0 → BF16 |
| DSA `indexer_compressor_ape.weight` | `L self_attn.indexer.index_kpool_compress_ape` | |
| `ffn_{gate,up,down}` (0-2) | `L mlp.{gate,up,down}_proj` | |
| `ffn_gate_inp` (F32) / `exp_probs_b.bias` | `L mlp.gate.weight` / `mlp.gate.e_score_correction_bias` | |
| `ffn_{gate,up,down}_exps` `[288, out, in]` | `L mlp.experts.<e>.{gate,up,down}_proj` | split per expert, type per expert |
| `ffn_{gate,up,down}_shexp` | `L mlp.shared_experts.{gate,up,down}_proj` | |
| `nextn.eh_proj` (45) | `L eh_proj` | Q8_0 → BF16 |
| `nextn.{enorm,hnorm,shared_head_norm}` (45) | `L enorm`, `hnorm`, `shared_head.norm` | |
| `token_embd` / `output_norm` / `output` | `model.language_model.embed_tokens` / `…norm` / `lm_head` | |
| mmproj `v.patch_embd.weight` + `.weight.1` `[1024, 3, 14, 14]` | `model.visual.patch_embed.proj.weight` `[1024, 3, 2, 14, 14]` | stack on dim 2 |
| mmproj `v.patch_embd.bias`, `v.post_ln` | `…patch_embed.proj.bias`, `…post_layernorm` | |
| mmproj `v.blk.N.{attn_qkv,attn_q_norm,attn_k_norm,attn_out,ffn_gate,ffn_up,ffn_down,ln1,ln2}` | `…blocks.N.{attn.qkv,attn.q_norm,attn.k_norm,attn.proj,mlp.gate_proj,mlp.up_proj,mlp.down_proj,norm1,norm2}` | |
| mmproj `mm.patch_merger`, `mm.model.fc`, `mm.{gate,up,down}`, `mm.post_norm` | `…downsample`, `…merger.proj`, `…merger.{gate,up,down}_proj`, `…merger.post_projection_norm` | |

Coverage both ways: the 1412 backbone + 348 mmproj tensors map onto every
HF checkpoint tensor except the FP8 `*_scale_inv` (folded into the ggml
blocks by llama.cpp's converter).

## Tensors served dense

vLLM builds these modules without the GGUF quant method; their Q8_0 GGUF
tensors are dequantized on the CPU while streaming. Sizes for the whole
model (45 trunk layers; NextN separately):

| Tensors | Why dense | GGUF | Dense | Extra |
|---|---|---|---|---|
| `hc_{attn,ffn}_fn` x 90, `[24, 16384]` | fp32 `nn.Parameter` (TileLang / FlashInfer mHC) | 35.9 MiB Q8_0 | 135.0 MiB F32 | +99.1 MiB |
| `kv_b_proj` x 11, `[32768, 512]` | `attn_k_b`'s Q8_0 blocks run along `qk_nope`, not `kv_b_proj`'s input dim, so it cannot be repacked without requantizing; W_UK / W_UV are derived from it in BF16 anyway | 187.0 MiB | 352.0 MiB BF16 | +165.0 MiB |
| `indexer.wk` x 11, `[128, 4096]` | `bf16_linear`, a storage view into the fused BF16 `wk_weights_proj` | 5.8 MiB | 11.0 MiB | +5.2 MiB |
| `index_kpool_compress_gate` x 11, `[128, 4096]` | plain `nn.Parameter` (`F.linear`) | 5.8 MiB | 11.0 MiB | +5.2 MiB |
| NextN: `eh_proj` `[4096, 8192]`, `kv_b_proj`, `wk`, k-pool gate | `nn.Linear`; as above | 52.0 MiB | 98.0 MiB | +46.0 MiB |

Trunk total: +274.5 MiB over the GGUF bytes (509 MiB dense). Per pipeline
rank with the default 15/15/15 split: 147 MiB dense on rank 0 (3 DSA
layers), 181 MiB on ranks 1 and 2 (4 DSA layers each).

Already dense in the GGUF (F32) and dense in the model: router
`ffn_gate_inp`, `exp_probs_b`, `indexer.proj` (`weights_proj`), the k-pool
`ape`, KDA `ssm_a` / `ssm_dt` / convs, all norms; the vision tower
(mmproj BF16/F32; built with `quant_config=None`). Served packed with their
GGUF type: embeddings (Q8_0), LM head (Q6_K), KDA projections, MLA
`q_a`/`kv_a`/`q_b`/`o_proj`, indexer `wq_b`, dense and shared-expert MLPs
(Q8_0), routed experts (IQ3_S / IQ4_XS / Q6_K; NextN Q3_K / Q4_K).

## Pipeline parallelism

`vllm_gguf_plugin/pipeline.py` is model-independent: `PipelineStage` (rank,
world size, layer range), `current_stage(num_layers)` (vLLM's
`get_pp_indices` for the live PP group; a single stage without distributed
state) and `keep_for_stage(name, stage, num_layers, tied_embeddings,
keep_extra_blocks)`. An adapter applies it to its name map; the iterator
then never reads the dropped tensors. Only this adapter uses it so far.

## Files

| File | Role | Key exports |
|---|---|---|
| `weights_adapter/glm5next/metadata.py` | GGUF metadata, layer kinds, config and mmproj validation | `Glm5NextGGUFMetadata`, `LayerKind`, `validate_glm5next_config`, `validate_glm5next_vision_config`, `Glm5NextConfigMismatch`, `read_gguf_kv` |
| `weights_adapter/glm5next/names.py` | exact GGUF -> HF tables per layer kind | `glm5next_targets`, `TensorTarget`, `Conversion`, `UnmappedTensorsError` |
| `weights_adapter/glm5next/weights.py` | per-rank plan and the weight stream | `build_load_plan`, `Glm5NextLoadPlan`, `glm5next_weights`, `rebuild_kv_b`, `merge_patch_embed`, `dequantize` |
| `weights_adapter/glm5next/adapter.py` | `BaseGGUFWeightsAdapter` hooks | `Glm5NextGGUFAdapter`, `GLM5NEXT_ARCHITECTURES` |
| `pipeline.py` | per-rank tensor selection | `PipelineStage`, `current_stage`, `keep_for_stage`, `gguf_block_index` |
| `config_parser.py` | `_CONFIG_REPOS["glm5-next"]` (and legacy `glm5next`) | |
| `scripts/glm5next_fixtures.py` | regenerates the test fixtures by HTTP range reads | |
| `tests/fixtures/glm5next/` | headers of both repos, config, sampled tensor bytes | |
| `tests/test_glm5next_{names,transforms,config}.py`, `tests/test_gguf_pipeline_stage.py` | tests (CPU) | |

## Invariants

- Every GGUF tensor maps to exactly one target, or the load fails
  (`UnmappedTensorsError`); KDA and DSA names are looked up only in their
  kind's table.
- A tensor whose module vLLM builds unquantized never carries a
  `weight_type` companion; every other packed tensor does (per expert for
  routed experts).
- `attn_k_b` and `attn_v_b` of a layer are both selected or neither; the
  stream fails if it ends with half of a `kv_b_proj` or patch embedding, or
  with a `weight_type` whose tensor never came.
- A rank selects exactly the layers vLLM's `make_layers` builds on it
  (same `get_pp_indices`); the main model never reads `blk.45`.
- The HF config and GGUF metadata agree on every stored key before the
  model is built.

## Verification

CPU tests check names and shapes against both repos' real headers, and each
conversion numerically against real bytes (range reads, fixtures):
Q8_0 vs BF16/FP8 rel. err. 5.3e-3 - 6.1e-3, IQ4_XS experts cos 0.997, IQ3_S
0.991, Q4_K (NextN) 0.997, Q6_K head 1.8e-2; F32/BF16 tensors (incl. the
whole vision tower sample, `A_log`, the conv, the patch embedding) exact;
`kv_b_proj` rebuilt rel. 5e-3 on heads 0 and 63. Not verified here: the
model's forward on a GPU with these weights, and the MTP draft through the
GGUF loader.
