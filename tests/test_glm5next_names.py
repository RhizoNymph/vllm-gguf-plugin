# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash (ggml ``glm5-next``) GGUF -> HF ``Glm5NextForConditionalGeneration``
names, against the real tensor lists of unsloth's UD-IQ4_XS + mmproj-BF16 and
the HF checkpoint ``zai-org/GLM-5.3-Flash`` (see ``glm5next_fixtures.py``)."""

import pytest
import torch

from vllm_gguf_plugin.weights_adapter.glm5next import (
    Conversion,
    Glm5NextGGUFMetadata,
    LayerKind,
    UnmappedTensorsError,
    glm5next_targets,
    rebuild_kv_b,
)

from .glm5next_fixtures import (
    DENSE,
    backbone_and_mmproj,
    hf_shapes,
    metadata_kv,
    tensors,
)

pytestmark = [pytest.mark.cpu]

LM = "model.language_model."
KDA_LAYERS = [i for i in range(45) if i % 4 != 3]
DSA_LAYERS = [i for i in range(45) if i % 4 == 3]


@pytest.fixture(scope="module")
def meta():
    return Glm5NextGGUFMetadata.from_kv(metadata_kv())


@pytest.fixture(scope="module")
def targets(meta):
    return glm5next_targets(backbone_and_mmproj(), meta)


def test_layer_kinds_come_from_the_metadata(meta):
    kinds = meta.layer_kinds
    assert len(kinds) == 46
    assert [i for i, k in enumerate(kinds) if k is LayerKind.KDA] == KDA_LAYERS
    assert [i for i, k in enumerate(kinds) if k is LayerKind.DSA] == DSA_LAYERS
    assert kinds[45] is LayerKind.NEXTN
    assert meta.num_trunk_layers == 45


def test_the_real_tensor_lists_have_the_researched_sizes():
    assert len(tensors("ud_iq4_xs")) == 1412
    assert len(tensors("mmproj_bf16")) == 348


def test_every_tensor_is_mapped(targets):
    assert set(targets) == set(backbone_and_mmproj())


def test_mapping_covers_the_hf_checkpoint_exactly(targets):
    produced = {t.hf_name for t in targets.values()}
    assert produced == set(hf_shapes())


def test_stream_names_are_unique(targets):
    stream = [t.stream_name for t in targets.values()]
    assert len(stream) == len(set(stream))


def _final_shape(target, shape):
    match target.conversion:
        case Conversion.EXPERTS:
            return shape[1:]
        case Conversion.CONV:
            return (shape[0], 1, shape[-1])
        case Conversion.PATCH_EMBED_T0 | Conversion.PATCH_EMBED_T1:
            return (shape[0], shape[1], 2, *shape[2:])
        case _:
            return shape


def test_shapes_match_the_hf_checkpoint(targets):
    hf = hf_shapes()
    gguf = backbone_and_mmproj()
    for name, target in targets.items():
        if target.conversion in (Conversion.KV_B_K, Conversion.KV_B_V):
            continue
        dtype, shape, count = hf[target.hf_name]
        assert _final_shape(target, gguf[name][1]) == shape, name
        expected_count = 288 if target.conversion is Conversion.EXPERTS else 1
        assert count == expected_count, name


@pytest.mark.parametrize("layer", [3, 43, 45])
def test_kv_b_rebuilt_from_k_b_and_v_b_has_the_hf_shape(layer):
    gguf = tensors("ud_iq4_xs")
    k_b = torch.zeros(gguf[f"blk.{layer}.attn_k_b.weight"][1])
    v_b = torch.zeros(gguf[f"blk.{layer}.attn_v_b.weight"][1])
    _, shape, _ = hf_shapes()[f"{LM}layers.{layer}.self_attn.kv_b_proj.weight"]
    assert tuple(rebuild_kv_b(k_b, v_b).shape) == shape


@pytest.mark.parametrize(
    ("gguf_name", "hf_name"),
    [
        # names shared by KDA and MLA layers resolve by layer kind
        ("blk.0.attn_q.weight", "layers.0.self_attn.q_proj.weight"),
        ("blk.0.attn_output.weight", "layers.0.self_attn.o_proj.weight"),
        ("blk.3.attn_output.weight", "layers.3.self_attn.o_proj.weight"),
        ("blk.3.attn_q_a.weight", "layers.3.self_attn.q_a_proj.weight"),
        ("blk.0.ssm_norm.weight", "layers.0.self_attn.o_norm.weight"),
        ("blk.0.ssm_beta.weight", "layers.0.self_attn.b_proj.weight"),
        ("blk.0.ssm_a", "layers.0.self_attn.A_log"),
        ("blk.0.ssm_dt.bias", "layers.0.self_attn.dt_bias"),
        ("blk.0.ssm_conv1d_v.weight", "layers.0.self_attn.v_conv1d.weight"),
        ("blk.0.hc_ffn_fn.weight", "layers.0.hc_ffn_fn"),
        ("blk.44.hc_attn_scale.weight", "layers.44.hc_attn_scale"),
        ("blk.0.ffn_gate.weight", "layers.0.mlp.gate_proj.weight"),
        ("blk.3.indexer.proj.weight", "layers.3.self_attn.indexer.weights_proj.weight"),
        ("blk.3.indexer.attn_k.weight", "layers.3.self_attn.indexer.wk.weight"),
        ("blk.3.indexer.attn_q_b.weight", "layers.3.self_attn.indexer.wq_b.weight"),
        (
            "blk.3.indexer_compressor_gate.weight",
            "layers.3.self_attn.indexer.index_kpool_compress_gate",
        ),
        ("blk.3.ffn_gate_inp.weight", "layers.3.mlp.gate.weight"),
        ("blk.3.exp_probs_b.bias", "layers.3.mlp.gate.e_score_correction_bias"),
        ("blk.3.ffn_down_exps.weight", "layers.3.mlp.experts.{e}.down_proj.weight"),
        ("blk.3.ffn_up_shexp.weight", "layers.3.mlp.shared_experts.up_proj.weight"),
        ("blk.3.attn_k_b.weight", "layers.3.self_attn.kv_b_proj.weight"),
        ("blk.45.nextn.shared_head_norm.weight", "layers.45.shared_head.norm.weight"),
        ("blk.45.attn_norm.weight", "layers.45.input_layernorm.weight"),
    ],
)
def test_layer_names(targets, gguf_name, hf_name):
    assert targets[gguf_name].hf_name == LM + hf_name


@pytest.mark.parametrize(
    ("gguf_name", "hf_name"),
    [
        ("token_embd.weight", LM + "embed_tokens.weight"),
        ("output_norm.weight", LM + "norm.weight"),
        ("output.weight", "lm_head.weight"),
        ("v.patch_embd.weight.1", "model.visual.patch_embed.proj.weight"),
        ("v.blk.7.attn_out.bias", "model.visual.blocks.7.attn.proj.bias"),
        ("v.blk.7.ln2.weight", "model.visual.blocks.7.norm2.weight"),
        ("mm.patch_merger.bias", "model.visual.downsample.bias"),
        ("mm.model.fc.weight", "model.visual.merger.proj.weight"),
        ("mm.post_norm.weight", "model.visual.merger.post_projection_norm.weight"),
    ],
)
def test_global_and_vision_names(targets, gguf_name, hf_name):
    assert targets[gguf_name].hf_name == hf_name


@pytest.mark.parametrize(
    "name",
    [
        "blk.0.attn_q_a.weight",  # MLA tensor on a KDA layer
        "blk.3.ssm_a",  # KDA tensor on an MLA layer
        "blk.45.hc_attn_fn.weight",  # the NextN block has no mHC
        "blk.0.nextn.eh_proj.weight",  # NextN tensor on a trunk layer
        "blk.0.ffn_gate_exps.weight",  # layers 0-2 are dense
        "blk.3.ffn_gate.weight",  # layers 3+ are MoE
        "blk.46.attn_norm.weight",  # past block_count
        "blk.0.attn_norm",  # missing suffix
        "blk.x.attn_norm.weight",
        "token_embd.bias",
        "v.blk.24.ln1.weight",  # past the vision depth
        "mm.0.weight",
    ],
)
def test_unknown_tensors_raise(meta, name):
    with pytest.raises(UnmappedTensorsError, match="glm5-next"):
        glm5next_targets([name], meta, vision_depth=24)


def test_unmapped_error_lists_every_tensor(meta):
    with pytest.raises(UnmappedTensorsError) as info:
        glm5next_targets(["a", "blk.0.b", "blk.3.attn_q_a.weight"], meta)
    assert info.value.names == ("a", "blk.0.b")


# ---------------------------------------------------------------------------
# What the fork's model builds unquantized (vllm/models/glm5next in the fork,
# feat/integration). A GGUF-quantized tensor for one of these must be
# dequantized on load; every other quantized tensor is served packed.

# hf name suffix -> dtype the model's parameter has (None: model dtype)
UNQUANTIZED_IN_MODEL = {
    # mHC: nn.Parameter float32 (common/model.py, Glm5NextDecoderLayer)
    ".hc_attn_fn": torch.float32,
    ".hc_ffn_fn": torch.float32,
    # indexer: wk via bf16_linear, weights_proj plain ReplicatedLinear,
    # index_kpool_compress_gate an nn.Parameter (common/attention.py)
    ".indexer.wk.weight": None,
    ".indexer.weights_proj.weight": None,
    ".indexer.index_kpool_compress_gate": None,
    # kv_b_proj: kept dense BF16 by the adapter (W_UK / W_UV are derived
    # from it after loading; the k half cannot stay Q8_0, see the docs)
    ".self_attn.kv_b_proj.weight": None,
    # MTP: eh_proj is a plain nn.Linear (common/mtp.py)
    ".eh_proj.weight": None,
}


def _is_unquantized_in_model(hf_name):
    return hf_name.startswith("model.visual.") or any(
        hf_name.endswith(suffix) for suffix in UNQUANTIZED_IN_MODEL
    )


def test_quantized_tensors_of_unquantized_modules_are_dequantized(targets):
    gguf = backbone_and_mmproj()
    for name, target in targets.items():
        qtype = gguf[name][0]
        if qtype in DENSE:
            continue
        if _is_unquantized_in_model(target.hf_name):
            assert target.conversion in (
                Conversion.DEQUANT_F32,
                Conversion.DEQUANT_BF16,
                Conversion.KV_B_K,
                Conversion.KV_B_V,
            ), name
        else:
            assert target.conversion in (Conversion.NONE, Conversion.EXPERTS), name


def test_hc_fn_is_dequantized_to_float32(targets):
    for layer in range(45):
        for branch in ("attn", "ffn"):
            target = targets[f"blk.{layer}.hc_{branch}_fn.weight"]
            assert target.conversion is Conversion.DEQUANT_F32


def test_every_quant_type_of_the_file_is_known():
    types = {qtype for qtype, _ in backbone_and_mmproj().values()}
    names = {t.name for t in types}
    assert names == {"F32", "BF16", "Q8_0", "Q6_K", "IQ3_S", "IQ4_XS", "Q3_K", "Q4_K"}
