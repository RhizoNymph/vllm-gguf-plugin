# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B (HF ``qwen4_moe``, ggml ``qwen4exp``) GGUF -> vLLM Qwen4Exp.

Newer llama.cpp converters write three pairs of matmuls that read the same
input as one tensor, ``[a | b]`` along the output rows:
``attn_qkv_gate`` = ``[attn_qkv | attn_gate]`` and ``ssm_beta_alpha`` =
``[ssm_beta | ssm_alpha]`` (linear-attention layers), and
``hc_{attn,ffn}_down_inject`` = ``[hc_*_down | hc_*_inject]`` (every layer).
The files also carry the MTP block (``blk.40``) in the main shard.

The fixtures under ``fixtures/qwen4_moe`` are header-only extracts of
unsloth's UD-Q4_K_XL shards, the Qwen/Qwen4-35B-A3B ``config.json`` and the
HF checkpoint's tensor names and shapes (layer indices folded to ``N``).
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType
from gguf.quants import quantize
from transformers import Qwen4ExpConfig

from vllm_gguf_plugin.weights_adapter import get_adapter_architecture
from vllm_gguf_plugin.weights_adapter.qwen4_exp import (
    Qwen4ExpGGUFAdapter,
    Qwen4ExpGGUFMetadata,
    qwen4exp_name_map,
    validate_qwen4exp_config,
)

pytestmark = [pytest.mark.cpu]

FIXTURES = Path(__file__).parent / "fixtures" / "qwen4_moe"


def _json(name):
    return json.loads((FIXTURES / name).read_text())


TENSORS = {n: (t, tuple(s)) for n, t, s in _json("ud_q4_k_xl.tensors.json")}
HF_SHAPES = {k: tuple(v[1]) for k, v in _json("hf_checkpoint_shapes.json").items()}


def _metadata():
    return Qwen4ExpGGUFMetadata.from_kv(_json("ud_q4_k_xl.metadata.json"))


def _hf_config():
    """The config vLLM's HFConfigParser builds from a ``qwen4_moe`` repo."""
    config = _json("config.json")
    for section in ("text", "vision"):
        config[f"{section}_config"]["model_type"] = f"qwen4_exp_{section}"
    config["model_type"] = "qwen4_exp"
    return Qwen4ExpConfig.from_dict(config)


def _fold(name: str) -> str:
    name = re.sub(r"\.(layers|blocks)\.\d+\.", r".\1.N.", name)
    return re.sub(r"\.experts\.\d+\.", ".experts.", name)


# --------------------------------------------------------------------- config


def test_real_metadata_matches_the_official_config():
    validate_qwen4exp_config(_metadata(), _hf_config().get_text_config())


def test_qwen4_moe_architecture_is_kept():
    """The Qwen4 MoE architecture selects vLLM's qwen4 tokenizer mode, so the
    adapter must not rename it to Qwen4Exp."""
    config = _hf_config()
    assert config.architectures == ["Qwen4MoeForConditionalGeneration"]
    assert Qwen4ExpGGUFAdapter.matches(config)
    assert get_adapter_architecture(config) == "Qwen4MoeForConditionalGeneration"


def test_qwen38_architecture_is_unchanged():
    config = _hf_config()
    config.architectures = ["Qwen4ExpForConditionalGeneration"]
    assert get_adapter_architecture(config) == "Qwen4ExpForConditionalGeneration"
    assert get_adapter_architecture(config.get_text_config()) == "Qwen4ExpForCausalLM"


# ---------------------------------------------------------------------- names


def _name_map(multimodal=True):
    return qwen4exp_name_map(list(TENSORS), _metadata(), multimodal)


def test_every_backbone_tensor_is_mapped_and_mtp_is_skipped():
    name_map = _name_map()
    mtp = {n for n in TENSORS if n.startswith("blk.40.")}
    assert mtp, "fixture lost the MTP block"
    assert set(name_map) == set(TENSORS) - mtp


# Placeholders the adapter splits into two HF tensors before loading.
_FUSED = {
    "linear_attn.in_proj_qkv_gate.weight": (
        "linear_attn.in_proj_qkv.weight",
        "linear_attn.in_proj_z.weight",
    ),
    "linear_attn.in_proj_beta_alpha.weight": (
        "linear_attn.in_proj_b.weight",
        "linear_attn.in_proj_a.weight",
    ),
    "attn_hyper_connection.input_mix_weight_down_inject.weight": (
        "attn_hyper_connection.input_mix_weight_down.weight",
        "attn_hyper_connection.block_inject_weight.weight",
    ),
    "mlp_hyper_connection.input_mix_weight_down_inject.weight": (
        "mlp_hyper_connection.input_mix_weight_down.weight",
        "mlp_hyper_connection.block_inject_weight.weight",
    ),
}


def _split_targets(hf_name):
    for placeholder, halves in _FUSED.items():
        if hf_name.endswith(placeholder):
            base = hf_name.removesuffix(placeholder)
            return [base + h for h in halves]
    return None


def test_fused_tensors_split_into_checkpoint_shapes():
    name_map = _name_map()
    seen = set()
    for gguf_name, hf_name in name_map.items():
        halves = _split_targets(hf_name)
        if halves is None:
            continue
        seen.add(gguf_name.split(".", 2)[2])
        rows = TENSORS[gguf_name][1][0]
        shapes = [HF_SHAPES[_fold(h)] for h in halves]
        assert rows == sum(s[0] for s in shapes), gguf_name
        assert all(TENSORS[gguf_name][1][1] == s[1] for s in shapes), gguf_name
    assert seen == {
        "attn_qkv_gate.weight",
        "ssm_beta_alpha.weight",
        "hc_attn_down_inject.weight",
        "hc_ffn_down_inject.weight",
    }


def test_mapped_names_exist_in_the_hf_checkpoint():
    synthesized = {
        "model.language_model.layers.N.self_attn.indexer.index_q_proj.weight",
        "model.language_model.layers.N.self_attn.indexer.index_k_proj.weight",
        "model.language_model.layers.N.ple.ple_embedding.ngram_embedding.weight",
        "model.language_model.layers.N.mlp.experts.gate_proj.weight",
        "model.language_model.layers.N.mlp.experts.up_proj.weight",
        "model.language_model.layers.N.mlp.experts.down_proj.weight",
    }
    missing = set()
    for hf_name in _name_map().values():
        targets = _split_targets(hf_name) or [hf_name]
        for target in targets:
            folded = _fold(target)
            if folded not in HF_SHAPES and folded not in synthesized:
                missing.add(folded)
    assert not missing


def test_ple_table_lands_on_hf_layer_one():
    name_map = _name_map()
    assert name_map["per_layer_token_embd.weight"] == (
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    )


# ----------------------------------------------------------------- transforms


class _TextCfg(SimpleNamespace):
    def get_text_config(self):
        return self


# 2 key heads x 2 value heads per key head, head dims 2: qkv rows 4+4+8.
def _small_model_config():
    text = _TextCfg(
        model_type="qwen4_exp_text",
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=2,
        linear_value_head_dim=2,
        split_ngram_parts=4,
        hc_count=4,
    )
    root = SimpleNamespace(
        model_type="qwen4_exp",
        vision_config=SimpleNamespace(temporal_patch_size=2),
        get_text_config=lambda: text,
    )
    return SimpleNamespace(hf_config=root)


_PLE_CONSTANTS = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
P = "model.language_model.layers.0."


def _run(weights):
    adapter = Qwen4ExpGGUFAdapter()
    adapter.metadata = _metadata()
    out = adapter.transform_weights(iter(weights), _small_model_config())
    return [(n, w) for n, w in out if not n.endswith(_PLE_CONSTANTS)]


def _q8(rows, cols, seed=0):
    data = np.random.default_rng(seed).standard_normal((rows, cols)).astype(np.float32)
    return data, torch.from_numpy(quantize(data, GGMLQuantizationType.Q8_0))


def _ggml_tiled(rows: torch.Tensor, head_dim: int) -> torch.Tensor:
    """HF grouped value heads -> ggml tiled order (2 key heads, ratio 2)."""
    return rows.reshape(2, 2, head_dim, -1).transpose(0, 1).reshape(rows.shape)


def test_packed_qkv_gate_splits_rows_and_keeps_its_type():
    qkv_hf = torch.arange(16 * 32, dtype=torch.uint8).reshape(16, 32)
    z_hf = (torch.arange(8 * 32, dtype=torch.int32) + 7).to(torch.uint8).reshape(8, 32)
    qkv_ggml = torch.cat([qkv_hf[:8], _ggml_tiled(qkv_hf[8:], 2)])
    fused = torch.cat([qkv_ggml, _ggml_tiled(z_hf, 2)])
    qtype = torch.tensor(GGMLQuantizationType.Q8_0)
    out = _run(
        [
            (P + "linear_attn.in_proj_qkv_gate.weight_type", qtype),
            (P + "linear_attn.in_proj_qkv_gate.weight", fused),
        ]
    )
    names = [n for n, _ in out]
    assert names == [
        P + "linear_attn.in_proj_qkv.weight_type",
        P + "linear_attn.in_proj_qkv.weight",
        P + "linear_attn.in_proj_z.weight_type",
        P + "linear_attn.in_proj_z.weight",
    ]
    got = dict(out)
    assert int(got[P + "linear_attn.in_proj_qkv.weight_type"]) == int(qtype)
    torch.testing.assert_close(got[P + "linear_attn.in_proj_qkv.weight"], qkv_hf)
    torch.testing.assert_close(got[P + "linear_attn.in_proj_z.weight"], z_hf)


def test_dense_beta_alpha_splits_b_then_a():
    b_hf = torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8)
    a_hf = -b_hf - 1
    fused = torch.cat([_ggml_tiled(b_hf, 1), _ggml_tiled(a_hf, 1)])
    got = dict(_run([(P + "linear_attn.in_proj_beta_alpha.weight", fused)]))
    assert set(got) == {P + "linear_attn.in_proj_b.weight", P + "linear_attn.in_proj_a.weight"}
    torch.testing.assert_close(got[P + "linear_attn.in_proj_b.weight"], b_hf)
    torch.testing.assert_close(got[P + "linear_attn.in_proj_a.weight"], a_hf)


@pytest.mark.parametrize("branch", ["attn", "mlp"])
def test_hyper_connection_down_inject_is_split_and_dequantized(branch):
    dense, packed = _q8(8 + 4, 64)
    base = P + f"{branch}_hyper_connection."
    got = dict(
        _run(
            [
                (
                    base + "input_mix_weight_down_inject.weight_type",
                    torch.tensor(GGMLQuantizationType.Q8_0),
                ),
                (base + "input_mix_weight_down_inject.weight", packed),
            ]
        )
    )
    assert set(got) == {
        base + "input_mix_weight_down.weight",
        base + "block_inject_weight.weight",
    }
    down = got[base + "input_mix_weight_down.weight"]
    inject = got[base + "block_inject_weight.weight"]
    assert down.dtype == inject.dtype == torch.bfloat16
    assert down.shape == (8, 64) and inject.shape == (4, 64)
    torch.testing.assert_close(
        torch.cat([down, inject]).float(), torch.from_numpy(dense), atol=0.05, rtol=0
    )


def test_unpaired_weight_type_is_an_error():
    with pytest.raises(RuntimeError, match="in_proj_qkv_gate"):
        _run(
            [
                (
                    P + "linear_attn.in_proj_qkv_gate.weight_type",
                    torch.tensor(GGMLQuantizationType.Q8_0),
                )
            ]
        )
