# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B MTP block (``blk.40``) GGUF -> vLLM ``Qwen4ExpMTP`` draft.

llama.cpp writes the draft's two input projections as one tensor,
``nextn.eh_proj = [fc_embedding | fc_hidden]`` along the input columns, and
stores the Gemma norms with ``+1`` folded in. Fixtures are the header-only
extracts used by ``test_qwen4_moe_adapter.py``.
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType
from gguf.quants import dequantize, quantize
from transformers import Qwen4ExpConfig

from vllm_gguf_plugin.weights_adapter import (
    Qwen4ExpMtpGGUFAdapter,
    get_adapter_architecture,
    get_weights_adapter,
)
from vllm_gguf_plugin.weights_adapter.qwen4_exp import (
    Qwen4ExpGGUFMetadata,
    qwen4exp_mtp_name_map,
)

pytestmark = [pytest.mark.cpu]

FIXTURES = Path(__file__).parent / "fixtures" / "qwen4_moe"


def _json(name):
    return json.loads((FIXTURES / name).read_text())


TENSORS = {n: (t, tuple(s)) for n, t, s in _json("ud_q4_k_xl.tensors.json")}
HF_SHAPES = {k: tuple(v[1]) for k, v in _json("hf_checkpoint_shapes.json").items()}


def _metadata():
    return Qwen4ExpGGUFMetadata.from_kv(_json("ud_q4_k_xl.metadata.json"))


def _mtp_hf_config():
    config = _json("config.json")
    for section in ("text", "vision"):
        config[f"{section}_config"]["model_type"] = f"qwen4_exp_{section}"
    config["model_type"] = "qwen4_exp"
    hf = Qwen4ExpConfig.from_dict(config)
    hf.model_type = "qwen4_exp_mtp"
    return hf


def _fold(name: str) -> str:
    name = re.sub(r"\.(layers|blocks)\.\d+\.", r".\1.N.", name)
    return re.sub(r"\.experts\.\d+\.", ".experts.", name)


def test_mtp_config_selects_the_mtp_adapter():
    config = _mtp_hf_config()
    assert isinstance(get_weights_adapter(config), Qwen4ExpMtpGGUFAdapter)
    assert get_adapter_architecture(config) == "Qwen4ExpMTP"


def test_every_mtp_tensor_and_the_embedding_are_mapped():
    name_map = qwen4exp_mtp_name_map(list(TENSORS), _metadata())
    mtp = {n for n in TENSORS if n.startswith("blk.40.")}
    assert set(name_map) == mtp | {"token_embd.weight"}
    assert "output.weight" not in name_map


def test_mtp_names_keep_the_block_prefix_and_exist_in_the_checkpoint():
    name_map = qwen4exp_mtp_name_map(list(TENSORS), _metadata())
    synthesized = {
        "mtp.layers.N.self_attn.indexer.index_q_proj.weight",
        "mtp.layers.N.self_attn.indexer.index_k_proj.weight",
        "mtp.layers.N.mlp.experts.gate_proj.weight",
        "mtp.layers.N.mlp.experts.up_proj.weight",
        "mtp.layers.N.mlp.experts.down_proj.weight",
        "mtp.layers.N.attn_hyper_connection.input_mix_weight_down_inject.weight",
        "mtp.layers.N.mlp_hyper_connection.input_mix_weight_down_inject.weight",
        "mtp.fc_embedding_hidden.weight",
        "embed_tokens.weight",
    }
    missing = set()
    for gguf_name, hf_name in name_map.items():
        if gguf_name.startswith("blk.40.") and ".nextn." not in gguf_name:
            assert hf_name.startswith("mtp.layers.40."), hf_name
        folded = _fold(hf_name)
        if folded not in HF_SHAPES and folded not in synthesized:
            missing.add(folded)
    assert not missing


class _TextCfg(SimpleNamespace):
    def get_text_config(self):
        return self


def _small_model_config(hidden=256):
    text = _TextCfg(
        model_type="qwen4_exp_text",
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=2,
        linear_value_head_dim=2,
        split_ngram_parts=4,
        hc_count=4,
        num_hidden_layers=40,
        hidden_size=hidden,
    )
    root = SimpleNamespace(
        model_type="qwen4_exp_mtp", get_text_config=lambda: text
    )
    return SimpleNamespace(hf_config=root)


def _run(weights, hidden=256):
    adapter = Qwen4ExpMtpGGUFAdapter()
    adapter.metadata = _metadata()
    return list(adapter.transform_weights(iter(weights), _small_model_config(hidden)))


@pytest.mark.parametrize("qtype", [GGMLQuantizationType.Q8_0, GGMLQuantizationType.Q4_0])
def test_eh_proj_splits_columns_into_embedding_then_hidden(qtype):
    hidden = 256
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((8, hidden)).astype(np.float32)
    hid = rng.standard_normal((8, hidden)).astype(np.float32)
    packed = torch.from_numpy(quantize(np.concatenate([emb, hid], axis=1), qtype))
    got = dict(
        _run(
            [
                ("mtp.fc_embedding_hidden.weight_type", torch.tensor(int(qtype))),
                ("mtp.fc_embedding_hidden.weight", packed),
            ],
            hidden,
        )
    )
    assert set(got) == {
        "mtp.fc_embedding.weight_type",
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight_type",
        "mtp.fc_hidden.weight",
    }
    assert int(got["mtp.fc_hidden.weight_type"]) == int(qtype)
    for name, ref in (("mtp.fc_embedding.weight", emb), ("mtp.fc_hidden.weight", hid)):
        values = dequantize(got[name].numpy(), qtype)
        ref_q = dequantize(quantize(ref, qtype), qtype)
        np.testing.assert_allclose(values, ref_q, atol=1e-6)


def test_k_quant_eh_proj_splits_at_the_super_block_boundary():
    # Q5_K: 256-value super-blocks of 176 bytes; hidden 512 -> 2 blocks per half.
    packed = torch.arange(3 * 4 * 176, dtype=torch.int64).remainder(251).to(torch.uint8)
    packed = packed.reshape(3, 4 * 176)
    got = dict(
        _run(
            [
                (
                    "mtp.fc_embedding_hidden.weight_type",
                    torch.tensor(int(GGMLQuantizationType.Q5_K)),
                ),
                ("mtp.fc_embedding_hidden.weight", packed),
            ],
            hidden=512,
        )
    )
    torch.testing.assert_close(got["mtp.fc_embedding.weight"], packed[:, : 2 * 176])
    torch.testing.assert_close(got["mtp.fc_hidden.weight"], packed[:, 2 * 176 :])


def test_pre_fc_norms_lose_the_folded_one_and_layer_moves_to_zero():
    norm = torch.full((256,), 1.25)
    got = dict(
        _run(
            [
                ("mtp.pre_fc_norm_embedding.weight", norm),
                ("mtp.pre_fc_norm_hidden.weight", norm),
                ("mtp.hyper_connection_mixer.hc_norm.weight", norm),
                ("mtp.layers.40.self_attn.q_norm.weight", norm),
            ]
        )
    )
    for name in (
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
    ):
        torch.testing.assert_close(got[name], torch.full((256,), 0.25))


def test_eh_proj_with_a_block_that_does_not_divide_hidden_is_an_error():
    packed = torch.zeros((2, 2 * 9 * 34), dtype=torch.uint8)
    with pytest.raises(ValueError, match="do not split"):
        _run(
            [
                (
                    "mtp.fc_embedding_hidden.weight_type",
                    torch.tensor(int(GGMLQuantizationType.Q5_K)),
                ),
                ("mtp.fc_embedding_hidden.weight", packed),
            ],
            hidden=288,
        )
