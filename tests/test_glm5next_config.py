# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash GGUF metadata against the HF config of
``zai-org/GLM-5.3-Flash``, and the adapter's wiring into the plugin."""

import gguf
import pytest

from vllm_gguf_plugin.config_parser import (
    _CONFIG_REPOS,
    _reject_config_from_metadata_only,
)
from vllm_gguf_plugin.weights_adapter import (
    get_adapter_architecture,
    get_weights_adapter,
)
from vllm_gguf_plugin.weights_adapter.glm5next import (
    Glm5NextConfigMismatch,
    Glm5NextGGUFAdapter,
    Glm5NextGGUFMetadata,
    validate_glm5next_config,
    validate_glm5next_vision_config,
)

from .glm5next_fixtures import hf_config, metadata_kv, mmproj_kv

pytestmark = [pytest.mark.cpu]


def _meta(**overrides):
    kv = metadata_kv()
    kv.update(overrides)
    return Glm5NextGGUFMetadata.from_kv(kv)


def test_real_config_matches_the_real_metadata():
    validate_glm5next_config(_meta(), hf_config().text_config)


def test_real_vision_config_matches_the_real_mmproj():
    validate_glm5next_vision_config(mmproj_kv(), hf_config().vision_config)


def test_every_mismatch_is_reported():
    config = hf_config(
        n_routed_experts=256,
        hc_mult=8,
        index_topk=1024,
        routed_scaling_factor=1.0,
        swiglu_limit=7.0,
    ).text_config
    with pytest.raises(Glm5NextConfigMismatch) as info:
        validate_glm5next_config(_meta(), config)
    text = "\n".join(info.value.mismatches)
    for key in (
        "glm5-next.expert_count",
        "glm5-next.hyper_connection.count",
        "glm5-next.attention.indexer.top_k",
        "glm5-next.expert_weights_scale",
        "glm5-next.swiglu_clamp_exp",
        "glm5-next.swiglu_clamp_shexp",
    ):
        assert key in text
    assert len(info.value.mismatches) == 6


def test_layer_pattern_mismatch_is_reported():
    config = hf_config().text_config
    types = list(config.layer_types)
    types[3], types[4] = types[4], types[3]
    config.layer_types = types
    with pytest.raises(Glm5NextConfigMismatch, match="head_count_kv"):
        validate_glm5next_config(_meta(), config)


def test_index_share_mtp_is_compared():
    with pytest.raises(Glm5NextConfigMismatch, match="index_share_mtp"):
        validate_glm5next_config(
            _meta(**{"glm5-next.attention.indexer.index_share_mtp": False}),
            hf_config().text_config,
        )


def test_missing_metadata_is_a_mismatch():
    kv = metadata_kv()
    del kv["glm5-next.kda.head_dim"]
    with pytest.raises(Glm5NextConfigMismatch, match="kda.head_dim: missing"):
        validate_glm5next_config(
            Glm5NextGGUFMetadata.from_kv(kv), hf_config().text_config
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("indexer_types", ["full"] * 44 + ["shared"], "indexer_types"),
        ("index_kpool_always_select_tail", False, "index_kpool_always_select_tail"),
        ("mla_use_nope", False, "mla_use_nope"),
        ("linear_num_heads", 32, "linear_num_heads"),
    ],
)
def test_config_fields_the_gguf_does_not_store_are_checked(field, value, match):
    config = hf_config().text_config
    setattr(config, field, value)
    with pytest.raises(Glm5NextConfigMismatch, match=match):
        validate_glm5next_config(_meta(), config)


def test_vision_mismatch_is_reported():
    config = hf_config().vision_config
    config.depth = 12
    kv = mmproj_kv()
    kv["clip.projector_type"] = "glm4v"
    with pytest.raises(Glm5NextConfigMismatch) as info:
        validate_glm5next_vision_config(kv, config)
    text = "\n".join(info.value.mismatches)
    assert "clip.vision.block_count" in text and "clip.projector_type" in text


def test_unsloth_pre_rename_shard_1_is_rejected_with_a_pointer():
    kv = {
        (
            k.replace("glm5-next.", "glm5next.", 1) if k.startswith("glm5-next.") else k
        ): v
        for k, v in metadata_kv().items()
    }
    kv["general.architecture"] = "glm5next"
    with pytest.raises(ValueError, match="a38483c8"):
        Glm5NextGGUFMetadata.from_kv(kv)


def test_other_architectures_are_rejected():
    with pytest.raises(ValueError, match="glm5-next"):
        Glm5NextGGUFMetadata.from_kv({"general.architecture": "qwen4exp"})


def test_adapter_is_registered_for_the_hf_config():
    config = hf_config()
    assert isinstance(get_weights_adapter(config), Glm5NextGGUFAdapter)
    assert get_adapter_architecture(config) == "Glm5NextForConditionalGeneration"


def test_adapter_marks_kv_b_and_wk_unquantized():
    assert {"kv_b_proj", "indexer.wk"} <= set(
        Glm5NextGGUFAdapter.extra_unquantized_modules
    )


def test_config_must_come_from_the_hf_repo(tmp_path):
    assert _CONFIG_REPOS["glm5-next"] == "zai-org/GLM-5.3-Flash"
    path = tmp_path / "glm.gguf"
    writer = gguf.GGUFWriter(str(path), "glm5-next")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with pytest.raises(RuntimeError, match="zai-org/GLM-5.3-Flash"):
        _reject_config_from_metadata_only(str(path))
