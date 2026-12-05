# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash expert specs for UVA offload: the adapter's stream names for
routed experts (``…mlp.experts.<proj>.weight``, no expert index) must still
yield one spec per MoE layer of the rank, with the real per-layer types."""

import pytest
from gguf import GGMLQuantizationType as T

from vllm_gguf_plugin.pipeline import PipelineStage
from vllm_gguf_plugin.quantization.moe_expert_spec import (
    GGUFTensorInfo,
    build_moe_expert_specs,
)
from vllm_gguf_plugin.weights_adapter.glm5next import Glm5NextGGUFMetadata
from vllm_gguf_plugin.weights_adapter.glm5next.adapter import expert_spec_name_map
from vllm_gguf_plugin.weights_adapter.glm5next.weights import build_load_plan

from .glm5next_fixtures import metadata_kv, tensors

pytestmark = [pytest.mark.cpu]

LM = "model.language_model.layers."


def _infos() -> list[GGUFTensorInfo]:
    # fixtures hold torch-order shapes; tensor infos are in ggml order
    return [
        GGUFTensorInfo(name, int(t), tuple(reversed(shape)))
        for name, (t, shape) in tensors("ud_iq4_xs").items()
    ]


def _specs(stage: PipelineStage | None = None):
    meta = Glm5NextGGUFMetadata.from_kv(metadata_kv())
    types = {n: t for n, (t, _) in tensors("ud_iq4_xs").items()}
    plan = build_load_plan(types, meta, stage=stage, include_vision=False)
    return build_moe_expert_specs(_infos(), expert_spec_name_map(plan.name_map))


def test_stream_names_alone_yield_no_specs():
    meta = Glm5NextGGUFMetadata.from_kv(metadata_kv())
    types = {n: t for n, (t, _) in tensors("ud_iq4_xs").items()}
    plan = build_load_plan(types, meta, include_vision=False)
    assert build_moe_expert_specs(_infos(), plan.name_map) == {}


def test_every_trunk_moe_layer_gets_a_spec():
    assert set(_specs()) == {f"{LM}{i}.mlp.experts" for i in range(3, 45)}


@pytest.mark.parametrize(
    ("layer", "w13", "w2"),
    [
        (3, T.IQ3_S, T.IQ4_XS),
        (11, T.IQ4_XS, T.Q6_K),
        (12, T.IQ3_S, T.Q6_K),
        (44, T.IQ3_S, T.Q6_K),
    ],
)
def test_per_layer_types(layer, w13, w2):
    spec = _specs()[f"{LM}{layer}.mlp.experts"]
    assert spec.w13.ggml_type == int(w13)
    assert spec.w2.ggml_type == int(w2)
    assert spec.w13.num_experts == spec.w2.num_experts == 288


def test_pipeline_rank_gets_only_its_layers():
    stage = PipelineStage(rank=1, world_size=3, layers=range(15, 30))
    assert {int(k.split(".")[3]) for k in _specs(stage)} == set(range(15, 30))
