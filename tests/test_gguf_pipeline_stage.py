# SPDX-License-Identifier: Apache-2.0
"""Per-rank tensor selection under pipeline parallelism: a rank reads only
the GGUF tensors of its own layers (``vllm_gguf_plugin.pipeline``), here
with GLM-5.3-Flash's real tensor list."""

import numpy as np
import pytest
from gguf import GGUFWriter

from vllm_gguf_plugin.pipeline import (
    PipelineStage,
    current_stage,
    gguf_block_index,
    keep_for_stage,
)
from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator_multi
from vllm_gguf_plugin.weights_adapter.glm5next import (
    Glm5NextGGUFMetadata,
    build_load_plan,
)

from .glm5next_fixtures import backbone_and_mmproj, metadata_kv

pytestmark = [pytest.mark.cpu]


def _stage(rank, world_size, start, end):
    return PipelineStage(rank=rank, world_size=world_size, layers=range(start, end))


@pytest.mark.parametrize(
    ("name", "index"),
    [
        ("blk.12.attn_q.weight", 12),
        ("blk.0.ssm_a", 0),
        ("blk.45.nextn.eh_proj.weight", 45),
        ("v.blk.3.ln1.weight", None),
        ("token_embd.weight", None),
        ("blk.x.attn_q.weight", None),
    ],
)
def test_block_index(name, index):
    assert gguf_block_index(name) == index


def test_single_stage_keeps_everything():
    stage = PipelineStage.single(45)
    assert stage.is_first and stage.is_last and stage.layers == range(45)
    for name in ("token_embd.weight", "output.weight", "blk.44.attn_norm.weight"):
        assert keep_for_stage(name, stage, num_layers=45)


def test_middle_stage_keeps_only_its_layers():
    stage = _stage(1, 3, 15, 30)
    assert not stage.is_first and not stage.is_last
    keep = lambda n: keep_for_stage(n, stage, num_layers=45)  # noqa: E731
    assert keep("blk.15.attn_norm.weight") and keep("blk.29.ffn_down_exps.weight")
    assert not keep("blk.14.attn_norm.weight") and not keep("blk.30.attn_norm.weight")
    assert not keep("token_embd.weight") and not keep("output.weight")
    assert not keep("output_norm.weight")
    assert not keep("v.blk.0.ln1.weight") and not keep("mm.model.fc.weight")


def test_extra_blocks_past_the_trunk_are_opt_in():
    stage = _stage(2, 3, 30, 45)
    assert not keep_for_stage("blk.45.attn_norm.weight", stage, num_layers=45)
    assert keep_for_stage(
        "blk.45.attn_norm.weight", stage, num_layers=45, keep_extra_blocks=True
    )


def test_tied_embeddings_reach_the_last_stage():
    last = _stage(2, 3, 30, 45)
    assert not keep_for_stage("token_embd.weight", last, num_layers=45)
    assert keep_for_stage(
        "token_embd.weight", last, num_layers=45, tied_embeddings=True
    )
    assert keep_for_stage("output.weight", last, num_layers=45)


def test_current_stage_without_distributed_is_single():
    assert current_stage(45) == PipelineStage.single(45)


@pytest.fixture(scope="module")
def glm_types():
    return {n: t for n, (t, _) in backbone_and_mmproj().items()}


@pytest.fixture(scope="module")
def meta():
    return Glm5NextGGUFMetadata.from_kv(metadata_kv())


def test_glm_plan_on_a_middle_rank(glm_types, meta):
    plan = build_load_plan(glm_types, meta, stage=_stage(1, 3, 15, 30))
    layers = {gguf_block_index(n) for n in plan.name_map}
    assert layers == set(range(15, 30))
    # 15 layers of 45; both halves of every kv_b on this rank
    assert {n for n in plan.name_map if "attn_k_b" in n} == {
        f"blk.{i}.attn_k_b.weight" for i in (15, 19, 23, 27)
    }


def test_glm_plan_on_first_and_last_ranks(glm_types, meta):
    first = build_load_plan(glm_types, meta, stage=_stage(0, 3, 0, 15))
    assert "token_embd.weight" in first.name_map
    assert "output.weight" not in first.name_map
    assert any(n.startswith("v.") for n in first.name_map)
    last = build_load_plan(glm_types, meta, stage=_stage(2, 3, 30, 45))
    assert {"output.weight", "output_norm.weight"} <= set(last.name_map)
    assert "token_embd.weight" not in last.name_map
    assert not any(n.startswith(("v.", "mm.")) for n in last.name_map)
    # the main model never loads the NextN block
    assert not any(n.startswith("blk.45.") for n in last.name_map)


def test_glm_plan_without_vision_tower(glm_types, meta):
    plan = build_load_plan(glm_types, meta, include_vision=False)
    assert not any(n.startswith(("v.", "mm.")) for n in plan.name_map)


def test_glm_mtp_plan_keeps_only_the_nextn_block(glm_types, meta):
    plan = build_load_plan(glm_types, meta, nextn_only=True, include_vision=False)
    assert plan.name_map and all(n.startswith("blk.45.") for n in plan.name_map)


def test_iterator_skips_unselected_tensors_without_reading_them(tmp_path):
    path = tmp_path / "tiny.gguf"
    writer = GGUFWriter(str(path), "glm5-next")
    for layer in range(4):
        writer.add_tensor(
            f"blk.{layer}.attn_norm.weight", np.full(8, layer, np.float32)
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    stage = _stage(1, 2, 2, 4)
    name_map = {
        f"blk.{i}.attn_norm.weight": f"layers.{i}.norm"
        for i in range(4)
        if keep_for_stage(f"blk.{i}.attn_norm.weight", stage, num_layers=4)
    }
    out = list(gguf_quant_weights_iterator_multi([str(path)], name_map))
    assert [n for n, _ in out] == ["layers.2.norm", "layers.3.norm"]
