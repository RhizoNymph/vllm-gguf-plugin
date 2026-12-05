"""Expert tensor specs recorded from GGUF tensor infos before the model is built.

GGUF MoE layers allocate their expert parameters from these specs, so the
weight offloader sees real tensors at construction time and can move them to
host memory (see docs/features/gguf_moe_uva_offload.md).
"""

import numpy as np
import pytest
from gguf import GGML_QUANT_SIZES, GGUFWriter
from gguf import GGMLQuantizationType as T
from vllm.model_executor.models.utils import WeightsMapper

from vllm_gguf_plugin.gguf_compat import Q2_0
from vllm_gguf_plugin.quantization.config import GGUFConfig
from vllm_gguf_plugin.quantization.moe_expert_spec import (
    GGUFExpertTensorSpec,
    GGUFMoEExpertSpec,
    GGUFMoESpecError,
    GGUFTensorInfo,
    build_moe_expert_specs,
    read_gguf_tensor_infos,
)

E, H, N = 8, 512, 256


def _row_bytes(ggml_type: int, elements: int) -> int:
    block, size = GGML_QUANT_SIZES[ggml_type]
    return elements // block * size


def _layer(idx: int, gate: int, up: int, down: int) -> list[GGUFTensorInfo]:
    # ggml order: (elements per row, rows, experts)
    return [
        GGUFTensorInfo(f"blk.{idx}.ffn_gate_exps.weight", gate, (H, N, E)),
        GGUFTensorInfo(f"blk.{idx}.ffn_up_exps.weight", up, (H, N, E)),
        GGUFTensorInfo(f"blk.{idx}.ffn_down_exps.weight", down, (N, H, E)),
    ]


def _name_map(idx: int, module: str = "mlp.experts") -> dict[str, str]:
    base = f"model.layers.{idx}.{module}.0"
    return {
        f"blk.{idx}.ffn_gate_exps.weight": f"{base}.gate_proj.weight",
        f"blk.{idx}.ffn_up_exps.weight": f"{base}.up_proj.weight",
        f"blk.{idx}.ffn_down_exps.weight": f"{base}.down_proj.weight",
    }


def test_mixed_gate_up_and_down_types_in_one_layer():
    specs = build_moe_expert_specs(_layer(3, T.IQ3_S, T.IQ3_S, T.IQ4_XS), _name_map(3))

    assert set(specs) == {"model.layers.3.mlp.experts"}
    spec = specs["model.layers.3.mlp.experts"]
    assert spec.w13 == GGUFExpertTensorSpec(
        ggml_type=T.IQ3_S, num_experts=E, rows=2 * N, row_elements=H
    )
    assert spec.w2 == GGUFExpertTensorSpec(
        ggml_type=T.IQ4_XS, num_experts=E, rows=H, row_elements=N
    )
    assert spec.w13.row_bytes == _row_bytes(T.IQ3_S, H)
    assert spec.w2.row_bytes == _row_bytes(T.IQ4_XS, N)


def test_types_may_differ_across_layers():
    infos = _layer(0, T.IQ3_S, T.IQ3_S, T.IQ4_XS) + _layer(1, T.Q4_K, T.Q4_K, T.Q6_K)
    specs = build_moe_expert_specs(infos, _name_map(0) | _name_map(1))

    assert specs["model.layers.0.mlp.experts"].w13.ggml_type == T.IQ3_S
    assert specs["model.layers.0.mlp.experts"].w2.ggml_type == T.IQ4_XS
    assert specs["model.layers.1.mlp.experts"].w13.ggml_type == T.Q4_K
    assert specs["model.layers.1.mlp.experts"].w2.ggml_type == T.Q6_K


def test_mixtral_style_names():
    infos = _layer(2, T.Q4_K, T.Q4_K, T.Q6_K)
    base = "model.layers.2.block_sparse_moe.experts.0"
    name_map = {
        "blk.2.ffn_gate_exps.weight": f"{base}.w1.weight",
        "blk.2.ffn_up_exps.weight": f"{base}.w3.weight",
        "blk.2.ffn_down_exps.weight": f"{base}.w2.weight",
    }

    specs = build_moe_expert_specs(infos, name_map)

    spec = specs["model.layers.2.block_sparse_moe.experts"]
    assert spec.w13.rows == 2 * N
    assert spec.w2.ggml_type == T.Q6_K


def test_fused_gate_up_tensor():
    infos = [
        GGUFTensorInfo("blk.0.ffn_gate_up_exps.weight", T.Q8_0, (H, 2 * N, E)),
        GGUFTensorInfo("blk.0.ffn_down_exps.weight", T.Q8_0, (N, H, E)),
    ]
    name_map = {
        "blk.0.ffn_gate_up_exps.weight": "model.layers.0.experts.0.gate_up_proj.weight",
        "blk.0.ffn_down_exps.weight": "model.layers.0.experts.0.down_proj.weight",
    }

    spec = build_moe_expert_specs(infos, name_map)["model.layers.0.experts"]

    assert spec.w13 == GGUFExpertTensorSpec(T.Q8_0, E, 2 * N, H)


def test_gate_and_up_types_must_match():
    with pytest.raises(GGUFMoESpecError, match="gate and up"):
        build_moe_expert_specs(_layer(0, T.IQ3_S, T.IQ4_XS, T.IQ4_XS), _name_map(0))


def test_gate_and_up_shapes_must_match():
    infos = _layer(0, T.Q4_K, T.Q4_K, T.Q6_K)
    infos[1] = GGUFTensorInfo(infos[1].name, T.Q4_K, (H, N // 2, E))
    with pytest.raises(GGUFMoESpecError, match="gate and up"):
        build_moe_expert_specs(infos, _name_map(0))


def test_expert_counts_must_match():
    infos = _layer(0, T.Q4_K, T.Q4_K, T.Q6_K)
    infos[2] = GGUFTensorInfo(infos[2].name, T.Q6_K, (N, H, E + 1))
    with pytest.raises(GGUFMoESpecError, match="experts"):
        build_moe_expert_specs(infos, _name_map(0))


def test_unquantized_experts_keep_the_lazy_path():
    specs = build_moe_expert_specs(_layer(0, T.BF16, T.BF16, T.BF16), _name_map(0))
    assert specs == {}


def test_incomplete_layer_has_no_spec():
    infos = _layer(0, T.Q4_K, T.Q4_K, T.Q6_K)[:2]
    assert build_moe_expert_specs(infos, _name_map(0)) == {}


def test_q2_0_experts_are_recorded_as_their_q4_0_transcode():
    specs = build_moe_expert_specs(_layer(0, Q2_0, Q2_0, Q2_0), _name_map(0))

    spec = specs["model.layers.0.mlp.experts"]
    assert spec.w13.ggml_type == T.Q4_0
    assert spec.w13.row_bytes == _row_bytes(T.Q4_0, H)
    assert spec.w2.ggml_type == T.Q4_0


def test_unmapped_and_non_expert_tensors_are_ignored():
    infos = _layer(0, T.Q4_K, T.Q4_K, T.Q6_K) + [
        GGUFTensorInfo("blk.0.attn_q.weight", T.Q4_K, (H, H)),
        GGUFTensorInfo("blk.0.ffn_gate_shexp.weight", T.Q8_0, (H, N)),
        GGUFTensorInfo("blk.9.ffn_gate_exps.weight", T.Q4_K, (H, N, E)),
    ]
    name_map = _name_map(0) | {
        "blk.0.attn_q.weight": "model.layers.0.self_attn.q_proj.weight",
        "blk.0.ffn_gate_shexp.weight": (
            "model.layers.0.mlp.shared_experts.gate_proj.weight"
        ),
    }

    assert set(build_moe_expert_specs(infos, name_map)) == {
        "model.layers.0.mlp.experts"
    }


def test_param_shapes_follow_tensor_parallel_split():
    n = 2 * N  # two 256-element blocks per expert row, so TP=2 splits cleanly
    spec = GGUFMoEExpertSpec(
        w13=GGUFExpertTensorSpec(T.IQ3_S, E, 2 * n, H),
        w2=GGUFExpertTensorSpec(T.IQ4_XS, E, H, n),
    )

    assert spec.w13_param_shape(E, n, H, tp_size=1) == (
        E,
        2 * n,
        _row_bytes(T.IQ3_S, H),
    )
    assert spec.w2_param_shape(E, n, H, tp_size=1) == (E, H, _row_bytes(T.IQ4_XS, n))
    # TP splits the intermediate dim: w13 rows and w2 packed columns.
    assert spec.w13_param_shape(E // 2, n // 2, H, tp_size=2) == (
        E // 2,
        n,
        _row_bytes(T.IQ3_S, H),
    )
    assert spec.w2_param_shape(E, n // 2, H, tp_size=2) == (
        E,
        H,
        _row_bytes(T.IQ4_XS, n) // 2,
    )


def test_param_shapes_reject_a_mismatched_model():
    spec = GGUFMoEExpertSpec(
        w13=GGUFExpertTensorSpec(T.IQ3_S, E, 2 * N, H),
        w2=GGUFExpertTensorSpec(T.IQ4_XS, E, H, N),
    )
    with pytest.raises(GGUFMoESpecError, match="hidden"):
        spec.w13_param_shape(E, N, 2 * H, tp_size=1)
    with pytest.raises(GGUFMoESpecError, match="intermediate"):
        spec.w2_param_shape(E, 2 * N, H, tp_size=1)
    # A TP split that cuts through a quant block cannot be represented.
    with pytest.raises(GGUFMoESpecError, match="block"):
        spec.w2_param_shape(E, N // 4, H, tp_size=4)


def test_read_tensor_infos_from_a_gguf_file(tmp_path):
    path = tmp_path / "experts.gguf"
    writer = GGUFWriter(str(path), "llama")
    gate_bytes = _row_bytes(T.IQ3_S, H)
    writer.add_tensor(
        "blk.0.ffn_gate_exps.weight",
        np.zeros((E, N, gate_bytes), dtype=np.uint8),
        raw_dtype=T.IQ3_S,
    )
    writer.add_tensor(
        "blk.0.ffn_down_exps.weight",
        np.zeros((E, H, _row_bytes(T.IQ4_XS, N)), dtype=np.uint8),
        raw_dtype=T.IQ4_XS,
    )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    infos = {info.name: info for info in read_gguf_tensor_infos([str(path)])}

    assert infos["blk.0.ffn_gate_exps.weight"] == GGUFTensorInfo(
        "blk.0.ffn_gate_exps.weight", T.IQ3_S, (H, N, E)
    )
    assert infos["blk.0.ffn_down_exps.weight"].shape == (N, H, E)


def test_config_registers_specs_under_the_model_prefix_and_maps_names():
    spec = GGUFMoEExpertSpec(
        w13=GGUFExpertTensorSpec(T.Q4_K, E, 2 * N, H),
        w2=GGUFExpertTensorSpec(T.Q6_K, E, H, N),
    )
    config = GGUFConfig()
    config.register_moe_expert_specs({"model.layers.0.mlp.experts": spec})
    assert config.moe_expert_specs == {"model.layers.0.mlp.experts": spec}

    config.apply_vllm_mapper(
        WeightsMapper(orig_to_new_prefix={"model.": "language_model.model."})
    )
    assert config.moe_expert_specs == {
        "language_model.model.layers.0.mlp.experts": spec
    }

    prefixed = GGUFConfig()
    prefixed.register_moe_expert_specs(
        {"model.layers.0.mlp.experts": spec}, prefix="text"
    )
    assert set(prefixed.moe_expert_specs) == {"text.model.layers.0.mlp.experts"}
