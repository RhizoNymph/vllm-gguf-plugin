# SPDX-License-Identifier: Apache-2.0
"""Merged GGUF shards of different widths (mixed quant types) are packed back
to back, so gguf_shard_weight returns each as a contiguous view of the stored
bytes without a per-forward copy; shards of one width keep the padded layout."""

import torch
import vllm.model_executor.parameter as parameter_module
from vllm.model_executor.layers.linear import QKVParallelLinear

from vllm_gguf_plugin import OOTGGUFConfig, register
from vllm_gguf_plugin.quantization.linear import gguf_shard_weight


def _qkv(monkeypatch, q, k, v, types):
    register()
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )
    layer = QKVParallelLinear(
        hidden_size=4,
        head_size=2,
        total_num_heads=2,
        total_num_kv_heads=1,
        bias=False,
        quant_config=OOTGGUFConfig.from_config({}),
        disable_tp=True,
    )
    # GGUF iteration order, not q/k/v.
    for shard, data in (("k", k), ("q", q), ("v", v)):
        layer.weight_loader_v2(layer.weight, data, shard)
    for shard, t in zip(("k", "q", "v"), (types[1], types[0], types[2])):
        layer.weight_loader_v2(layer.weight_type, torch.tensor(t, dtype=torch.uint8), shard)
    layer.quant_method.process_weights_after_loading(layer)
    return layer


def test_mixed_width_shards_are_contiguous_views(monkeypatch):
    q = torch.arange(16, dtype=torch.uint8).reshape(4, 4)
    k = torch.arange(100, 108, dtype=torch.uint8).reshape(2, 4)
    v = torch.arange(200, 212, dtype=torch.uint8).reshape(2, 6)
    layer = _qkv(monkeypatch, q, k, v, (12, 12, 14))
    weight = layer.weight
    assert weight.shard_offset_map == {"q": (0, 4, 4), "k": (4, 6, 4), "v": (6, 8, 6)}
    storage = weight.data.data_ptr()
    for shard, expected in (("q", q), ("k", k), ("v", v)):
        got = gguf_shard_weight(weight, shard)
        assert got.is_contiguous()
        assert torch.equal(got, expected)
        # A view of the parameter's own storage: nothing is copied per call.
        assert storage <= got.data_ptr() < storage + weight.data.numel()


def test_same_width_shards_keep_whole_rows(monkeypatch):
    q = torch.full((4, 4), 1, dtype=torch.uint8)
    k = torch.full((2, 4), 2, dtype=torch.uint8)
    v = torch.full((2, 4), 3, dtype=torch.uint8)
    layer = _qkv(monkeypatch, q, k, v, (3, 3, 3))
    weight = layer.weight
    assert not hasattr(weight, "shard_byte_offset_map")
    assert torch.equal(weight[:4], q)
    for shard, expected in (("q", q), ("k", k), ("v", v)):
        got = gguf_shard_weight(weight, shard)
        assert got.is_contiguous()
        assert torch.equal(got, expected)
