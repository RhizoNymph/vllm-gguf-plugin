# SPDX-License-Identifier: Apache-2.0
"""Flat (unpadded) merged linears run one GEMM per run of back-to-back shards
of one ggml type: Inkling 2's q_proj (q, r, gate in Q8_0 on most layers, then
a BF16 sink) takes two GEMMs instead of four, and quantizes its input once
for the three quantized shards."""

import pytest
import torch

from vllm_gguf_plugin.quantization import linear as gguf_linear

from .test_mixed_shard_linear import K, T, _expected, _layer, _reference_ops, _shards

pytestmark = [pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _single_rank(monkeypatch):
    import vllm.model_executor.parameter as parameter_module

    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )


def _calls(monkeypatch):
    calls = []
    inner = gguf_linear._fused_mul_mat_gguf

    def counted(x, weight, weight_type):
        calls.append((int(weight_type), tuple(weight.shape)))
        return inner(x, weight, weight_type)

    from vllm_gguf_plugin import quantization as gguf_quantization

    monkeypatch.setattr(gguf_quantization, "fused_mul_mat_gguf", counted)
    return calls


@pytest.mark.parametrize(
    "types,groups",
    [
        ([T.Q8_0, T.Q8_0, T.Q8_0, T.BF16], [(T.Q8_0, 80), (T.BF16, 24)]),
        ([T.Q8_0, T.Q5_0, T.Q8_0, T.BF16], [(T.Q8_0, 32), (T.Q5_0, 16), (T.Q8_0, 32), (T.BF16, 24)]),
        ([T.Q8_0, T.Q8_0, T.Q4_0, T.BF16], [(T.Q8_0, 48), (T.Q4_0, 32), (T.BF16, 24)]),
    ],
)
@pytest.mark.parametrize("tokens", [1, 5])
def test_runs_of_one_type_take_one_gemm(monkeypatch, types, groups, tokens):
    _reference_ops(monkeypatch)
    shards = _shards(types)
    method, layer = _layer(shards)
    calls = _calls(monkeypatch)
    x = torch.randn(tokens, K).to(torch.bfloat16)
    out = method.apply(layer, x)
    assert [(t, shape[0]) for t, shape in calls] == [(int(t), r) for t, r in groups]
    torch.testing.assert_close(out.float(), _expected(x, shards), rtol=2e-2, atol=2e-2)
