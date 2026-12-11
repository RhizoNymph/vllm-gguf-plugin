# SPDX-License-Identifier: Apache-2.0
"""Where the W8A8 prefill GEMM sits in the dense GEMM selection (CPU only).

``select_dense_gemm`` is checked with the extension's availability and shape
queries stubbed, and merged linears (one-type, packed mixed-type and flat
shard groups) run through ``GGUFLinearMethod.apply`` with the W8A8 op replaced
by a gguf-py reference, so the routing of every shard layout is covered
without CUDA. Kernel numerics are in test_w8a8.py (CUDA).
"""

import contextlib

import pytest
import torch
from gguf.quants import dequantize

from vllm_gguf_plugin import quantization as gguf_quantization
from vllm_gguf_plugin.quantization import linear as gguf_linear
from vllm_gguf_plugin.quantization.linear import GGUFDenseGemm, select_dense_gemm

from .test_mixed_shard_linear import K, T, _reference_ops
from .test_w8a8 import random_blocks

pytestmark = [pytest.mark.cpu]

ALL_TYPES = frozenset(int(t) for t in (T.Q4_K, T.Q5_K, T.Q6_K, T.Q8_0))


@pytest.fixture(autouse=True)
def _single_rank(monkeypatch):
    import vllm.model_executor.parameter as parameter_module

    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )


def _fake_supported(quant_type: int, row: int, col: int, group: int) -> bool:
    """The kernel's rule (w8a8::shape_supported): N % 128, K % 256, K % G."""
    return row % 128 == 0 and col % 256 == 0 and col % group == 0


@pytest.fixture
def w8a8(monkeypatch):
    """W8A8 at G=128 for all four types, MMQ_SAFE=32, extension stubbed in."""
    monkeypatch.setattr(gguf_linear, "_W8A8_GROUP", 128)
    monkeypatch.setattr(gguf_linear, "_W8A8_TYPES", ALL_TYPES)
    monkeypatch.setattr(gguf_linear, "_MMQ_SAFE", 32)
    monkeypatch.setattr(gguf_linear, "_MMA_MMQ", False)
    monkeypatch.setattr(gguf_linear, "_MMVQ_IL", False)
    monkeypatch.setattr(gguf_linear.ops, "w8a8_available", lambda x: True)
    monkeypatch.setattr(gguf_linear.ops, "w8a8_supported", _fake_supported)


def _weight(rows: int, qtype: T, cols: int = K) -> torch.Tensor:
    import gguf

    block, size = gguf.GGML_QUANT_SIZES[qtype]
    return torch.zeros(rows, cols // block * size, dtype=torch.uint8)


def _x(rows: int, cols: int = K, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.zeros(rows, cols, dtype=dtype)


def _select(rows: int, weight: torch.Tensor, qtype: T, **x_kwargs) -> GGUFDenseGemm:
    return select_dense_gemm(_x(rows, **x_kwargs), weight, int(qtype))


# --- precedence -----------------------------------------------------------


@pytest.mark.parametrize("qtype", [T.Q4_K, T.Q5_K, T.Q6_K, T.Q8_0])
@pytest.mark.parametrize("rows", [32, 256, 2048, 8192])
def test_prefill_takes_w8a8(w8a8, qtype, rows):
    assert _select(rows, _weight(256, qtype), qtype) is GGUFDenseGemm.W8A8


@pytest.mark.parametrize("rows", [1, 2, 6])
def test_small_batches_keep_mmvq(w8a8, rows):
    assert _select(rows, _weight(256, T.Q4_K), T.Q4_K) is GGUFDenseGemm.MMVQ


@pytest.mark.parametrize("mma", [False, True])
@pytest.mark.parametrize("rows", [7, 16, 31])
def test_between_mmvq_and_mmq_safe_keeps_mmq(w8a8, monkeypatch, mma, rows):
    monkeypatch.setattr(gguf_linear, "_MMA_MMQ", mma)
    assert _select(rows, _weight(256, T.Q6_K), T.Q6_K) is GGUFDenseGemm.MMQ


def test_mma_mmq_lowers_mmvq_but_not_w8a8(w8a8, monkeypatch):
    monkeypatch.setattr(gguf_linear, "_MMA_MMQ", True)
    # Small Q6_K weight: MMA from 6 rows, so 5 keeps mmvq and 6 goes to MMQ.
    w = _weight(256, T.Q6_K)
    assert _select(5, w, T.Q6_K) is GGUFDenseGemm.MMVQ
    assert _select(6, w, T.Q6_K) is GGUFDenseGemm.MMQ
    assert _select(32, w, T.Q6_K) is GGUFDenseGemm.W8A8


def test_mmvq_il_rows_beat_w8a8(w8a8, monkeypatch):
    monkeypatch.setattr(gguf_linear, "_MMVQ_IL", True)
    monkeypatch.setattr(gguf_linear, "_MMQ_SAFE", 4)
    w = _weight(256, T.Q6_K)
    assert _select(8, w, T.Q6_K) is GGUFDenseGemm.MMVQ
    assert _select(9, w, T.Q6_K) is GGUFDenseGemm.W8A8


def test_without_mmq_safe_w8a8_never_runs(w8a8, monkeypatch):
    monkeypatch.setattr(gguf_linear, "_MMQ_SAFE", 0)
    assert _select(4096, _weight(256, T.Q4_K), T.Q4_K) is GGUFDenseGemm.MMQ


def test_off_keeps_dequant(w8a8, monkeypatch):
    monkeypatch.setattr(gguf_linear, "_W8A8_GROUP", 0)
    assert _select(2048, _weight(256, T.Q4_K), T.Q4_K) is GGUFDenseGemm.DEQUANT


def test_type_outside_enabled_set_keeps_dequant(w8a8, monkeypatch):
    monkeypatch.setattr(
        gguf_linear, "_W8A8_TYPES", frozenset({int(T.Q4_K), int(T.Q5_K)})
    )
    assert _select(2048, _weight(256, T.Q6_K), T.Q6_K) is GGUFDenseGemm.DEQUANT
    assert _select(2048, _weight(256, T.Q5_K), T.Q5_K) is GGUFDenseGemm.W8A8


def test_types_the_kernel_cannot_decode_keep_dequant(w8a8):
    for qtype in (T.Q4_0, T.Q2_K, T.IQ4_XS):
        assert _select(2048, _weight(256, qtype), qtype) is GGUFDenseGemm.DEQUANT


def test_unsupported_shape_keeps_dequant(w8a8):
    assert _select(2048, _weight(200, T.Q4_K), T.Q4_K) is GGUFDenseGemm.DEQUANT


def test_fp32_activations_keep_dequant(w8a8):
    w = _weight(256, T.Q4_K)
    assert _select(2048, w, T.Q4_K, dtype=torch.float32) is GGUFDenseGemm.DEQUANT
    assert _select(2048, w, T.Q4_K, dtype=torch.float16) is GGUFDenseGemm.W8A8


def test_without_the_extension_keeps_dequant(w8a8, monkeypatch):
    monkeypatch.setattr(gguf_linear.ops, "w8a8_available", lambda x: False)
    assert _select(2048, _weight(256, T.Q4_K), T.Q4_K) is GGUFDenseGemm.DEQUANT


def test_misaligned_weight_keeps_dequant(w8a8):
    w = _weight(256, T.Q4_K)
    flat = torch.zeros(w.numel() + 16, dtype=torch.uint8)
    shifted = flat[8 : 8 + w.numel()].view(w.shape)
    assert shifted.data_ptr() % 16 == 8
    assert select_dense_gemm(_x(2048), shifted, int(T.Q4_K)) is GGUFDenseGemm.DEQUANT
    aligned = flat[16 : 16 + w.numel()].view(w.shape)
    assert select_dense_gemm(_x(2048), aligned, int(T.Q4_K)) is GGUFDenseGemm.W8A8


def test_unquantized_weights_are_plain_matmuls(w8a8):
    w = torch.zeros(256, K, dtype=torch.bfloat16)
    assert _select(2048, w, T.BF16) is GGUFDenseGemm.UNQUANTIZED


def test_default_is_off():
    assert gguf_linear._parse_w8a8_group("") == 0


# --- merged linears through apply ------------------------------------------


@contextlib.contextmanager
def _counted_w8a8(monkeypatch):
    """Replace the W8A8 op by gguf-py dequantization, recording (type, rows)."""
    calls: list[tuple[int, int]] = []

    def fake(weight, x, qtype, row, group):
        assert group == 128 and weight.is_contiguous()
        calls.append((int(qtype), int(row)))
        dense = torch.from_numpy(dequantize(weight.cpu().numpy(), T(qtype)))
        return (x.float() @ dense.T).to(x.dtype)

    monkeypatch.setattr(gguf_linear.ops, "ggml_mul_mat_w8a8", fake)
    yield calls


def _merged(types_rows, seed=0):
    """(rows, type, stored data) per shard: random valid GGUF blocks (gguf-py
    cannot quantize K-quants), or bf16 values for a BF16 shard."""
    shards = []
    for i, (qtype, rows) in enumerate(types_rows):
        if qtype is T.BF16:
            g = torch.Generator().manual_seed(seed + i)
            data = (torch.randn(rows, K, generator=g) / 4).to(torch.bfloat16)
        else:
            data = torch.from_numpy(random_blocks(qtype, rows, K, seed=seed + i))
        shards.append((rows, qtype, data))
    return shards


def _layer_from_data(shards):
    method = gguf_linear.GGUFLinearMethod(gguf_quantization.GGUFConfig())
    layer = torch.nn.Module()
    method.create_weights(
        layer,
        input_size_per_partition=K,
        output_partition_sizes=[rows for rows, _, _ in shards],
        input_size=K,
        output_size=sum(rows for rows, _, _ in shards),
        params_dtype=torch.bfloat16,
        weight_loader=lambda *a, **k: None,
    )
    for shard_id, (_, qtype, data) in enumerate(shards):
        layer.weight._store(data, shard_id=shard_id)
        layer.weight_type._store(torch.tensor(int(qtype)), shard_id=shard_id)
    method.process_weights_after_loading(layer)
    return method, layer


def _dense(qtype, data):
    if qtype is T.BF16:
        return data.float()
    return torch.from_numpy(dequantize(data.numpy(), qtype)).float()


def _run(monkeypatch, shards, tokens=64):
    _reference_ops(monkeypatch)
    method, layer = _layer_from_data(shards)
    x = torch.randn(tokens, K).to(torch.bfloat16)
    with _counted_w8a8(monkeypatch) as calls:
        out = method.apply(layer, x)
    expected = torch.cat([x.float() @ _dense(t, d).T for _, t, d in shards], dim=1)
    # Routing check, not numerics: the dequant path multiplies in bf16.
    scale = expected.abs().max().item()
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-2 * scale)
    return layer, calls


def test_one_type_merged_weight_is_one_w8a8_gemm(w8a8, monkeypatch):
    shards = _merged([(T.Q4_K, 256), (T.Q4_K, 128), (T.Q4_K, 128)])
    _, calls = _run(monkeypatch, shards)
    assert calls == [(int(T.Q4_K), 512)]


def test_packed_mixed_shards_take_w8a8_per_shard(w8a8, monkeypatch):
    shards = _merged([(T.Q4_K, 256), (T.Q4_K, 128), (T.Q6_K, 128)])
    layer, calls = _run(monkeypatch, shards)
    assert hasattr(layer.weight, "shard_byte_offset_map")
    assert calls == [(int(T.Q4_K), 256), (int(T.Q4_K), 128), (int(T.Q6_K), 128)]


def test_misaligned_packed_shard_falls_back(w8a8, monkeypatch):
    # 4 Q6_K rows are 840 bytes, so the Q4_K shards packed after them start
    # 8 bytes off a 16-byte boundary; they take dequant+cuBLAS instead (and
    # 4 rows are no whole W8A8 tile).
    shards = _merged([(T.Q6_K, 4), (T.Q4_K, 128), (T.Q4_K, 128)])
    layer, calls = _run(monkeypatch, shards)
    offsets = layer.weight.shard_byte_offset_map
    assert offsets[1] % 16 == 8 and offsets[2] % 16 == 8
    assert calls == []


def test_flat_shard_groups_take_w8a8_per_run(w8a8, monkeypatch):
    shards = _merged([(T.Q8_0, 128), (T.Q8_0, 128), (T.Q6_K, 128), (T.BF16, 24)])
    layer, calls = _run(monkeypatch, shards)
    assert hasattr(layer.weight, "flat_shard_groups")
    assert calls == [(int(T.Q8_0), 256), (int(T.Q6_K), 128)]


def test_decode_batches_of_merged_linears_skip_w8a8(w8a8, monkeypatch):
    shards = _merged([(T.Q4_K, 256), (T.Q6_K, 128)])
    _, calls = _run(monkeypatch, shards, tokens=2)
    assert calls == []
