"""Tensor-core (llama.cpp MMA MMQ) GGUF MoE path: routing, numerics, CUDA graphs,
kernel selection, and that ops returning uninitialized buffers write every
element."""

import pytest
import torch
from gguf import GGMLQuantizationType as T
from gguf import dequantize

import vllm_gguf_plugin.ops as ops
from vllm_gguf_plugin.quantization.moe_kernels import (
    MMA_GROUPED_ROUTES_PER_EXPERT,
    MMA_MIN_ROUTES_PER_EXPERT,
    GGUFMoEKernel,
    run_gguf_moe,
    select_moe_kernel,
)

from .utils import get_gguf_moe_tensors, get_gguf_sample_tensors, seed_everything

QWEN4 = dict(top_k=8, num_experts=256)
KQ = dict(w13_type=T.Q4_K, w2_type=T.Q5_K)
MMA_IQ_TYPES = [
    T.IQ1_S, T.IQ2_XXS, T.IQ2_XS, T.IQ2_S, T.IQ3_XXS, T.IQ3_S, T.IQ4_NL, T.IQ4_XS,
]
MMA_TYPES = [T.Q2_K, T.Q3_K, T.Q4_K, T.Q5_K, T.Q6_K, T.Q4_0, T.Q5_0, T.Q8_0, *MMA_IQ_TYPES]

needs_mma = pytest.mark.skipif(
    not torch.cuda.is_available() or not ops.ggml_moe_mma_available(T.Q4_K),
    reason="needs the CUDA extension on an sm_75+ GPU",
)


def _tokens_at(routes_per_expert: float) -> int:
    return int(routes_per_expert * QWEN4["num_experts"] / QWEN4["top_k"])


# --- selection --------------------------------------------------------------


def test_mma_serves_resident_prefill_between_vec_and_grouped():
    first_mma = _tokens_at(MMA_MIN_ROUTES_PER_EXPERT)
    first_grouped = _tokens_at(MMA_GROUPED_ROUTES_PER_EXPERT)

    def pick(n):
        return select_moe_kernel(
            n, **QWEN4, **KQ, host_resident=False, mma_available=True
        )

    assert pick(1) == GGUFMoEKernel.VEC
    assert pick(first_mma - 1) == GGUFMoEKernel.VEC
    assert pick(first_mma) == GGUFMoEKernel.MMA
    assert pick(first_grouped - 1) == GGUFMoEKernel.MMA
    assert pick(first_grouped) == GGUFMoEKernel.DEQUANT_GROUPED


def test_cuda_graph_capture_sizes_of_a_small_server_stay_on_vec():
    # max_num_seqs 8 -> vLLM captures up to 16 tokens.
    for n in (1, 2, 4, 8, 16):
        assert (
            select_moe_kernel(
                n, **QWEN4, **KQ, host_resident=False, mma_available=True
            )
            == GGUFMoEKernel.VEC
        )


def test_host_resident_experts_ignore_mma():
    assert (
        select_moe_kernel(512, **QWEN4, **KQ, host_resident=True, mma_available=True)
        == GGUFMoEKernel.DEQUANT_GROUPED
    )


def test_without_mma_the_dp4a_mmq_thresholds_apply():
    assert (
        select_moe_kernel(256, **QWEN4, **KQ, host_resident=False, mma_available=False)
        == GGUFMoEKernel.MMQ
    )


# --- routing ----------------------------------------------------------------


@needs_mma
@pytest.mark.parametrize("num_tokens", [1, 7, 300, 5000])
@pytest.mark.parametrize("num_experts,top_k", [(256, 8), (8, 2), (300, 6)])
def test_route_groups_routes_by_expert_in_route_order(num_tokens, num_experts, top_k):
    seed_everything(0)
    ids = (
        torch.rand(num_tokens, num_experts, device="cuda")
        .argsort(dim=1)[:, :top_k]
        .to(torch.int32)
        .contiguous()
    )
    route = ops.ggml_moe_mma_route(ids, num_experts).cpu()
    routes = num_tokens * top_k
    ids_dst, bounds = route[:routes], route[routes:]

    flat = ids.flatten().cpu()
    expected = torch.argsort(flat, stable=True).to(torch.int32)
    torch.testing.assert_close(ids_dst, expected)
    counts = torch.bincount(flat, minlength=num_experts)
    expected_bounds = torch.cat([torch.zeros(1), counts.cumsum(0)]).to(torch.int32)
    torch.testing.assert_close(bounds, expected_bounds)


# --- numerics ---------------------------------------------------------------


def _reference_moe(x, w13, w2, topk_weights, topk_ids):
    """fp32 MoE with dequantized experts and silu(gate) * up."""
    xf = x.float()
    out = torch.zeros(x.shape[0], w2.shape[1], device=x.device)
    half = w13.shape[1] // 2
    for e in torch.unique(topk_ids).tolist():
        tok, slot = (topk_ids == e).nonzero(as_tuple=True)
        h = xf[tok] @ w13[e].T
        h = torch.nn.functional.silu(h[:, :half]) * h[:, half:]
        out.index_add_(0, tok, (h @ w2[e].T) * topk_weights[tok, slot, None])
    return out


def _moe_inputs(num_tokens, top_k, quant_type, dtype, num_experts=256, hidden=1024):
    x = torch.rand((num_tokens, hidden), dtype=dtype, device="cuda")
    topk_weights = torch.rand(num_tokens, top_k, device="cuda", dtype=torch.float32)
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, top_k), device="cuda", dtype=torch.int32
    )
    w13, w2 = get_gguf_moe_tensors(512, quant_type)
    return x, topk_weights, topk_ids, w13, w2


@needs_mma
@pytest.mark.parametrize("num_tokens", [7, 83, 512, 2048])
@pytest.mark.parametrize("top_k", [4, 8])
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("quant_type", MMA_TYPES)
@torch.inference_mode()
def test_mma_matches_dequantized_experts(num_tokens, top_k, dtype, quant_type):
    seed_everything(0)
    x, topk_weights, topk_ids, w13, w2 = _moe_inputs(
        num_tokens, top_k, quant_type, dtype
    )
    w13_q = torch.tensor(w13.data, device="cuda")
    w2_q = torch.tensor(w2.data, device="cuda")
    out = run_gguf_moe(
        GGUFMoEKernel.MMA,
        x,
        w13_q,
        w2_q,
        topk_weights,
        topk_ids,
        quant_type,
        quant_type,
        "silu",
    )
    w13_f = torch.tensor(dequantize(w13.data, quant_type), device="cuda")
    w2_f = torch.tensor(dequantize(w2.data, quant_type), device="cuda")
    ref = _reference_moe(x, w13_f, w2_f, topk_weights, topk_ids)

    assert out.dtype == dtype and out.shape == x.shape
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    # q8_1 activation rounding in both GEMMs; the mmvq (vec) path measures the
    # same on these samples.
    assert rel < 0.03, rel


@needs_mma
@pytest.mark.parametrize("activation", ["gelu", "silu"])
@torch.inference_mode()
def test_fused_silu_matches_the_unfused_activation_path(activation):
    seed_everything(0)
    x, topk_weights, topk_ids, w13, w2 = _moe_inputs(256, 8, T.Q4_K, torch.bfloat16)
    w13_q = torch.tensor(w13.data, device="cuda")
    w2_q = torch.tensor(w2.data, device="cuda")
    route = ops.ggml_moe_mma_route(topk_ids, w13_q.shape[0])
    gate_up = ops.ggml_moe_mma(x, w13_q, route, T.Q4_K, 8)
    half = gate_up.shape[1] // 2
    act = torch.nn.functional.silu(gate_up[:, :half]) * gate_up[:, half:]
    unfused = ops.ggml_moe_mma(act, w2_q, route, T.Q4_K, 8)
    fused = ops.ggml_moe_mma(
        gate_up, w2_q, route, T.Q4_K, 8, input=ops.MOE_MMA_INPUT_SILU_AND_MUL
    )
    torch.testing.assert_close(fused, unfused, atol=1e-2, rtol=1e-2)
    # Whatever the activation, run_gguf_moe produces a finite result.
    out = run_gguf_moe(
        GGUFMoEKernel.MMA,
        x,
        w13_q,
        w2_q,
        topk_weights,
        topk_ids,
        T.Q4_K,
        T.Q4_K,
        activation,
    )
    assert torch.isfinite(out).all()


@needs_mma
@torch.inference_mode()
def test_mma_handles_padded_routing_slots():
    seed_everything(0)
    x, topk_weights, topk_ids, w13, w2 = _moe_inputs(64, 8, T.Q4_K, torch.bfloat16)
    w13_q = torch.tensor(w13.data, device="cuda")
    w2_q = torch.tensor(w2.data, device="cuda")
    topk_ids[32:] = -1
    topk_weights[32:] = 0
    out = run_gguf_moe(
        GGUFMoEKernel.MMA, x, w13_q, w2_q, topk_weights, topk_ids, 12, 12, "silu"
    )
    assert torch.isfinite(out).all()
    assert out[32:].abs().max().item() == 0


@needs_mma
@torch.inference_mode()
def test_mma_chunks_large_batches(monkeypatch):
    from vllm_gguf_plugin.quantization import moe_kernels

    seed_everything(0)
    x, topk_weights, topk_ids, w13, w2 = _moe_inputs(300, 8, T.Q4_K, torch.bfloat16)
    w13_q = torch.tensor(w13.data, device="cuda")
    w2_q = torch.tensor(w2.data, device="cuda")
    args = (x, w13_q, w2_q, topk_weights, topk_ids, 12, 12, "silu")
    whole = run_gguf_moe(GGUFMoEKernel.MMA, *args)
    monkeypatch.setattr(moe_kernels, "MMA_MAX_CHUNK_TOKENS", 128)
    chunked = run_gguf_moe(GGUFMoEKernel.MMA, *args)
    torch.testing.assert_close(chunked, whole, atol=0, rtol=0)


@needs_mma
@pytest.mark.parametrize("num_tokens", [16, 48, 200])
def test_mma_replays_in_a_cuda_graph(num_tokens):
    seed_everything(0)
    x, topk_weights, topk_ids, w13, w2 = _moe_inputs(
        num_tokens, 8, T.Q4_K, torch.bfloat16
    )
    w13_q = torch.tensor(w13.data, device="cuda")
    w2_q = torch.tensor(w2.data, device="cuda")

    def run():
        return run_gguf_moe(
            GGUFMoEKernel.MMA, x, w13_q, w2_q, topk_weights, topk_ids, 12, 12, "silu"
        )

    eager = run()
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()
    torch.cuda.current_stream().wait_stream(side)
    with torch.cuda.graph(graph):
        captured = run()
    x.copy_(torch.rand_like(x))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, run(), atol=0, rtol=0)
    assert not torch.equal(captured, eager)


# --- outputs allocated without a zero fill are fully written ----------------


def _poison_allocator(nbytes: int) -> None:
    """Leave NaN-filled blocks in the caching allocator for the next allocation."""
    blocks = [
        torch.full((nbytes // 4 + 1024,), float("nan"), device="cuda") for _ in range(4)
    ]
    del blocks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("quant_type", [T.Q4_K, T.Q6_K, T.Q8_0, T.IQ4_XS])
@torch.inference_mode()
def test_unzeroed_dense_outputs_are_fully_written(quant_type):
    seed_everything(0)
    w = get_gguf_sample_tensors(1024, quant_type)[0]
    w_q = torch.tensor(w.data, device="cuda")
    rows, cols = w_q.shape[0], 1024

    _poison_allocator(rows * cols * 2)
    dq = ops.ggml_dequantize(w_q, quant_type, rows, cols, torch.bfloat16)
    assert torch.isfinite(dq).all()

    for num_tokens in (3, 83):
        x = torch.rand((num_tokens, cols), dtype=torch.bfloat16, device="cuda")
        _poison_allocator(num_tokens * rows * 2)
        assert torch.isfinite(ops.ggml_mul_mat_vec_a8(w_q, x, quant_type, rows)).all()
        if quant_type != T.IQ4_XS:
            _poison_allocator(num_tokens * rows * 2)
            assert torch.isfinite(ops.ggml_mul_mat_a8(w_q, x, quant_type, rows)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("kernel", [GGUFMoEKernel.VEC, GGUFMoEKernel.MMQ])
@torch.inference_mode()
def test_unzeroed_moe_outputs_are_fully_written(kernel):
    seed_everything(0)
    x, topk_weights, topk_ids, w13, w2 = _moe_inputs(83, 8, T.Q4_K, torch.bfloat16)
    w13_q = torch.tensor(w13.data, device="cuda")
    w2_q = torch.tensor(w2.data, device="cuda")
    _poison_allocator(83 * 8 * w13_q.shape[1] * 2)
    out = run_gguf_moe(
        kernel, x, w13_q, w2_q, topk_weights, topk_ids, 12, 12, "silu"
    )
    assert torch.isfinite(out).all()


# --- i-quants and rows that are not whole MMQ steps -------------------------


@needs_mma
@pytest.mark.parametrize("quant_type", MMA_IQ_TYPES)
def test_mma_serves_i_quants(quant_type):
    assert ops.ggml_moe_mma_available(quant_type)


def test_i_quants_switch_to_mma_later_than_k_quants():
    # Qwen3.8-Flash-Next: 512 experts, top-10, IQ2_S/IQ4_NL experts. Its
    # largest captured decode batch (max_num_seqs 4 with a 2-token draft) is
    # 12; vec beats mma up to ~70 tokens (1.4 routes per expert) on its layers.
    shape = dict(top_k=10, num_experts=512, host_resident=False, mma_available=True)
    iq = dict(w13_type=T.IQ2_S, w2_type=T.IQ4_NL)
    for n in (1, 4, 8, 12, 71):
        assert select_moe_kernel(n, **shape, **iq) == GGUFMoEKernel.VEC
    assert select_moe_kernel(72, **shape, **iq) == GGUFMoEKernel.MMA
    # One i-quant side is enough to move the switch (Q2_0 layers: IQ + Q4_0).
    assert select_moe_kernel(60, **shape, w13_type=T.IQ2_S, w2_type=T.Q4_0) == GGUFMoEKernel.VEC
    assert select_moe_kernel(60, **shape, w13_type=T.Q4_K, w2_type=T.Q5_K) == GGUFMoEKernel.MMA


def _q4_blocks(rows, cols, rng):
    """Random Q4_0/IQ4_NL bytes (both: fp16 d + 16 bytes of nibbles per 32)."""
    import numpy as np

    blocks = rows * cols // 32
    d = (rng.random(blocks, dtype=np.float32) * 0.02 + 0.001).astype(np.float16)
    qs = rng.integers(0, 256, size=(blocks, 16), dtype=np.uint8)
    raw = np.concatenate([d.view(np.uint8).reshape(blocks, 2), qs], axis=1)
    return raw.reshape(rows, cols // 32 * 18)


@pytest.mark.parametrize(
    "quant_type,cols,tail",
    [(T.IQ4_NL, 640, 12 * 18), (T.Q4_0, 640, 12 * 18), (T.Q4_K, 512, 0),
     (T.IQ4_NL, 1024, 0), (T.IQ2_S, 2560, 0)],
)
def test_mma_tail_bytes_follow_llama_cpp_row_padding(quant_type, cols, tail):
    from gguf import GGML_QUANT_SIZES

    from vllm_gguf_plugin.quantization.moe_kernels import mma_tail_bytes

    block, size = GGML_QUANT_SIZES[quant_type]
    packed = torch.empty(4, 8, cols // block * size, dtype=torch.uint8)
    assert mma_tail_bytes(packed, quant_type) == tail


def test_pad_for_mma_adds_a_zeroed_tail_once():
    import numpy as np

    from vllm_gguf_plugin.quantization.moe_kernels import has_mma_tail, pad_for_mma

    raw = torch.from_numpy(_q4_blocks(3 * 16, 640, np.random.default_rng(0)))
    packed = raw.reshape(3, 16, -1).contiguous()
    assert not has_mma_tail(packed, T.IQ4_NL)
    padded = pad_for_mma(packed, T.IQ4_NL)
    assert has_mma_tail(padded, T.IQ4_NL)
    assert padded.shape == packed.shape and torch.equal(padded, packed)
    store = padded.untyped_storage()
    storage = torch.empty(0, dtype=torch.uint8).set_(store, 0, (store.nbytes(),))
    assert storage[packed.numel():].eq(0).all()
    assert pad_for_mma(padded, T.IQ4_NL) is padded


@needs_mma
@pytest.mark.parametrize("w2_type", [T.IQ4_NL, T.Q4_0])
@pytest.mark.parametrize("num_tokens", [40, 300, 2048])
@torch.inference_mode()
def test_mma_reads_no_further_than_the_padded_tail(w2_type, num_tokens):
    """Flash-Next's down projection: K = 640 is 2.5 MMQ steps. With the tail from
    pad_for_mma, poison (NaN scales) right after it never reaches the output."""
    import numpy as np
    from gguf import dequantize

    from vllm_gguf_plugin.quantization.moe_kernels import mma_tail_bytes

    seed_everything(0)
    rng = np.random.default_rng(0)
    experts, hidden, inter, top_k = 16, 1024, 640, 4
    w13 = _q4_blocks(experts * 2 * inter, hidden, rng).reshape(experts, 2 * inter, -1)
    w2 = _q4_blocks(experts * hidden, inter, rng).reshape(experts, hidden, -1)
    w2_cuda = torch.from_numpy(w2).cuda()
    tail = mma_tail_bytes(w2_cuda, w2_type)
    assert tail > 0
    buf = torch.full((w2_cuda.numel() + tail + 4096,), 0xFF, dtype=torch.uint8, device="cuda")
    buf[w2_cuda.numel(): w2_cuda.numel() + tail] = 0
    buf[: w2_cuda.numel()] = w2_cuda.reshape(-1)
    w2_q = buf[: w2_cuda.numel()].view(w2_cuda.shape)
    w13_q = torch.from_numpy(w13).cuda()

    x = torch.rand((num_tokens, hidden), dtype=torch.bfloat16, device="cuda") - 0.5
    topk_weights = torch.rand(num_tokens, top_k, device="cuda")
    topk_ids = torch.randint(0, experts, (num_tokens, top_k), device="cuda", dtype=torch.int32)
    topk_ids[0] = torch.arange(experts - top_k, experts, device="cuda")  # last expert used
    out = run_gguf_moe(
        GGUFMoEKernel.MMA, x, w13_q, w2_q, topk_weights, topk_ids, w2_type, w2_type, "silu"
    )
    assert torch.isfinite(out).all()
    w13_f = torch.tensor(dequantize(w13, w2_type), device="cuda")
    w2_f = torch.tensor(dequantize(w2, w2_type), device="cuda")
    ref = _reference_moe(x, w13_f, w2_f, topk_weights, topk_ids)
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    assert rel < 0.03, rel


@needs_mma
@torch.inference_mode()
def test_process_weights_after_loading_pads_resident_experts():
    import numpy as np

    from vllm_gguf_plugin.quantization.fused_moe import GGUFMoEMethod
    from vllm_gguf_plugin.quantization.moe_kernels import has_mma_tail

    rng = np.random.default_rng(0)
    layer = torch.nn.Module()
    w13 = torch.from_numpy(_q4_blocks(4 * 1280, 2560, rng)).reshape(4, 1280, -1).cuda()
    w2 = torch.from_numpy(_q4_blocks(4 * 2560, 640, rng)).reshape(4, 2560, -1).cuda()
    for name, w in (("w13_weight", w13), ("w2_weight", w2)):
        layer.register_parameter(name, torch.nn.Parameter(w.clone(), requires_grad=False))
        wt = torch.nn.Parameter(torch.full((1,), int(T.IQ4_NL), dtype=torch.uint8), requires_grad=False)
        wt.weight_type = int(T.IQ4_NL)
        layer.register_parameter(f"{name}_type", wt)
    method = object.__new__(GGUFMoEMethod)
    method.process_weights_after_loading(layer)
    assert has_mma_tail(layer.w2_weight, T.IQ4_NL)
    assert torch.equal(layer.w2_weight, w2)
    assert torch.equal(layer.w13_weight, w13)
