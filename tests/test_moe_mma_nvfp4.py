# SPDX-License-Identifier: Apache-2.0
"""ggml NVFP4 experts on the tensor-core (llama.cpp MMA MMQ) MoE path.

Inkling 2 Mini stores the experts of 20 of its 24 layers (44 of 48 layer
visits) as NVFP4; upstream's ``load_tiles_nvfp4`` / ``mmq_type_traits`` serve
them once the type has a ``mul_mat_q_moe_case`` instance. Checked against
float experts decoded by ``dequantize_nvfp4``, against the vec kernel, with a
down projection whose rows are not whole 256-value MMQ steps (Inkling's
K = 1152), and with per-expert output scales.

Needs CUDA and a built ``vllm_gguf_plugin._C_gguf``.
"""

import pytest
import torch
from gguf import GGMLQuantizationType as T

import vllm_gguf_plugin.ops as ops
from vllm_gguf_plugin.quantization.moe_kernels import (
    MMA_MIN_ROUTES_PER_EXPERT,
    MMA_MIN_ROUTES_PER_EXPERT_FP4,
    GGUFMoEKernel,
    pad_for_mma,
    run_gguf_moe,
    select_moe_kernel,
)
from vllm_gguf_plugin.quantization.nvfp4 import dequantize_nvfp4

from .test_nvfp4_cuda import _random_nvfp4

NVFP4 = int(T.NVFP4)

needs_mma = pytest.mark.skipif(
    not torch.cuda.is_available() or not ops.ggml_moe_mma_available(T.Q4_K),
    reason="needs the CUDA extension on an sm_75+ GPU",
)

# Inkling-like shape scaled down: 32 experts, top-8, hidden 1024, intermediate
# 576 (down K = 576: two whole 256-value MMQ steps plus a 64-value tail).
E, TOP_K, H, I = 32, 8, 1024, 576


def _experts(seed: int):
    w13 = _random_nvfp4((E, 2 * I), H, seed)
    w2 = _random_nvfp4((E, H), I, seed + 1)
    return w13, w2


def _dense(w: torch.Tensor, cols: int) -> torch.Tensor:
    return dequantize_nvfp4(w.reshape(-1, w.shape[-1])).float().reshape(
        *w.shape[:-1], cols
    )


def _reference(x, w13_f, w2_f, topk_weights, topk_ids, s13=None, s2=None):
    """fp32 MoE with silu(gate) * up and optional per-expert output scales."""
    xf = x.float()
    out = torch.zeros(x.shape[0], H, device=x.device)
    for e in torch.unique(topk_ids).tolist():
        tok, slot = (topk_ids == e).nonzero(as_tuple=True)
        h = xf[tok] @ w13_f[e].T
        if s13 is not None:
            h = h * s13[e]
        h = torch.nn.functional.silu(h[:, :I]) * h[:, I:]
        y = h @ w2_f[e].T
        if s2 is not None:
            y = y * s2[e]
        out.index_add_(0, tok, y * topk_weights[tok, slot, None])
    return out


def _inputs(num_tokens: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((num_tokens, H), device="cuda", generator=g).to(torch.bfloat16) / 8
    topk_weights = torch.rand(num_tokens, TOP_K, device="cuda", generator=g)
    topk_ids = torch.stack(
        [torch.randperm(E, device="cuda", generator=g)[:TOP_K] for _ in range(num_tokens)]
    ).to(torch.int32)
    return x, topk_weights, topk_ids


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@needs_mma
def test_mma_serves_nvfp4():
    assert ops.ggml_moe_mma_available(NVFP4)


def test_nvfp4_takes_the_mma_path_between_vec_and_grouped():
    # Inkling 2 Mini: 128 experts, top-8. vec beats mma up to ~38 tokens on its
    # NVFP4 layers (2.4 routes per expert), later than for the K quants.
    shape = dict(top_k=8, num_experts=128, host_resident=False, mma_available=True)
    nv = dict(w13_type=NVFP4, w2_type=NVFP4)
    for n in (1, 8, 12, 32, 38):
        assert select_moe_kernel(n, **shape, **nv) == GGUFMoEKernel.VEC
    for n in (39, 512, 2048):
        assert select_moe_kernel(n, **shape, **nv) == GGUFMoEKernel.MMA
    assert select_moe_kernel(12, **shape, w13_type=T.Q5_K, w2_type=T.Q5_0) == GGUFMoEKernel.MMA
    assert MMA_MIN_ROUTES_PER_EXPERT_FP4 > MMA_MIN_ROUTES_PER_EXPERT


def test_nvfp4_without_mma_uses_its_grouped_triton_kernel_for_prefill():
    shape = dict(top_k=8, num_experts=128, host_resident=False, mma_available=False)
    assert select_moe_kernel(64, **shape, w13_type=NVFP4, w2_type=NVFP4) == GGUFMoEKernel.VEC
    assert select_moe_kernel(65, **shape, w13_type=NVFP4, w2_type=NVFP4) == GGUFMoEKernel.MMQ


@needs_mma
@pytest.mark.parametrize("num_tokens", [7, 83, 512])
@torch.inference_mode()
def test_nvfp4_mma_matches_dequantized_experts(num_tokens):
    w13, w2 = _experts(seed=3)
    x, topk_weights, topk_ids = _inputs(num_tokens, seed=4)
    w13_q = w13.cuda()
    w2_q = pad_for_mma(w2.cuda().contiguous(), NVFP4)
    out = run_gguf_moe(
        GGUFMoEKernel.MMA, x, w13_q, w2_q, topk_weights, topk_ids, NVFP4, NVFP4, "silu"
    )
    ref = _reference(x, _dense(w13, H).cuda(), _dense(w2, I).cuda(), topk_weights, topk_ids)
    assert out.dtype == x.dtype and out.shape == x.shape
    # q8_1 activation rounding in both GEMMs, as on the vec path.
    assert _rel(out, ref) < 0.03


@needs_mma
@pytest.mark.parametrize("num_tokens", [16, 83])
@torch.inference_mode()
def test_nvfp4_mma_agrees_with_the_vec_kernel(num_tokens):
    w13, w2 = _experts(seed=5)
    x, topk_weights, topk_ids = _inputs(num_tokens, seed=6)
    w13_q = w13.cuda()
    w2_q = pad_for_mma(w2.cuda().contiguous(), NVFP4)
    args = (x, w13_q, w2_q, topk_weights, topk_ids, NVFP4, NVFP4, "silu")
    mma = run_gguf_moe(GGUFMoEKernel.MMA, *args)
    vec = run_gguf_moe(GGUFMoEKernel.VEC, *args)
    assert _rel(mma, vec) < 0.02


@needs_mma
@pytest.mark.parametrize("kernel", [GGUFMoEKernel.MMA, GGUFMoEKernel.VEC])
@torch.inference_mode()
def test_nvfp4_expert_scales_on_every_path(kernel):
    w13, w2 = _experts(seed=7)
    x, topk_weights, topk_ids = _inputs(83, seed=8)
    g = torch.Generator().manual_seed(9)
    s13 = (torch.rand(E, generator=g) * 2 + 0.25).cuda()
    s2 = (torch.rand(E, generator=g) * 2 + 0.25).cuda()
    w13_q = w13.cuda()
    w2_q = pad_for_mma(w2.cuda().contiguous(), NVFP4)
    out = run_gguf_moe(
        kernel, x, w13_q, w2_q, topk_weights, topk_ids, NVFP4, NVFP4, "silu",
        w13_scale=s13, w2_scale=s2,
    )
    ref = _reference(
        x, _dense(w13, H).cuda(), _dense(w2, I).cuda(), topk_weights, topk_ids, s13, s2
    )
    assert _rel(out, ref) < 0.03
