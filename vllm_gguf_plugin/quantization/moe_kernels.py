# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GGUF fused-MoE kernel paths and the choice between them.

=================  ==========================================================
kernel             reads of an expert's packed weights per forward call
=================  ==========================================================
VEC                one per routed (token, slot): ggml ``moe_a8_vec``
MMQ                one per block of tokens routed to it: ggml ``moe_a8``
                   (standard and K quants; CUDA MMQ or the Triton kernels)
MMA                one per tile of up to 128 routes: llama.cpp's tensor-core
                   MMQ with expert ids (``ggml_moe_mma``; standard and K
                   quants on sm_75+)
DEQUANT_GROUPED    one: dequantize per expert chunk, then vLLM's Triton
                   grouped GEMM (see ``moe_grouped``)
NAIVE              per token, unquantized fallback
=================  ==========================================================

For experts in host memory (UVA offload) each read crosses PCIe, so the
choice is about bytes moved: VEC moves ``tokens * top_k`` experts, the grouped
path moves all ``num_experts`` (at copy-engine bandwidth).
"""

from __future__ import annotations

from enum import StrEnum

import torch
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

from .. import ops
from .moe_grouped import dequant_grouped_moe
from .utils import MMQ_QUANT_TYPES, MMVQ_QUANT_TYPES, logger

#: Host-resident experts use the grouped path once ``tokens * top_k`` reaches
#: this many routes per expert (the vec kernel then moves at least as many
#: bytes over PCIe as copying every expert once). Measured on a 3090 (PCIe 3
#: x16) with a GLM-5.3-Flash layer: vec 7.7 ms per token, grouped 254 ms flat,
#: crossover at 33 tokens = 0.92 routes per expert.
HOST_GROUPED_ROUTES_PER_EXPERT = 1.0
#: Device-resident IQ experts (no MMQ kernel) switch from the vec kernel to
#: the grouped path at this many routes per expert. Same layer on the device:
#: vec 0.187 ms per token, grouped ~57 ms + 1.5 us per token, crossover near
#: 310 tokens = 8.6 routes per expert.
RESIDENT_GROUPED_ROUTES_PER_EXPERT = 9.0
#: Device-resident standard/K-quant experts use MMQ above this many tokens.
MMQ_MIN_TOKENS = 64
#: ...and switch from MMQ to the grouped path at this many routes per expert
#: (Q4_K/Q6_K, 200 experts, 4096x2048: MMQ 0.066 ms per token, grouped ~41 ms
#: flat; crossover near 600 tokens = 24 routes per expert).
MMQ_GROUPED_ROUTES_PER_EXPERT = 24.0
#: ggml_moe_a8 (CUDA MMQ) addresses the stacked experts with 32-bit offsets
#: and faults on larger tensors; the grouped path slices them per chunk.
MMQ_MAX_WEIGHT_BYTES = (1 << 31) - 1


class GGUFMoEKernel(StrEnum):
    VEC = "vec"
    MMQ = "mmq"
    MMA = "mma"
    DEQUANT_GROUPED = "dequant_grouped"
    NAIVE = "naive"


def select_moe_kernel(
    num_tokens: int,
    top_k: int,
    num_experts: int,
    w13_type: int,
    w2_type: int,
    host_resident: bool,
    max_weight_bytes: int = 0,
) -> GGUFMoEKernel:
    """Pick the kernel path; ``max_weight_bytes`` is the larger of the two
    stacked expert tensors' sizes."""
    types = {int(w13_type), int(w2_type)}
    if not types <= {int(t) for t in MMVQ_QUANT_TYPES}:
        return GGUFMoEKernel.NAIVE
    routes_per_expert = num_tokens * top_k / num_experts
    if host_resident:
        if routes_per_expert >= HOST_GROUPED_ROUTES_PER_EXPERT:
            return GGUFMoEKernel.DEQUANT_GROUPED
        return GGUFMoEKernel.VEC
    if types <= {int(t) for t in MMQ_QUANT_TYPES} and num_tokens > MMQ_MIN_TOKENS:
        if (
            max_weight_bytes > MMQ_MAX_WEIGHT_BYTES
            or routes_per_expert >= MMQ_GROUPED_ROUTES_PER_EXPERT
        ):
            return GGUFMoEKernel.DEQUANT_GROUPED
        return GGUFMoEKernel.MMQ
    if routes_per_expert >= RESIDENT_GROUPED_ROUTES_PER_EXPERT:
        return GGUFMoEKernel.DEQUANT_GROUPED
    return GGUFMoEKernel.VEC


def mask_padded_slots(
    topk_weights: torch.Tensor, topk_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Point padded routing slots at expert 0 with no weight.

    vLLM's routers mark padded tokens (CUDA graph capture, DP padding) with
    expert id -1 and weight 0; the GGUF kernels index experts by id, so a
    negative id reads before the weights. Returns new tensors.
    """
    padded = topk_ids < 0
    return topk_weights.masked_fill(padded, 0), topk_ids.clamp_min(0)


def make_activation(
    activation: str,
    clamp_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    situ_beta: float | None = None,
    situ_linear_beta: float | None = None,
):
    """``[rows, W]`` gate/up output -> activated ``[rows, W/2]`` (or ``W``)."""
    activation_enum = MoEActivation.from_str(activation)
    config = ApplyMoEActivationConfig(
        clamp_limit=clamp_limit,
        alpha=1.0 if swiglu_alpha is None else swiglu_alpha,
        beta=0.0 if swiglu_beta is None else swiglu_beta,
        activation_situ_beta=situ_beta,
        activation_situ_linear_beta=situ_linear_beta,
    )

    def act(inp: torch.Tensor) -> torch.Tensor:
        width = inp.shape[-1] // 2 if activation_enum.is_gated else inp.shape[-1]
        out = torch.empty(inp.shape[:-1] + (width,), dtype=inp.dtype, device=inp.device)
        apply_moe_activation(activation_enum, out, inp, activation_config=config)
        return out

    return act


def _reduce_slots(
    out: torch.Tensor, topk_weights: torch.Tensor, num_tokens: int, top_k: int
) -> torch.Tensor:
    out = out.reshape(num_tokens, top_k, out.shape[-1]).mul_(
        topk_weights.view(num_tokens, top_k, 1)
    )
    reduced = torch.empty(
        (num_tokens, out.shape[-1]), dtype=out.dtype, device=out.device
    )
    ops.moe_sum(out, reduced)
    return reduced


def _mmq(x, w13, w2, topk_weights, topk_ids, w13_type, w2_type, act):
    num_tokens = x.shape[0]
    num_experts, rows, _ = w13.shape
    top_k = topk_ids.shape[1]
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, ops.ggml_moe_get_block_size(w13_type), num_experts
    )
    out = ops.ggml_moe_a8(
        x,
        w13,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        w13_type,
        rows,
        top_k,
        num_tokens,
    )
    out = ops.ggml_moe_a8(
        act(out),
        w2,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        w2_type,
        w2.shape[1],
        1,
        num_tokens * top_k,
    )
    return _reduce_slots(out, topk_weights, num_tokens, top_k)


#: Tokens per ggml_moe_mma_route call. Larger batches run in chunks: the
#: routing helper keeps one 4-byte entry per token in shared memory (about 24k
#: tokens fit on sm_86).
MMA_MAX_CHUNK_TOKENS = 16384


def _mma_chunk(x, w13, w2, topk_weights, topk_ids, w13_type, w2_type, act):
    top_k = topk_ids.shape[1]
    route = ops.ggml_moe_mma_route(topk_ids, w13.shape[0])
    # Both GEMMs return fp32 rows per route; the activation runs on them in
    # fp32 and the down GEMM quantizes them straight from there.
    h = act(ops.ggml_moe_mma(x, w13, route, w13_type, top_k))
    y = ops.ggml_moe_mma(h, w2, route, w2_type, top_k)
    return ops.ggml_moe_weighted_sum(y, topk_weights, x.dtype)


def _mma(x, w13, w2, topk_weights, topk_ids, w13_type, w2_type, act):
    if x.stride(-1) != 1:
        x = x.contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    chunk = min(MMA_MAX_CHUNK_TOKENS, ops.ggml_moe_mma_max_tokens())
    num_tokens = x.shape[0]
    if num_tokens <= chunk:
        return _mma_chunk(
            x, w13, w2, topk_weights, topk_ids, w13_type, w2_type, act
        )
    out = torch.empty_like(x)
    for start in range(0, num_tokens, chunk):
        end = min(start + chunk, num_tokens)
        out[start:end] = _mma_chunk(
            x[start:end],
            w13,
            w2,
            topk_weights[start:end],
            topk_ids[start:end],
            w13_type,
            w2_type,
            act,
        )
    return out


def _vec(x, w13, w2, topk_weights, topk_ids, w13_type, w2_type, act):
    num_tokens = x.shape[0]
    top_k = topk_ids.shape[1]
    out = ops.ggml_moe_a8_vec(
        x, w13, topk_ids, top_k, w13_type, w13.shape[1], num_tokens
    )
    out = ops.ggml_moe_a8_vec(
        act(out), w2, topk_ids, 1, w2_type, w2.shape[1], num_tokens * top_k
    )
    return _reduce_slots(out, topk_weights, num_tokens, top_k)


def _naive(x, w13, w2, topk_weights, topk_ids, w13_type, w2_type, act):
    from . import fused_mul_mat_gguf as fused_mul_mat_gguf_op

    logger.warning_once(
        "There is no support for fast MoE kernel "
        "for current quantization method. "
        "Falling back to slow implementation. "
    )
    out_hidden_states = torch.empty_like(x)
    for tok, (w, idx) in enumerate(zip(topk_weights, topk_ids)):
        inp = x[tok].reshape((1,) + x.shape[1:])
        current_hidden_state = None
        for ww, ii in zip(w, idx):
            out = act(fused_mul_mat_gguf_op(inp, w13[ii], w13_type))
            current_state = fused_mul_mat_gguf_op(out, w2[ii], w2_type).mul_(ww)
            if current_hidden_state is None:
                current_hidden_state = current_state
            else:
                current_hidden_state.add_(current_state)
        out_hidden_states[tok] = current_hidden_state
    return out_hidden_states


def run_gguf_moe(
    kernel: GGUFMoEKernel,
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_type: int,
    w2_type: int,
    activation: str,
    *,
    clamp_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    situ_beta: float | None = None,
    situ_linear_beta: float | None = None,
    w13_host_resident: bool = False,
    w2_host_resident: bool = False,
    chunk_experts: int | None = None,
) -> torch.Tensor:
    """Run one GGUF MoE forward with the given kernel path."""
    act = make_activation(
        activation, clamp_limit, swiglu_alpha, swiglu_beta, situ_beta, situ_linear_beta
    )
    topk_weights, topk_ids = mask_padded_slots(topk_weights, topk_ids)
    args = (x, w13, w2, topk_weights, topk_ids, w13_type, w2_type, act)
    match kernel:
        case GGUFMoEKernel.VEC:
            return _vec(*args)
        case GGUFMoEKernel.MMQ:
            return _mmq(*args)
        case GGUFMoEKernel.MMA:
            return _mma(*args)
        case GGUFMoEKernel.DEQUANT_GROUPED:
            return dequant_grouped_moe(
                *args,
                w13_host_resident=w13_host_resident,
                w2_host_resident=w2_host_resident,
                chunk_experts=chunk_experts,
            )
        case GGUFMoEKernel.NAIVE:
            return _naive(*args)
