# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GGUF fused-MoE kernel paths and the choice between them.

=================  ==========================================================
kernel             reads of an expert's packed weights per forward call
=================  ==========================================================
VEC                one per routed (token, slot): ggml ``moe_a8_vec``
MMQ                one per block of tokens routed to it: ggml ``moe_a8``
                   (standard and K quants; CUDA MMQ or the Triton kernels;
                   NVFP4 on its Triton kernel)
MMA                one per tile of up to 128 routes: llama.cpp's tensor-core
                   MMQ with expert ids (``ggml_moe_mma``; standard, K and
                   i-quants on sm_75+)
DEQUANT_GROUPED    one: dequantize per expert chunk, then vLLM's Triton
                   grouped GEMM (see ``moe_grouped``)
NAIVE              per token, unquantized fallback
=================  ==========================================================

For experts in host memory (UVA offload) each read crosses PCIe, so the
choice is about bytes moved: VEC moves ``tokens * top_k`` experts, the grouped
path moves all ``num_experts`` (at copy-engine bandwidth).
"""

from __future__ import annotations

import os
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
from .utils import (
    FP4_QUANT_TYPES,
    IMATRIX_QUANT_TYPES,
    MMQ_QUANT_TYPES,
    MMVQ_QUANT_TYPES,
    logger,
)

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
#: Without the MMA kernels (pre-Turing, or a type they lack), device-resident
#: standard/K-quant experts use the DP4A MMQ above this many tokens.
MMQ_MIN_TOKENS = 64
#: ...and switch from MMQ to the grouped path at this many routes per expert
#: (Q4_K/Q6_K, 200 experts, 4096x2048: MMQ 0.066 ms per token, grouped ~41 ms
#: flat; crossover near 600 tokens = 24 routes per expert).
MMQ_GROUPED_ROUTES_PER_EXPERT = 24.0
#: With the tensor-core MMA kernels available (sm_75+, standard/K quants),
#: device-resident experts use them from this many routes per expert...
#: Qwen4-35B-A3B on a 3090 (256 experts, top-8; ms per layer, CUDA graphs):
#: 16 tokens vec 0.42-0.49 / mma 0.50-0.54, 24 tokens vec 0.62-0.72 /
#: mma 0.63-0.68, 32 tokens vec 0.84-0.95 / mma 0.69-0.77.
MMA_MIN_ROUTES_PER_EXPERT = 0.75
#: ...and for i-quant experts from this many: their tile loaders decode
#: grid lookups, so the tensor-core path pays more per tile. Measured on
#: Qwen3.8-Flash-Next layer 5 (IQ2_S gate/up, IQ4_NL down, 512 experts,
#: top-10): vec 2.97 / mma 3.14 ms at 64 tokens, 4.56 / 3.79 at 96.
MMA_MIN_ROUTES_PER_EXPERT_IQ = 1.4
#: With the grouped vec kernel serving both expert types (IQ2_S, IQ3_XXS,
#: IQ4_NL; csrc/gguf/moe_vec.cuh ``moe_vec_grouped``: each weight block is
#: decoded once for all routes to its expert), vec stays ahead of the
#: tensor-core path to about 3 routes per expert. Same layers, ms per layer
#: call: layer 5 (IQ2_S/IQ4_NL) vec 2.09 / mma 3.32 at 96 tokens, 2.76 / 3.72
#: at 128, 4.17 / 4.20 at 192; layer 20 (IQ3_XXS/IQ4_NL) 2.89 / 3.53 at 128,
#: 4.32 / 4.02 at 192.
MMA_MIN_ROUTES_PER_EXPERT_IQ_GROUPED = 3.0
#: NVFP4 experts: the vec kernel stays ahead to ~2.4 routes per expert.
#: Inkling 2 Mini layer 8 (NVFP4 gate_up [2304x2304] / down [2304x1152], 128
#: experts, top-8, with expert scales; us per layer call, CUDA graph replay):
#: 8 tokens vec 423 / mma 977, 16 836 / 1449, 32 1675 / 1854, 40 2090 / 1954,
#: 64 3360 / 2105.
MMA_MIN_ROUTES_PER_EXPERT_FP4 = 2.4
#: Expert types the grouped vec kernel serves; VLLM_GGUF_MOE_VEC_GROUPED=0
#: turns it off (read once by the extension, so read here once too).
GROUPED_VEC_TYPES = frozenset({18, 20, 22})  # IQ3_XXS, IQ4_NL, IQ2_S
GROUPED_VEC_ENABLED = os.environ.get("VLLM_GGUF_MOE_VEC_GROUPED", "1") != "0"
#: The vec path's elementwise epilogue (scale, SiLU/SiTU, router weighting,
#: top-k sum) as two fused launches; VLLM_GGUF_MOE_VEC_FUSED=0 restores the
#: unfused torch ops.
FUSED_VEC_EPILOGUE = os.environ.get("VLLM_GGUF_MOE_VEC_FUSED", "1") != "0"


def grouped_vec_available(w13_type: int, w2_type: int) -> bool:
    """Whether the grouped vec kernel serves both expert types."""
    return GROUPED_VEC_ENABLED and {int(w13_type), int(w2_type)} <= GROUPED_VEC_TYPES


#: ...up to this many, where dequantizing every expert once pays off: same
#: layers, 4096 tokens (128 routes/expert) mma 5.6-5.9 / grouped 6.0-6.1,
#: 5120 (160) mma 6.8-7.3 / grouped 7.0, 6144 (192) mma 7.6-8.1 / grouped
#: 7.0-7.2. MMA's cost grows in steps of one 128-route tile per expert, the
#: grouped path's dequantization is a fixed cost.
MMA_GROUPED_ROUTES_PER_EXPERT = 144.0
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
    mma_available: bool = False,
    grouped_vec: bool = False,
) -> GGUFMoEKernel:
    """Pick the kernel path; ``max_weight_bytes`` is the larger of the two
    stacked expert tensors' sizes, ``mma_available`` whether the tensor-core
    MoE kernels serve both expert types on this device
    (``ops.ggml_moe_mma_available``), ``grouped_vec`` whether the grouped vec
    kernel serves both (``grouped_vec_available``)."""
    types = {int(w13_type), int(w2_type)}
    if not types <= {int(t) for t in MMVQ_QUANT_TYPES}:
        return GGUFMoEKernel.NAIVE
    routes_per_expert = num_tokens * top_k / num_experts
    if host_resident:
        if routes_per_expert >= HOST_GROUPED_ROUTES_PER_EXPERT:
            return GGUFMoEKernel.DEQUANT_GROUPED
        return GGUFMoEKernel.VEC
    if mma_available:
        if routes_per_expert >= MMA_GROUPED_ROUTES_PER_EXPERT:
            return GGUFMoEKernel.DEQUANT_GROUPED
        if grouped_vec:
            mma_min = MMA_MIN_ROUTES_PER_EXPERT_IQ_GROUPED
        elif types & {int(t) for t in FP4_QUANT_TYPES}:
            mma_min = MMA_MIN_ROUTES_PER_EXPERT_FP4
        elif types & {int(t) for t in IMATRIX_QUANT_TYPES}:
            mma_min = MMA_MIN_ROUTES_PER_EXPERT_IQ
        else:
            mma_min = MMA_MIN_ROUTES_PER_EXPERT
        if routes_per_expert >= mma_min:
            return GGUFMoEKernel.MMA
        return GGUFMoEKernel.VEC
    if types <= {int(t) for t in FP4_QUANT_TYPES} and num_tokens > MMQ_MIN_TOKENS:
        # NVFP4 has no CUDA MMQ / MMA kernel: ggml_moe_a8 runs its Triton
        # grouped kernel (and ggml_moe_get_block_size returns its BLOCK_M).
        return GGUFMoEKernel.MMQ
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

    # Plain silu(gate) * up, which the MMA path fuses into its quantization.
    act.fused_silu_and_mul = (
        activation_enum == MoEActivation.SILU and clamp_limit is None
    )
    return act


def _scaled_rows(act, row_scale: torch.Tensor):
    """*act* applied after scaling each gate/up row by ``row_scale``.

    Every kernel path hands the activation one row per route in
    (token, slot) order (``[tokens * top_k, W]``), which is the order of
    ``topk_ids.reshape(-1)``.
    """

    def scaled(inp: torch.Tensor) -> torch.Tensor:
        return act(inp.mul_(row_scale.to(inp.dtype)[:, None]))

    scaled.fused_silu_and_mul = False
    return scaled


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


#: Tokens per MMA call; larger batches run in chunks. The vendored kernel
#: indexes its output and quantized activations with 32-bit offsets
#: (``routes * max(rows, K)`` must stay below 2**31).
MMA_MAX_CHUNK_TOKENS = 16384


#: The MMA kernels walk K in steps of ``MMQ_ITER_K`` (256) values, so when a
#: row is not a whole number of steps (Qwen3.8-Flash-Next's IQ4_NL/Q4_0 down
#: projections: K = 640) every row's last step reads into the next row, where
#: the zero-padded activations cancel it. The last row of the tensor reads
#: past its end: llama.cpp pads every quantized tensor's allocation by the
#: row size of ``MATRIX_ROW_PADDING - K % MATRIX_ROW_PADDING`` values and
#: zeroes it. ``pad_for_mma`` gives a packed expert tensor the same tail.
MATRIX_ROW_PADDING = 512


def mma_tail_bytes(packed: torch.Tensor, ggml_type: int) -> int:
    """Zeroed bytes the MMA kernels need after *packed*'s last row."""
    from gguf import GGML_QUANT_SIZES, GGMLQuantizationType

    block_size, block_bytes = GGML_QUANT_SIZES[GGMLQuantizationType(ggml_type)]
    row = packed.shape[-1] // block_bytes * block_size
    rem = row % MATRIX_ROW_PADDING
    if rem == 0:
        return 0
    return (MATRIX_ROW_PADDING - rem) // block_size * block_bytes


def has_mma_tail(packed: torch.Tensor, ggml_type: int) -> bool:
    """Whether *packed*'s storage extends far enough past its last row."""
    need = mma_tail_bytes(packed, ggml_type)
    if need == 0:
        return True
    end = (packed.storage_offset() + packed.numel()) * packed.element_size()
    return packed.untyped_storage().nbytes() - end >= need


def pad_for_mma(packed: torch.Tensor, ggml_type: int) -> torch.Tensor:
    """*packed* (contiguous uint8), copied into storage with a zeroed
    ``mma_tail_bytes`` tail; returned unchanged when it already has one."""
    if has_mma_tail(packed, ggml_type):
        return packed
    tail = mma_tail_bytes(packed, ggml_type)
    flat = torch.empty(packed.numel() + tail, dtype=packed.dtype, device=packed.device)
    flat[packed.numel():].zero_()
    flat[: packed.numel()].copy_(packed.reshape(-1))
    return flat[: packed.numel()].view(packed.shape)


def _mma_chunk(x, w13, w2, topk_weights, topk_ids, w13_type, w2_type, act):
    top_k = topk_ids.shape[1]
    route = ops.ggml_moe_mma_route(topk_ids, w13.shape[0])
    # Both GEMMs return fp32 rows per route. silu_and_mul is fused into the down
    # GEMM's activation quantization; other activations run on the fp32 rows.
    gate_up = ops.ggml_moe_mma(x, w13, route, w13_type, top_k)
    if act.fused_silu_and_mul:
        y = ops.ggml_moe_mma(
            gate_up, w2, route, w2_type, top_k, input=ops.MOE_MMA_INPUT_SILU_AND_MUL
        )
    else:
        y = ops.ggml_moe_mma(act(gate_up), w2, route, w2_type, top_k)
    return ops.ggml_moe_weighted_sum(y, topk_weights, x.dtype)


def _mma(x, w13, w2, topk_weights, topk_ids, w13_type, w2_type, act):
    if x.stride(-1) != 1:
        x = x.contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    num_tokens = x.shape[0]
    if num_tokens <= MMA_MAX_CHUNK_TOKENS:
        return _mma_chunk(
            x, w13, w2, topk_weights, topk_ids, w13_type, w2_type, act
        )
    out = torch.empty_like(x)
    for start in range(0, num_tokens, MMA_MAX_CHUNK_TOKENS):
        end = min(start + MMA_MAX_CHUNK_TOKENS, num_tokens)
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


#: Activations the fused vec epilogue implements (moe_epilogue.gated_act_rows).
_FUSED_VEC_ACTS = {"silu": 0, "situ": 1}


def _fused_vec_activation(
    activation: str,
    clamp_limit: float | None,
    swiglu_alpha: float | None,
    swiglu_beta: float | None,
) -> int | None:
    """The fused epilogue's activation kind, or None when it does not apply."""
    if clamp_limit is not None or swiglu_alpha is not None or swiglu_beta is not None:
        return None
    return _FUSED_VEC_ACTS.get(activation)


def _vec_fused(
    x, w13, w2, topk_weights, topk_ids, w13_type, w2_type, act_kind,
    situ_beta, situ_linear_beta, w13_scale, w2_scale,
):
    """The vec path with its elementwise work in two fused launches
    (``triton/moe_epilogue.py``): no padded-slot masking, no separate scale
    gathers, activation, router weighting or top-k sum. Padded slots (expert
    id < 0) give zero rows in ``moe_vec_q`` and are skipped by the sum; the
    grouped vec kernel (some i-quants) needs valid ids, so they are clamped
    for it."""
    from ..triton.moe_epilogue import gated_act_rows, weighted_route_sum

    num_tokens = x.shape[0]
    top_k = topk_ids.shape[1]
    ids = topk_ids
    if GROUPED_VEC_ENABLED and {int(w13_type), int(w2_type)} & GROUPED_VEC_TYPES:
        ids = topk_ids.clamp_min(0)
    gate_up = ops.ggml_moe_a8_vec(x, w13, ids, top_k, w13_type, w13.shape[1], num_tokens)
    h = gated_act_rows(gate_up, topk_ids, w13_scale, act_kind, situ_beta or 1.0, situ_linear_beta)
    y = ops.ggml_moe_a8_vec(h, w2, ids, 1, w2_type, w2.shape[1], num_tokens * top_k)
    return weighted_route_sum(y, topk_weights, topk_ids, w2_scale)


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
    w13_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one GGUF MoE forward with the given kernel path.

    ``w13_scale`` / ``w2_scale`` (``[E]`` fp32, optional) multiply each
    expert's GEMM output, as ggml applies an NVFP4 tensor's ``.scale``: the
    gate/up rows before the activation, the down rows (through the routing
    weight) before the top-k sum.
    """
    act_kind = _fused_vec_activation(activation, clamp_limit, swiglu_alpha, swiglu_beta)
    if (
        kernel == GGUFMoEKernel.VEC
        and FUSED_VEC_EPILOGUE
        and x.is_cuda
        and act_kind is not None
        and topk_ids.dtype == torch.int32
    ):
        return _vec_fused(
            x, w13, w2, topk_weights, topk_ids, w13_type, w2_type, act_kind,
            situ_beta, situ_linear_beta, w13_scale, w2_scale,
        )
    act = make_activation(
        activation, clamp_limit, swiglu_alpha, swiglu_beta, situ_beta, situ_linear_beta
    )
    topk_weights, topk_ids = mask_padded_slots(topk_weights, topk_ids)
    if w2_scale is not None:
        topk_weights = topk_weights * w2_scale[topk_ids.long()].to(topk_weights.dtype)
    if w13_scale is not None:
        act = _scaled_rows(act, w13_scale[topk_ids.reshape(-1).long()])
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
