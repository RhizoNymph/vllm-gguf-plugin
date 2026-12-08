# SPDX-License-Identifier: Apache-2.0
"""Fused epilogues of the GGUF MoE vec (decode) path.

At decode the per-route vec GEMMs are cheap, and the elementwise work around
them is a dozen small launches per layer: masking padded slots, gathering the
per-expert output scales, scaling the gate/up rows, the gated activation,
weighting the down rows by the router and the expert's down scale, and the
top-k sum. Inkling 2 Mini runs this 44 times per token. These two kernels do
the same work in one launch each:

* ``gated_act_rows``: ``act(gate * s, up * s)`` per route row, ``s`` the
  route's expert gate/up scale (1 without scales), for SiLU and SiTU.
* ``weighted_route_sum``: ``out[t] = sum_k w[t, k] * s2[e] * y[t * K + k]``,
  with fp32 accumulation; slots with expert id < 0 (vLLM's padding mask)
  contribute nothing.

Both read the raw router ids (padded slots included); the vec GEMM kernel
writes zero rows for padded slots, so nothing has to be masked first.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

ACT_SILU = 0
ACT_SITU = 1


@triton.jit
def _tanh(x):
    # tanh(x) = 1 - 2 / (exp(2x) + 1); saturates to +-1 for large |x|.
    return 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)


@triton.jit
def _gated_act_rows_kernel(
    x_ptr,
    ids_ptr,
    scale_ptr,
    out_ptr,
    width,
    x_stride,
    beta,
    linear_beta,
    ACT: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    CLAMP_UP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < width
    gate = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x_ptr + row * x_stride + width + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    if HAS_SCALE:
        expert = tl.maximum(tl.load(ids_ptr + row), 0)
        scale = tl.load(scale_ptr + expert).to(tl.float32)
        gate = gate * scale
        up = up * scale
    if ACT == 1:
        # vLLM's situ_and_mul: (beta / 2) tanh(g / beta) (1 + tanh(g / 2)) times
        # linear_beta tanh(u / linear_beta) (or u).
        gate = (0.5 * beta) * _tanh(gate / beta) * (1.0 + _tanh(0.5 * gate))
        if CLAMP_UP:
            up = linear_beta * _tanh(up / linear_beta)
    else:
        gate = gate / (1.0 + tl.exp(-gate))
    tl.store(out_ptr + row * width + cols, (gate * up).to(out_ptr.dtype.element_ty), mask=mask)


def gated_act_rows(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    scale: torch.Tensor | None,
    act: int,
    beta: float = 1.0,
    linear_beta: float | None = None,
) -> torch.Tensor:
    """``[rows, 2W]`` gate||up rows (one per route, in ``topk_ids.reshape(-1)``
    order) -> ``[rows, W]`` activated rows, gate and up scaled by the route's
    expert ``scale`` first when given."""
    rows, width2 = x.shape
    width = width2 // 2
    out = torch.empty((rows, width), dtype=x.dtype, device=x.device)
    if rows == 0:
        return out
    block = 1024
    clamp_up = linear_beta is not None and linear_beta > 0
    _gated_act_rows_kernel[(rows, triton.cdiv(width, block))](
        x,
        topk_ids,
        scale if scale is not None else x,
        out,
        width,
        x.stride(0),
        float(beta),
        float(linear_beta) if clamp_up else 1.0,
        ACT=act,
        HAS_SCALE=scale is not None,
        CLAMP_UP=clamp_up,
        BLOCK=block,
        num_warps=4,
    )
    return out


@triton.jit
def _weighted_route_sum_kernel(
    y_ptr,
    w_ptr,
    ids_ptr,
    scale_ptr,
    out_ptr,
    hidden,
    TOP_K: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < hidden
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        route = token * TOP_K + k
        expert = tl.load(ids_ptr + route)
        weight = tl.load(w_ptr + route).to(tl.float32)
        if HAS_SCALE:
            weight = weight * tl.load(scale_ptr + tl.maximum(expert, 0)).to(tl.float32)
        y = tl.load(y_ptr + route * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        acc += tl.where(expert >= 0, weight * y, 0.0)
    tl.store(out_ptr + token * hidden + cols, acc.to(out_ptr.dtype.element_ty), mask=mask)


def weighted_route_sum(
    y: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    scale: torch.Tensor | None,
) -> torch.Tensor:
    """``[tokens * top_k, H]`` route rows -> ``[tokens, H]``: each token's rows
    weighted by its router weights (times the expert's ``scale`` when given)
    and summed in fp32."""
    tokens, top_k = topk_ids.shape
    hidden = y.shape[-1]
    out = torch.empty((tokens, hidden), dtype=y.dtype, device=y.device)
    if tokens == 0:
        return out
    block = 1024
    _weighted_route_sum_kernel[(tokens, triton.cdiv(hidden, block))](
        y,
        topk_weights.contiguous(),
        topk_ids.contiguous(),
        scale if scale is not None else y,
        out,
        hidden,
        TOP_K=top_k,
        HAS_SCALE=scale is not None,
        BLOCK=block,
        num_warps=4,
    )
    return out
