# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert-grouped GGUF MoE: dequantize each expert once, then a grouped GEMM.

The ggml vec kernel reads an expert's packed weights once per routed
(token, slot). For experts in host memory (UVA weight offload) every read
crosses PCIe, so a prefill chunk would move ``tokens * top_k`` experts per
layer. This path moves every expert once per forward call instead:

1. Experts are processed in chunks of ``chunk_experts``. A host-resident
   chunk is first copied into a device staging buffer with the copy engine
   (cudaMemcpy runs at full PCIe bandwidth; dequantize kernels reading through
   UVA reach about half of it). Copies run on a side stream into two
   alternating buffers, overlapping the compute of the previous chunk.
2. The chunk is dequantized into an activation-dtype scratch buffer.
3. vLLM's Triton fused-MoE kernel runs the chunk's experts over the token
   rows routed to them (``moe_align_block_size`` with an expert map that
   ignores the other chunks), writing only those rows.

Pass one does the gate/up GEMM for every chunk, then the activation runs once
over all rows, then pass two does the down GEMM with the router weights, and
``moe_sum`` reduces the top-k slots. Every row is written by exactly one
chunk, so nothing has to be zeroed or accumulated.

Shapes depend only on the token count, and nothing syncs with the host, so
the path can be captured in a CUDA graph.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import torch
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
from vllm.model_executor.layers.fused_moe.config import _get_config_dtype_str
from vllm.model_executor.layers.fused_moe.fused_moe import (
    dispatch_fused_moe_kernel,
    try_get_optimal_moe_config,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.triton_utils import tl

from .. import ops

#: Scratch budget for one chunk of dequantized experts (activation dtype).
DEQUANT_CHUNK_BYTES = int(os.environ.get("VLLM_GGUF_MOE_DEQUANT_CHUNK_MB", "256")) << 20


def _compute_type(dtype: torch.dtype):
    # Looked up at call time: importing the plugin must not need Triton
    # (CPU-only environments see vLLM's placeholder module).
    return {
        torch.bfloat16: tl.bfloat16,
        torch.float16: tl.float16,
        torch.float32: tl.float32,
    }[dtype]


def default_chunk_experts(
    num_experts: int, w13_rows: int, hidden: int, intermediate: int, dtype
) -> int:
    """Experts per chunk so one dequantized chunk fits ``DEQUANT_CHUNK_BYTES``."""
    per_expert = max(w13_rows * hidden, hidden * intermediate)
    per_expert *= torch.empty((), dtype=dtype).element_size()
    return max(1, min(num_experts, DEQUANT_CHUNK_BYTES // per_expert))


def _row_elements(packed: torch.Tensor, ggml_type: int) -> int:
    block_size, block_bytes = GGML_QUANT_SIZES[GGMLQuantizationType(ggml_type)]
    return packed.shape[-1] // block_bytes * block_size


_copy_streams: dict[torch.device, torch.cuda.Stream] = {}


def _copy_stream(device: torch.device) -> torch.cuda.Stream:
    stream = _copy_streams.get(device)
    if stream is None:
        stream = _copy_streams[device] = torch.cuda.Stream(device=device)
    return stream


class _StagedChunks:
    """Packed expert chunks on the device, staged from host memory if needed.

    Host-resident chunks are copied on a side stream into two alternating
    staging buffers, so the copy of chunk ``i + 1`` overlaps the dequantize
    and GEMM of chunk ``i`` (the copy engine is the bottleneck). The side
    stream forks from and joins the current stream, which keeps the pattern
    valid under CUDA graph capture.
    """

    def __init__(
        self,
        packed: torch.Tensor,
        bounds: list[tuple[int, int]],
        host_resident: bool,
        device: torch.device,
    ):
        self.packed, self.bounds, self.host_resident = packed, bounds, host_resident
        if not host_resident:
            return
        width = max(end - start for start, end in bounds)
        self.staging = [
            torch.empty((width, *packed.shape[1:]), dtype=packed.dtype, device=device)
            for _ in range(min(2, len(bounds)))
        ]
        self.compute = torch.cuda.current_stream(device)
        self.copy = _copy_stream(device)
        self.copied = [torch.cuda.Event() for _ in self.staging]
        self.freed = [torch.cuda.Event() for _ in self.staging]
        self.copy.wait_stream(self.compute)
        self._issue(0)

    def _issue(self, index: int) -> None:
        if index >= len(self.bounds):
            return
        slot = index % len(self.staging)
        start, end = self.bounds[index]
        with torch.cuda.stream(self.copy):
            if index >= len(self.staging):
                self.copy.wait_event(self.freed[slot])
            self.staging[slot][: end - start].copy_(
                self.packed[start:end], non_blocking=True
            )
            self.copied[slot].record(self.copy)

    def get(self, index: int) -> torch.Tensor:
        start, end = self.bounds[index]
        if not self.host_resident:
            return self.packed[start:end]
        slot = index % len(self.staging)
        self.compute.wait_event(self.copied[slot])
        self._issue(index + 1)
        return self.staging[slot][: end - start]

    def release(self, index: int) -> None:
        """The compute stream is done reading chunk ``index``'s staging."""
        if self.host_resident:
            self.freed[index % len(self.staging)].record(self.compute)

    def close(self) -> None:
        if self.host_resident:
            self.compute.wait_stream(self.copy)


def _dequantize(
    packed: torch.Tensor, ggml_type: int, cols: int, dtype: torch.dtype
) -> torch.Tensor:
    count, rows, _ = packed.shape
    return ops.ggml_dequantize(packed, ggml_type, count * rows, cols, dtype).view(
        count, rows, cols
    )


def dequant_grouped_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_type: int,
    w2_type: int,
    activation: Callable[[torch.Tensor], torch.Tensor],
    *,
    w13_host_resident: bool,
    w2_host_resident: bool,
    chunk_experts: int | None = None,
) -> torch.Tensor:
    """Run the MoE with each expert dequantized once per call.

    ``topk_ids`` must not hold negative ids (mask padded slots first).
    ``activation`` maps the ``[rows, 2 * N]`` gate/up output to ``[rows, N]``.
    """
    num_tokens, hidden = x.shape
    num_experts, w13_rows, _ = w13.shape
    intermediate = _row_elements(w2, w2_type)
    top_k = topk_ids.shape[1]
    dtype = x.dtype
    if chunk_experts is None:
        chunk_experts = default_chunk_experts(
            num_experts, w13_rows, hidden, intermediate, dtype
        )
    chunk_experts = min(chunk_experts, num_experts)

    config = try_get_optimal_moe_config(
        (chunk_experts, w13_rows, hidden),
        (chunk_experts, hidden, intermediate),
        top_k,
        _get_config_dtype_str(dtype),
        num_tokens,
    )
    if dtype == torch.float32:
        # vLLM's default tiles assume 16-bit operands; fp32 ones need twice the
        # shared memory and overflow SM8x's 100 KB.
        config = config | {
            "BLOCK_SIZE_M": min(config["BLOCK_SIZE_M"], 64),
            "BLOCK_SIZE_K": min(config["BLOCK_SIZE_K"], 32),
        }
    compute_type = _compute_type(dtype)
    expert_index = torch.arange(num_experts, device=x.device, dtype=torch.int32)
    chunk_of_expert = expert_index // chunk_experts
    local_expert = expert_index % chunk_experts

    chunks = []
    for start in range(0, num_experts, chunk_experts):
        expert_map = torch.where(
            chunk_of_expert == start // chunk_experts, local_expert, -1
        )
        aligned = moe_align_block_size(
            topk_ids,
            config["BLOCK_SIZE_M"],
            num_experts,
            expert_map,
            ignore_invalid_experts=True,
        )
        chunks.append((start, min(start + chunk_experts, num_experts), aligned))

    def gemm(a, weight, out, aligned, mul_routed_weight, k, num_input_tokens=None):
        sorted_ids, expert_ids, num_post_padded = aligned
        dispatch_fused_moe_kernel(
            a,
            weight,
            out,
            None,
            None,
            None,
            topk_weights,
            sorted_ids,
            expert_ids,
            num_post_padded,
            mul_routed_weight,
            k,
            config,
            compute_type=compute_type,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            num_input_tokens=num_input_tokens,
        )

    bounds = [(start, end) for start, end, _ in chunks]

    def run_pass(packed, host_resident, ggml_type, cols, a, out, routed, k, n_in):
        source = _StagedChunks(packed, bounds, host_resident, x.device)
        for index, (_, _, aligned) in enumerate(chunks):
            weight = _dequantize(source.get(index), ggml_type, cols, dtype)
            source.release(index)
            gemm(a, weight, out, aligned, routed, k, num_input_tokens=n_in)
        source.close()

    gate_up = torch.empty(num_tokens, top_k, w13_rows, dtype=dtype, device=x.device)
    run_pass(w13, w13_host_resident, w13_type, hidden, x, gate_up, False, top_k, None)
    activated = activation(gate_up.view(-1, w13_rows))
    del gate_up

    down = torch.empty(num_tokens, top_k, hidden, dtype=dtype, device=x.device)
    run_pass(
        w2,
        w2_host_resident,
        w2_type,
        intermediate,
        activated,
        down,
        True,
        1,
        num_tokens,
    )

    out = torch.empty_like(x)
    ops.moe_sum(down, out)
    return out
