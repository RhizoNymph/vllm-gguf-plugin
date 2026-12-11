# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from enum import StrEnum
from typing import assert_never

import gguf
import torch
from gguf import GGMLQuantizationType as WeightType
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import direct_register_custom_op

from .. import ops
from .layout import GGUFLinearLayout
from .params import (
    GGUFUninitializedWeightParameter,
    GGUFUninitializedWeightTypeParameter,
    GGUFWeightParameter,
    _gguf_ordered_shard_ids,
    _materialize_gguf_weight_parameter,
    _materialize_gguf_weight_type_parameter,
    _resolve_gguf_weight_loader,
    _resolve_gguf_weight_type_loader,
)
from .utils import (
    DEQUANT_TYPES,
    IMATRIX_QUANT_TYPES,
    MMQ_QUANT_TYPES,
    MMVQ_QUANT_TYPES,
    UNQUANTIZED_TYPES,
)

logger = init_logger(__name__)

# Batch size at or above which the fused MMQ kernel loses to
# dequantize-then-cuBLAS, so prefill-shaped GEMMs take the dequant path instead.
#
# `mul_mat_q4_K` computes a 32x4 output tile -- one output per thread over the
# full K loop -- so operand-fetch instructions vastly outnumber math. Nsight
# Compute on an RTX 3090 (M=684, 5120x17408 Q4_K) shows Mem Pipes Busy at 95.44%
# while DRAM sits at 46.63% and the tensor pipes are completely idle, giving
# ~5.7 TFLOP/s *flat* from M=32 to M=8192 -- 8% of the card's fp16 peak, and
# batch-independent, so larger batches cannot help.
#
# Materializing bf16 weights and calling cuBLAS reaches ~55 TFLOP/s (77% of peak,
# via a 256x128 tensor-core tile): 9.5x for Q4_K, 12.4x Q5_K, 12.7x Q6_K at
# M=2048, and still ~8.9x ahead even paying a full dequantization on every call.
# Crossover is near M=32. Accuracy also improves 6-8x, because MMQ additionally
# quantizes activations to int8 (`quantize_q8_1`) whereas this path keeps bf16.
#
# Measured end to end on Qwen3.6-27B-UD-Q4_K_XL (RTX 3090, torch.compile +
# CUDA graphs): prefill 105.8 -> 692.3 tok/s (6.54x), mean TTFT 43.9 -> 6.7 s,
# for 7.6% less KV cache (peak activation grows by the transient bf16 weight,
# ~0.29 GiB here). Decode is untouched: decode batches are <= max_num_seqs, far
# below this threshold, so they still take the MMVQ/MMQ path.
#
# Opt-in for now: the numbers above come from a single model on a single GPU
# (RTX 3090, sm_86), so the default stays 0 (always MMQ, unchanged behaviour)
# until validated more widely. Set VLLM_GGUF_MMQ_SAFE=32 to enable.
_MMQ_SAFE = int(os.environ.get("VLLM_GGUF_MMQ_SAFE", "0"))


# VLLM_GGUF_MMA_MMQ=1 routes ggml_mul_mat_a8 to llama.cpp's tensor-core MMQ
# (gguf_kernel.cu). Its cost is flat from 2 to 16 rows, while mmvq re-does the
# dequantize-and-dot work for every row, so with it on, small batches (MTP
# verification, a few concurrent decodes) switch from mmvq earlier. RTX 3090,
# Qwen3.8-Flash-Next shapes, us per call (mmvq_bench.py, CUDA graph replay):
#   Q6_K [10240x2560]  M1 vec 37 / mma 45, M2 50 / 45, M3 63 / 45, M8 141 / 46
#   Q6_K [248320x2560] M1 741 / 764, M2 1102 / 765, M3 1426 / 773
#   Q6_K [640x2560]    M4 12.7 / 13.7, M6 16.5 / 13.5
#   Q8_0 [10240x2560]  M3 44.6 / 48.1, M4 57.3 / 48.3
#   Q8_0 [2560x640]    M6 10.5 / 13.1, M8 13.0 / 13.1
# Rows from which the MMA path is used, for weights of at least
# _MMA_LARGE_WEIGHT_BYTES and for smaller ones (the MMA path's fixed cost,
# ~13 us for its quantize/convert launches, dominates small weights). Other
# types keep the mmvq thresholds below.
_MMA_MMQ = os.environ.get("VLLM_GGUF_MMA_MMQ", "0") not in ("", "0")
_MMA_MIN_ROWS = {
    int(WeightType.Q6_K): (2, 6),
    int(WeightType.Q8_0): (4, 8),
}
_MMA_LARGE_WEIGHT_BYTES = 4 * 1024 * 1024
# Q6_K batches of up to this many rows take the interleaved mmvq kernel
# (csrc/gguf/mmvq_il.cuh: each weight block decoded once for every row, one
# vector load per activation int), which beats the tensor-core MMQ at every
# size up to 8. RTX 3090, us per call, il / mma: Q6_K [10240x2560] M1 27.6 /
# 44.6, M4 30.6 / 45.2, M8 46.2 / 45.7; [2560x6144] M4 21.4 / 32.9, M8 28.1 /
# 33.1. Opt-in like the other small-batch switches (measured on one GPU
# model): VLLM_GGUF_MMVQ_IL=1, read here and once by the extension.
_MMVQ_IL_MAX_ROWS = 8
_MMVQ_IL = os.environ.get("VLLM_GGUF_MMVQ_IL", "0") not in ("", "0")
_MMVQ_IL_TYPES = {int(WeightType.Q6_K)}


class GGUFW8A8ConfigError(ValueError):
    """VLLM_GGUF_W8A8 / VLLM_GGUF_W8A8_TYPES hold an unsupported value."""


_W8A8_GROUPS = (128, 256)
_W8A8_DEFAULT_GROUP = 128


def _parse_w8a8_group(raw: str) -> int:
    """VLLM_GGUF_W8A8: unset / "0" -> 0 (off), "1" -> the default group, or a group
    size (K values per int8 scale) from _W8A8_GROUPS."""
    raw = raw.strip()
    if raw in ("", "0"):
        return 0
    if raw == "1":
        return _W8A8_DEFAULT_GROUP
    if raw.isdigit() and int(raw) in _W8A8_GROUPS:
        return int(raw)
    raise GGUFW8A8ConfigError(
        f"VLLM_GGUF_W8A8={raw!r}: expected 0, 1 or one of {_W8A8_GROUPS}"
    )


# Weight types the W8A8 kernel can decode, and the default subset it is used for.
# Re-quantising Q6_K / Q8_0 to int8 adds a second rounding that MMQ (which keeps
# their weights exact) does not: on real Qwen3.6-27B prefill activations W8A8 at
# G=128 is ~1.6e-2 relative error there vs ~0.9e-2 for MMQ, while on Q4_K / Q5_K
# it is below MMQ (1.4e-2 vs 1.7e-2 median). End to end, all four types moved
# greedy replies at non-tie margins (up to 0.875 nats), so by default only Q4_K
# and Q5_K -- 79% of that model's GEMM FLOPs -- take W8A8.
_W8A8_TYPE_IDS = {
    "Q8_0": int(WeightType.Q8_0),
    "Q4_K": int(WeightType.Q4_K),
    "Q5_K": int(WeightType.Q5_K),
    "Q6_K": int(WeightType.Q6_K),
}
_W8A8_DEFAULT_TYPES = "Q4_K,Q5_K"


def _parse_w8a8_types(raw: str) -> frozenset[int]:
    """VLLM_GGUF_W8A8_TYPES: comma-separated GGUF type names (default Q4_K,Q5_K)."""
    names = [n.strip().upper() for n in (raw or _W8A8_DEFAULT_TYPES).split(",") if n.strip()]
    unknown = [n for n in names if n not in _W8A8_TYPE_IDS]
    if unknown or not names:
        raise GGUFW8A8ConfigError(
            f"VLLM_GGUF_W8A8_TYPES={raw!r}: expected names from {sorted(_W8A8_TYPE_IDS)}"
        )
    return frozenset(_W8A8_TYPE_IDS[n] for n in names)


# Group-scaled int8 tensor-core GEMM for prefill (csrc/gguf/w8a8). With it on,
# GEMMs that would take the dequantize+cuBLAS path (M >= VLLM_GGUF_MMQ_SAFE)
# instead re-quantise the GGUF weight and the activations to int8 with one fp32
# scale per (row, group of K values) and run on the int8 MMA, which has twice
# the bf16 tensor-core rate on sm_86. It only replaces dequantize+cuBLAS, so it
# needs VLLM_GGUF_MMQ_SAFE > 0; batches below that threshold keep mmvq / MMQ
# (and the tensor-core MMQ under VLLM_GGUF_MMA_MMQ). Off by default: it trades
# accuracy (int8 activations, the MMQ numerics class decode already uses) for
# prefill speed.
_W8A8_GROUP = _parse_w8a8_group(os.environ.get("VLLM_GGUF_W8A8", ""))
_W8A8_TYPES = _parse_w8a8_types(os.environ.get("VLLM_GGUF_W8A8_TYPES", ""))
# The kernels load operands 16 bytes at a time.
_W8A8_ALIGN = 16
if _W8A8_GROUP and _MMQ_SAFE <= 0:
    logger.warning(
        "w8a8 prefill GEMM inactive: VLLM_GGUF_W8A8=%d replaces dequant+cuBLAS, "
        "which needs VLLM_GGUF_MMQ_SAFE > 0 (mmq_safe=%d)",
        _W8A8_GROUP,
        _MMQ_SAFE,
    )


def _whole_mma_steps(weight: torch.Tensor, weight_type: int) -> bool:
    """Whether rows are whole 256-value MMA steps (else the MMA path is not
    taken for this weight; see ggml_mul_mat_a8)."""
    block_size, type_size = gguf.GGML_QUANT_SIZES[WeightType(int(weight_type))]
    return weight.shape[-1] // type_size * block_size % 256 == 0


def _mmvq_max_rows(weight: torch.Tensor, weight_type: int) -> int:
    """Largest batch the mmvq kernel takes for this weight."""
    if _MMVQ_IL and int(weight_type) in _MMVQ_IL_TYPES:
        return _MMVQ_IL_MAX_ROWS
    if _MMA_MMQ and int(weight_type) in _MMA_MIN_ROWS and _whole_mma_steps(weight, weight_type):
        large, small = _MMA_MIN_ROWS[int(weight_type)]
        nbytes = weight.numel() * weight.element_size()
        return (large if nbytes >= _MMA_LARGE_WEIGHT_BYTES else small) - 1
    if weight_type in IMATRIX_QUANT_TYPES:
        return 8 if weight.shape[0] > 5120 else 16
    return 2 if weight.shape[0] > 5120 else 6


def _dequant_gemm(
    x: torch.Tensor, weight: torch.Tensor, weight_type: int
) -> torch.Tensor:
    """Dequantize `weight` to `x.dtype`, then a plain (tensor-core) GEMM."""
    block_size, type_size = gguf.GGML_QUANT_SIZES[weight_type]
    shape = (weight.shape[0], weight.shape[1] // type_size * block_size)
    dequantized = ops.ggml_dequantize(weight, weight_type, *shape, x.dtype)
    return x @ dequantized.T


def _prefer_dequant_gemm(x: torch.Tensor, weight_type: int) -> bool:
    """True when this GEMM is large enough that MMQ is the slower choice."""
    return _MMQ_SAFE > 0 and x.shape[0] >= _MMQ_SAFE and weight_type in DEQUANT_TYPES


def _w8a8_applies(x: torch.Tensor, weight: torch.Tensor, weight_type: int) -> bool:
    """True when the W8A8 GEMM is enabled for this weight type and computes this
    GEMM: CUDA bf16/fp16 activations, 16-byte aligned operands (a shard packed
    after a Q6_K / Q8_0 one may not be) and a shape the kernel tiles."""
    if not _W8A8_GROUP or int(weight_type) not in _W8A8_TYPES:
        return False
    if x.dtype not in (torch.bfloat16, torch.float16) or not ops.w8a8_available(x):
        return False
    if not weight.is_contiguous():
        return False
    if x.data_ptr() % _W8A8_ALIGN or weight.data_ptr() % _W8A8_ALIGN:
        return False
    block_size, type_size = gguf.GGML_QUANT_SIZES[WeightType(int(weight_type))]
    cols = weight.shape[1] // type_size * block_size
    return cols == x.shape[1] and ops.w8a8_supported(
        int(weight_type), weight.shape[0], cols, _W8A8_GROUP
    )


class GGUFDenseGemm(StrEnum):
    """Kernel path of one dense GGUF GEMM (see select_dense_gemm)."""

    UNQUANTIZED = "unquantized"
    MMVQ = "mmvq"
    W8A8 = "w8a8"
    DEQUANT = "dequant"
    MMQ = "mmq"


def select_dense_gemm(
    x: torch.Tensor, weight: torch.Tensor, weight_type: int
) -> GGUFDenseGemm:
    """Pick the kernel for ``x @ weight.T``; ``x`` is already dense (contiguous).

    Precedence, first match wins:
      1. UNQUANTIZED: F32 / F16 / BF16 weights, a plain matmul.
      2. MMVQ: rows <= _mmvq_max_rows (raised by VLLM_GGUF_MMVQ_IL, lowered by
         VLLM_GGUF_MMA_MMQ for the types it measures).
      3. M >= VLLM_GGUF_MMQ_SAFE (> 0): W8A8 when VLLM_GGUF_W8A8 is on and
         _w8a8_applies, else DEQUANT (dequantize + cuBLAS).
      4. MMQ: ggml_mul_mat_a8, which runs llama.cpp's tensor-core MMQ under
         VLLM_GGUF_MMA_MMQ and the dp4a MMQ otherwise.
      5. DEQUANT for types without an MMQ kernel.
    """
    if weight_type in UNQUANTIZED_TYPES:
        return GGUFDenseGemm.UNQUANTIZED
    if (
        x.shape[0] <= _mmvq_max_rows(weight, weight_type)
        and weight_type in MMVQ_QUANT_TYPES
    ):
        return GGUFDenseGemm.MMVQ
    if _prefer_dequant_gemm(x, weight_type):
        if _w8a8_applies(x, weight, weight_type):
            return GGUFDenseGemm.W8A8
        return GGUFDenseGemm.DEQUANT
    if weight_type in MMQ_QUANT_TYPES:
        return GGUFDenseGemm.MMQ
    if weight_type in DEQUANT_TYPES:
        return GGUFDenseGemm.DEQUANT
    raise NotImplementedError(
        f"Unsupported GGUF quantization type: {WeightType(weight_type)}"
    )


def _fused_mul_mat_gguf(
    x: torch.Tensor, weight: torch.Tensor, weight_type: int
) -> torch.Tensor:
    if x.shape[0] == 0:
        return torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)
    # The ggml kernels read x as dense rows (row stride == width); a view into
    # a wider fused projection (e.g. KDA's f_a / g_a slices) is not.
    if weight_type not in UNQUANTIZED_TYPES:
        x = x.contiguous()
    match select_dense_gemm(x, weight, weight_type):
        case GGUFDenseGemm.UNQUANTIZED:
            if weight.dtype != x.dtype:
                weight = weight.to(x.dtype)
            return x @ weight.T
        case GGUFDenseGemm.MMVQ:
            return ops.ggml_mul_mat_vec_a8(weight, x, weight_type, weight.shape[0])
        case GGUFDenseGemm.W8A8:
            return ops.ggml_mul_mat_w8a8(
                weight, x, weight_type, weight.shape[0], _W8A8_GROUP
            )
        case GGUFDenseGemm.DEQUANT:
            return _dequant_gemm(x, weight, weight_type)
        case GGUFDenseGemm.MMQ:
            return ops.ggml_mul_mat_a8(weight, x, weight_type, weight.shape[0])
        case unreachable:
            assert_never(unreachable)


def _fused_mul_mat_gguf_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_type: int,
) -> torch.Tensor:
    return torch.empty(x.shape[0], weight.shape[0], dtype=x.dtype, device=x.device)


try:
    direct_register_custom_op(
        op_name="_fused_mul_mat_gguf",
        op_func=_fused_mul_mat_gguf,
        fake_impl=_fused_mul_mat_gguf_fake,
    )
    fused_mul_mat_gguf = torch.ops.vllm._fused_mul_mat_gguf
except AttributeError as error:
    raise error


def gguf_shard_weight(weight: torch.Tensor, shard: str) -> torch.Tensor:
    """One shard of a merged GGUF weight as a contiguous [rows, bytes] tensor:
    a view of the packed storage when shards have different widths, else the
    rows of the padded 2D weight (whole rows, also contiguous)."""
    start, end, size = weight.shard_offset_map[shard]
    byte_offsets = getattr(weight, "shard_byte_offset_map", None)
    if byte_offsets is None:
        return weight[start:end, :size]
    begin = byte_offsets[shard]
    return weight.data.view(-1)[begin : begin + (end - start) * size].view(
        end - start, size
    )


_FLAT_ALIGN = 16


def _shard_types(layer: torch.nn.Module) -> dict[int | str, int]:
    """ggml type of every loaded shard of a merged GGUF linear."""
    weight_type = layer.weight_type
    return {
        idx: weight_type.shard_weight_type.get(idx, weight_type.weight_type)
        for idx in layer.weight.shard_id
    }


def _flat_shard_groups(
    layout: dict[int | str, tuple[int, int, int, torch.dtype]],
    types: dict[int | str, int],
) -> list[tuple[int, int, int, torch.dtype, int]]:
    """Runs of consecutive flat shards with one ggml type, row width and dtype
    that sit back to back in the buffer, as ``(start, rows, cols, dtype,
    type)``: each run is one ``[rows, cols]`` matrix, so one GEMM (one
    activation quantization) serves all of its shards."""
    groups: list[tuple[int, int, int, torch.dtype, int]] = []
    for idx, (start, rows, cols, dtype) in layout.items():
        if groups:
            g_start, g_rows, g_cols, g_dtype, g_type = groups[-1]
            g_end = g_start + g_rows * g_cols * torch.empty((), dtype=g_dtype).element_size()
            if (g_type, g_cols, g_dtype) == (types[idx], cols, dtype) and g_end == start:
                groups[-1] = (g_start, g_rows + rows, g_cols, g_dtype, g_type)
                continue
        groups.append((start, rows, cols, dtype, types[idx]))
    return groups


def _flat_shard(
    weight: torch.Tensor, entry: tuple[int, int, int, torch.dtype]
) -> torch.Tensor:
    start, rows, cols, dtype = entry
    size = rows * cols * torch.empty((), dtype=dtype).element_size()
    return weight.data[start : start + size].view(dtype).view(rows, cols)


@register_weight_loader_v2_supported_method
class GGUFLinearMethod(LinearMethodBase):
    """Linear method for GGUF."""

    def __init__(
        self,
        quant_config,
        layout: GGUFLinearLayout | None = None,
    ) -> None:
        self.quant_config = quant_config
        self.layout = layout

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del output_size
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)
        fallback_weight_loader = extra_weight_attrs.pop("weight_loader", None)
        weight_loader = _resolve_gguf_weight_loader(layer, fallback_weight_loader)
        assert weight_loader is not None

        tensor_shape = (output_size_per_partition, input_size_per_partition)
        weight = GGUFUninitializedWeightParameter(requires_grad=False)
        set_weight_attrs(
            weight,
            {
                "weight_loader": weight_loader,
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        set_weight_attrs(weight, extra_weight_attrs)
        layer.register_parameter("weight", weight)

        weight_loader_type = _resolve_gguf_weight_type_loader(
            layer, fallback_weight_loader
        )
        assert weight_loader_type is not None
        weight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
        set_weight_attrs(
            weight_type,
            {
                "weight_loader": weight_loader_type,
                "weight_type": 0,
                "shard_weight_type": {},
                "num_elements": len(output_partition_sizes),
                "ignore_warning": True,
            },
        )
        set_weight_attrs(weight_type, extra_weight_attrs)
        layer.register_parameter("weight_type", weight_type)

        if self.layout is not None:
            set_weight_attrs(
                weight,
                {
                    "gguf_layout": self.layout,
                    "gguf_logical_input_size": input_size,
                    "gguf_weight_type_parameter": weight_type,
                },
            )

    def process_weights_after_loading(self, layer: torch.nn.Module):
        self._materialize_gguf_parameters(layer)
        weight_type = layer.weight_type.weight_type
        if not (weight_type in UNQUANTIZED_TYPES or weight_type in DEQUANT_TYPES):
            weight_type = WeightType(weight_type)
            raise ValueError(
                f"Unsupported GGUF quantization type {weight_type} in layer {layer}."
            )
        self._create_padded_weight_param(layer)

    def _materialize_gguf_parameters(self, layer: torch.nn.Module) -> None:
        self._materialize_weight(layer)
        self._materialize_weight_type(layer)

    def _materialize_weight(self, layer: torch.nn.Module) -> None:
        _materialize_gguf_weight_parameter(layer, "weight")

    def _materialize_weight_type(self, layer: torch.nn.Module) -> None:
        _materialize_gguf_weight_type_parameter(layer, "weight_type")

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        weight = layer.weight
        shard_id_map = weight.shard_id_map
        shard_id = weight.shard_id
        # A dense (F32/F16/BF16) shard beside quantized ones cannot share the
        # uint8 rows below: such shards are stored back to back, each read
        # back as its own dtype and type. Quantized shards of different types
        # take the packed layout below.
        if (
            len(weight.data_container) > 1
            and len({data.dtype for data in weight.data_container}) > 1
        ):
            self._create_flat_weight_param(layer)
            return
        if len(data_container := weight.data_container) > 1:
            dtype = {data.dtype for data in data_container}
            assert len(dtype) == 1, ValueError(
                f"Data container has mixed dtypes: {dtype}"
            )
            dtype = next(iter(dtype))
            padded_side = max(x.size(1) for x in data_container)
            concat_side = sum(x.size(0) for x in data_container)
            padded_data = torch.zeros(
                (concat_side, padded_side), dtype=dtype, device=weight.device
            )
            shard_offset_map = dict[str, tuple[int, int, int]]()
            ordered_shard_ids = _gguf_ordered_shard_ids(shard_id)
            # Shards of one width fill whole rows; shards of different widths
            # (mixed quant types, e.g. Q4_K q/k with a Q6_K v) are packed
            # back to back instead, so each one is a contiguous tensor
            # (`gguf_shard_weight`) and is not copied out on every forward.
            packed = len({data.size(1) for data in data_container}) > 1
            flat = padded_data.view(-1)
            current_offset = 0
            current_byte = 0
            shard_byte_offset_map = dict[str, int]()
            for idx in ordered_shard_ids:
                id_in_container = shard_id_map[idx]
                shard = data_container[id_in_container]
                start = current_offset
                end = start + shard.size(0)
                size = shard.size(1)
                if packed:
                    flat[current_byte : current_byte + shard.numel()].copy_(
                        shard.reshape(-1)
                    )
                else:
                    padded_data[start:end, :size] = shard
                shard_offset_map[idx] = (start, end, size)
                shard_byte_offset_map[idx] = current_byte
                current_offset = end
                current_byte += shard.numel()
            padded_param = GGUFWeightParameter(
                data=padded_data,
                weight_loader=weight.weight_loader,
                input_dim=weight.input_dim,
                output_dim=weight.output_dim,
                tensor_shape=weight.tensor_shape,
            )
            padded_param.data_container = []
            padded_param.shard_id = ordered_shard_ids
            padded_param.shard_id_map = dict(weight.shard_id_map)
            if hasattr(weight, "ignore_warning"):
                padded_param.ignore_warning = weight.ignore_warning
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            if packed:
                set_weight_attrs(
                    padded_param, {"shard_byte_offset_map": shard_byte_offset_map}
                )
            weight.data_container.clear()
            weight.shard_id.clear()
            weight.shard_id_map.clear()
            if weight.data.numel() > 0:
                weight.data = torch.empty(0, dtype=weight.dtype, device=weight.device)
            layer.register_parameter("weight", padded_param)

    def _create_flat_weight_param(self, layer: torch.nn.Module) -> None:
        """Store shards of different ggml types back to back in one byte
        buffer (16-byte aligned), without padding rows to the widest shard.

        Each shard is read back as its own type in :meth:`apply`; a dense
        (F32/F16/BF16) shard keeps its dtype through a view of its bytes.
        """
        weight = layer.weight
        ordered = _gguf_ordered_shard_ids(weight.shard_id)
        layout: dict[int | str, tuple[int, int, int, torch.dtype]] = {}
        offset = 0
        for idx in ordered:
            data = weight.data_container[weight.shard_id_map[idx]]
            offset = -(-offset // _FLAT_ALIGN) * _FLAT_ALIGN
            layout[idx] = (offset, data.shape[0], data.shape[1], data.dtype)
            offset += data.numel() * data.element_size()
        flat = torch.zeros(offset, dtype=torch.uint8, device=weight.device)
        for idx in ordered:
            start, rows, cols, dtype = layout[idx]
            data = weight.data_container[weight.shard_id_map[idx]].contiguous()
            flat[start : start + data.numel() * data.element_size()] = data.view(
                -1
            ).view(torch.uint8)
        flat_param = GGUFWeightParameter(
            data=flat,
            weight_loader=weight.weight_loader,
            input_dim=weight.input_dim,
            output_dim=weight.output_dim,
            tensor_shape=weight.tensor_shape,
        )
        flat_param.data_container = []
        flat_param.shard_id = ordered
        flat_param.shard_id_map = dict(weight.shard_id_map)
        if hasattr(weight, "ignore_warning"):
            flat_param.ignore_warning = weight.ignore_warning
        set_weight_attrs(
            flat_param,
            {
                "flat_shard_layout": layout,
                "flat_shard_groups": _flat_shard_groups(layout, _shard_types(layer)),
            },
        )
        weight.data_container.clear()
        weight.shard_id.clear()
        weight.shard_id_map.clear()
        if weight.data.numel() > 0:
            weight.data = torch.empty(0, dtype=weight.dtype, device=weight.device)
        layer.register_parameter("weight", flat_param)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from . import fused_mul_mat_gguf as fused_mul_mat_gguf_op

        if self.layout is not None:
            x = self.layout.input_to_gguf(x)
        # The GGUF kernels take 2D inputs, so flatten any leading batch dims
        lead_shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])

        groups = getattr(layer.weight, "flat_shard_groups", None)
        if groups is not None:
            parts = [
                fused_mul_mat_gguf_op(x, _flat_shard(layer.weight, group[:4]), group[4])
                for group in groups
            ]
            out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
            if bias is not None:
                out.add_(bias)
            return out.view(*lead_shape, -1)

        shard_id = layer.weight.shard_id
        if shard_id:
            shard_id = ["q", "k", "v"] if "q" in shard_id else shard_id
            weight = layer.weight
            fallback_wtype = layer.weight_type.weight_type
            shard_weight_types = [
                layer.weight_type.shard_weight_type.get(idx, fallback_wtype)
                for idx in shard_id
            ]
            if len(set(shard_weight_types)) == 1:
                out = fused_mul_mat_gguf_op(x, weight, shard_weight_types[0])
                if bias is not None:
                    out.add_(bias)
                return out.view(*lead_shape, -1)
            result = []
            for idx in shard_id:
                weight_type = layer.weight_type.shard_weight_type.get(
                    idx, fallback_wtype
                )
                result.append(
                    fused_mul_mat_gguf_op(x, gguf_shard_weight(weight, idx), weight_type)
                )
            out = torch.cat(result, axis=1)
        else:
            weight = layer.weight
            weight_type = layer.weight_type.weight_type
            out = fused_mul_mat_gguf_op(x, weight, weight_type)
        if bias is not None:
            out.add_(bias)
        return out.view(*lead_shape, -1)
