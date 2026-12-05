# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GLM-5.3-Flash weight stream: GGUF tensors (under their stream names)
into the HF-named tensors vLLM's ``Glm5NextForConditionalGeneration`` loads.

* Packed tensors of modules the model builds with the GGUF quant method keep
  their ``weight_type`` companion (emitted just before the tensor).
* Packed tensors of modules the model builds unquantized (mHC mixing
  matrices, indexer ``wk`` / k-pool gate, MTP ``eh_proj``) are dequantized on
  the CPU; ``kv_b_proj`` is rebuilt from ``attn_k_b`` and ``attn_v_b`` in
  bfloat16.
* Routed experts are split per expert (``…mlp.experts.<e>.<proj>.weight``,
  each with its type), the layout vLLM's expert mapping loads.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property

import gguf
import torch
from gguf import GGMLQuantizationType

from ...pipeline import PipelineStage, keep_for_stage
from ...weight_utils import weight_type_name
from ..base import GGUFWeight
from .metadata import Glm5NextGGUFMetadata
from .names import (
    DEQUANT_CONVERSIONS,
    Conversion,
    TensorTarget,
    glm5next_targets,
    split_block,
)

_DENSE_TYPES = frozenset(
    {GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16}
)
_PAIRS = {
    Conversion.KV_B_K: Conversion.KV_B_V,
    Conversion.PATCH_EMBED_T0: Conversion.PATCH_EMBED_T1,
}
_PAIRS |= {second: first for first, second in _PAIRS.items()}


def rebuild_kv_b(k_b: torch.Tensor, v_b: torch.Tensor) -> torch.Tensor:
    """``kv_b_proj [H * (nope + v), kv_lora]`` from ``k_b [H, kv_lora, nope]``
    and ``v_b [H, v, kv_lora]`` (llama.cpp splits ``kv_b.view(H, nope + v,
    kv_lora)`` and transposes the k half)."""
    heads, lora, nope = k_b.shape
    if v_b.shape[0] != heads or v_b.shape[2] != lora:
        raise ValueError(
            f"attn_k_b {tuple(k_b.shape)} and attn_v_b {tuple(v_b.shape)} do not "
            "belong to one kv_b_proj"
        )
    kv = torch.cat([k_b.transpose(1, 2), v_b], dim=1)
    return kv.reshape(heads * (nope + v_b.shape[1]), lora)


def merge_patch_embed(t0: torch.Tensor, t1: torch.Tensor) -> torch.Tensor:
    """The conv3d patch embedding ``[O, C, 2, P, P]`` from its two temporal
    slices ``[O, C, P, P]`` (``v.patch_embd.weight`` and ``….weight.1``)."""
    return torch.stack([t0, t1], dim=2)


_DEQUANT_CHUNK_ROWS = 16384


def dequantize(
    weight: torch.Tensor, weight_type: int, dtype: torch.dtype
) -> torch.Tensor:
    """Packed ggml rows ``[..., bytes]`` -> ``[..., values]`` in *dtype*, on
    the CPU, a chunk of rows at a time."""
    qtype = GGMLQuantizationType(weight_type)
    block, type_size = gguf.GGML_QUANT_SIZES[qtype]
    rows = weight.reshape(-1, weight.shape[-1]).cpu()
    cols = rows.shape[-1] // type_size * block
    out = torch.empty(rows.shape[0], cols, dtype=dtype)
    for start in range(0, rows.shape[0], _DEQUANT_CHUNK_ROWS):
        chunk = rows[start : start + _DEQUANT_CHUNK_ROWS].numpy()
        values = gguf.quants.dequantize(chunk, qtype)
        out[start : start + chunk.shape[0]] = torch.from_numpy(values)
    return out.reshape(*weight.shape[:-1], cols)


def _dense(
    weight: torch.Tensor, weight_type: int | None, dtype: torch.dtype
) -> torch.Tensor:
    """Dense values of a stream tensor: packed ones dequantized to *dtype*,
    dense ones unchanged (vLLM casts them to the parameter dtype)."""
    if weight_type is None:
        return weight
    return dequantize(weight, weight_type, dtype)


@dataclass(frozen=True)
class Glm5NextLoadPlan:
    """The GGUF tensors one rank loads and what becomes of each."""

    targets: Mapping[str, TensorTarget]

    @cached_property
    def name_map(self) -> dict[str, str]:
        """GGUF name -> stream name (the loader's name map)."""
        return {name: target.stream_name for name, target in self.targets.items()}

    @cached_property
    def by_stream(self) -> dict[str, TensorTarget]:
        return {target.stream_name: target for target in self.targets.values()}

    @cached_property
    def type_companions(self) -> dict[str, str]:
        """``weight_type`` companion name -> stream name."""
        return {
            weight_type_name(stream): stream
            for stream in self.by_stream
            if "weight" in stream
        }


def _check_pairs(targets: Mapping[str, TensorTarget]) -> None:
    """Both halves of every kv_b_proj and of the patch embedding, or neither."""
    halves: dict[str, set[Conversion]] = {}
    for target in targets.values():
        if target.conversion in _PAIRS:
            halves.setdefault(target.hf_name, set()).add(target.conversion)
    incomplete = sorted(name for name, parts in halves.items() if len(parts) != 2)
    if incomplete:
        raise ValueError(f"GGUF holds only one half of {incomplete}")


def build_load_plan(
    types: Mapping[str, GGMLQuantizationType] | Iterable[str],
    meta: Glm5NextGGUFMetadata,
    *,
    stage: PipelineStage | None = None,
    include_vision: bool = True,
    nextn_only: bool = False,
    vision_depth: int | None = None,
) -> Glm5NextLoadPlan:
    """Plan the weight stream of one rank.

    Every tensor is mapped (unknown ones raise) before the selection:
    *stage* keeps this pipeline rank's layers (the main model never loads
    the NextN block); *nextn_only* keeps only the NextN block (the MTP
    draft); *include_vision* keeps the mmproj tensors (first stage only).
    """
    targets = glm5next_targets(types, meta, vision_depth=vision_depth)
    trunk = meta.num_trunk_layers
    stage = stage or PipelineStage.single(trunk)
    selected: dict[str, TensorTarget] = {}
    for name, target in targets.items():
        is_vision = name.startswith(("v.", "mm."))
        if nextn_only:
            block = split_block(name)
            keep = block is not None and block[0] >= trunk
        elif is_vision and not include_vision:
            keep = False
        else:
            keep = keep_for_stage(name, stage, num_layers=trunk)
        if keep:
            selected[name] = target
    _check_pairs(selected)
    return Glm5NextLoadPlan(targets=selected)


def _type_tensor(weight_type: int) -> torch.Tensor:
    return torch.tensor(int(weight_type))


def _per_expert(
    target: TensorTarget, weight: torch.Tensor, weight_type: int | None
) -> Iterable[GGUFWeight]:
    for expert, rows in enumerate(weight.unbind(0)):
        name = target.hf_name.format(e=expert)
        if weight_type is not None:
            yield weight_type_name(name), _type_tensor(weight_type)
        yield name, rows


def _join(
    conversion: Conversion, parts: Mapping[Conversion, torch.Tensor]
) -> torch.Tensor:
    if conversion in (Conversion.KV_B_K, Conversion.KV_B_V):
        kv_b = rebuild_kv_b(parts[Conversion.KV_B_K], parts[Conversion.KV_B_V])
        return kv_b.to(torch.bfloat16)
    return merge_patch_embed(
        parts[Conversion.PATCH_EMBED_T0], parts[Conversion.PATCH_EMBED_T1]
    )


def glm5next_weights(
    weights: Iterable[GGUFWeight], plan: Glm5NextLoadPlan
) -> Iterable[GGUFWeight]:
    """Convert the GGUF weight stream (stream names, ``weight_type``
    companions before their tensors) into the tensors vLLM loads."""
    pending_types: dict[str, int] = {}
    halves: dict[str, dict[Conversion, torch.Tensor]] = {}
    for name, weight in weights:
        companion_of = plan.type_companions.get(name)
        if companion_of is not None:
            pending_types[companion_of] = int(weight)
            continue
        target = plan.by_stream.get(name)
        if target is None:
            raise RuntimeError(f"GGUF stream tensor {name!r} is not in the load plan")
        weight_type = pending_types.pop(name, None)
        if (
            weight_type is not None
            and GGMLQuantizationType(weight_type) in _DENSE_TYPES
        ):
            weight_type = None
        conversion = target.conversion
        match conversion:
            case Conversion.NONE:
                if weight_type is not None:
                    yield weight_type_name(target.hf_name), _type_tensor(weight_type)
                yield target.hf_name, weight
            case Conversion.DEQUANT_F32:
                yield target.hf_name, _dense(weight, weight_type, torch.float32)
            case Conversion.DEQUANT_BF16:
                yield target.hf_name, _dense(weight, weight_type, torch.bfloat16)
            case Conversion.A_LOG:
                values = _dense(weight, weight_type, torch.float32).float()
                yield target.hf_name, torch.log(-values)
            case Conversion.CONV:
                values = _dense(weight, weight_type, torch.float32)
                yield (
                    target.hf_name,
                    values.reshape(values.shape[0], 1, values.shape[-1]),
                )
            case Conversion.EXPERTS:
                yield from _per_expert(target, weight, weight_type)
            case _ if conversion in _PAIRS:
                parts = halves.setdefault(target.hf_name, {})
                parts[conversion] = _dense(weight, weight_type, torch.float32)
                if len(parts) == 2:
                    del halves[target.hf_name]
                    yield target.hf_name, _join(conversion, parts)
            case _:
                raise AssertionError(conversion)
    if pending_types:
        raise RuntimeError(
            f"ggml type companions (weight_type) without their tensor: "
            f"{sorted(pending_types)}"
        )
    if halves:
        raise RuntimeError(
            "GGUF stream ended with half of a split tensor (kv_b_proj from "
            f"attn_k_b + attn_v_b, or the patch embedding): {sorted(halves)}"
        )


__all__ = [
    "DEQUANT_CONVERSIONS",
    "Glm5NextLoadPlan",
    "build_load_plan",
    "dequantize",
    "glm5next_weights",
    "merge_patch_embed",
    "rebuild_kv_b",
]
