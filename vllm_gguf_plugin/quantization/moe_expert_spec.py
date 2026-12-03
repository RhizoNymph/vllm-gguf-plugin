# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shapes and ggml types of GGUF MoE expert tensors, known before model init.

The GGUF loader reads every tensor's type and shape before the model is built.
Recording them per fused-MoE module lets ``GGUFMoEMethod.create_weights``
allocate real packed ``uint8`` expert parameters instead of lazily
materialized ones, so vLLM's weight offloader (``--cpu-offload-params
experts``) sees and moves them at construction time.

Expert tensors are recognised from their *mapped* (HF-side) names: every GGUF
weights adapter maps a stacked expert tensor onto ``<module>.experts.0.<proj>``
and lets the loader split it per expert. ``<module>.experts`` is the prefix of
vLLM's fused-MoE module for that layer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

import gguf
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType

from ..gguf_compat import Q2_0
from .utils import DEQUANT_TYPES


class GGUFMoESpecError(ValueError):
    """GGUF expert tensors that cannot back a fused-MoE layer."""


class ExpertProjection(StrEnum):
    GATE = "gate"
    UP = "up"
    GATE_UP = "gate_up"
    DOWN = "down"


_PROJECTION_NAMES: Mapping[str, ExpertProjection] = {
    "gate_proj": ExpertProjection.GATE,
    "w1": ExpertProjection.GATE,
    "up_proj": ExpertProjection.UP,
    "w3": ExpertProjection.UP,
    "gate_up_proj": ExpertProjection.GATE_UP,
    "down_proj": ExpertProjection.DOWN,
    "w2": ExpertProjection.DOWN,
}

_EXPERT_NAME = re.compile(
    r"^(?P<module>.+\.experts)\.0\.(?P<proj>"
    + "|".join(_PROJECTION_NAMES)
    + r")\.weight$"
)


@dataclass(frozen=True, slots=True)
class GGUFTensorInfo:
    """A GGUF tensor's name, ggml type and shape in ggml order.

    ``shape[0]`` is the number of elements per row; for stacked experts the
    shape is ``(row_elements, rows, num_experts)``.
    """

    name: str
    ggml_type: int
    shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class GGUFExpertTensorSpec:
    """One stacked expert weight (w13 or w2) as the kernels store it."""

    ggml_type: int
    num_experts: int
    rows: int
    row_elements: int

    @property
    def block_size(self) -> int:
        return GGML_QUANT_SIZES[GGMLQuantizationType(self.ggml_type)][0]

    @property
    def block_bytes(self) -> int:
        return GGML_QUANT_SIZES[GGMLQuantizationType(self.ggml_type)][1]

    @property
    def row_bytes(self) -> int:
        return self.row_elements // self.block_size * self.block_bytes


@dataclass(frozen=True, slots=True)
class GGUFMoEExpertSpec:
    """The packed w13 (gate then up) and w2 (down) weights of one MoE layer."""

    w13: GGUFExpertTensorSpec
    w2: GGUFExpertTensorSpec

    def w13_param_shape(
        self,
        num_local_experts: int,
        intermediate_per_partition: int,
        hidden_size: int,
        tp_size: int,
    ) -> tuple[int, int, int]:
        """Shape of this rank's ``w13_weight``: TP splits the rows."""
        self._check_model(intermediate_per_partition, hidden_size, tp_size)
        return (num_local_experts, 2 * intermediate_per_partition, self.w13.row_bytes)

    def w2_param_shape(
        self,
        num_local_experts: int,
        intermediate_per_partition: int,
        hidden_size: int,
        tp_size: int,
    ) -> tuple[int, int, int]:
        """Shape of this rank's ``w2_weight``: TP splits the packed columns."""
        self._check_model(intermediate_per_partition, hidden_size, tp_size)
        if intermediate_per_partition % self.w2.block_size:
            raise GGUFMoESpecError(
                f"Tensor parallel size {tp_size} splits the expert down "
                f"projection into {intermediate_per_partition} columns, which "
                f"is not a whole number of {self.w2.block_size}-element ggml "
                "blocks"
            )
        row_bytes = (
            intermediate_per_partition // self.w2.block_size * self.w2.block_bytes
        )
        return (num_local_experts, hidden_size, row_bytes)

    def _check_model(
        self, intermediate_per_partition: int, hidden_size: int, tp_size: int
    ) -> None:
        if self.w13.row_elements != hidden_size or self.w2.rows != hidden_size:
            raise GGUFMoESpecError(
                f"GGUF experts have hidden size {self.w13.row_elements} "
                f"(down rows {self.w2.rows}), the model expects {hidden_size}"
            )
        intermediate = intermediate_per_partition * tp_size
        if self.w13.rows != 2 * intermediate or self.w2.row_elements != intermediate:
            raise GGUFMoESpecError(
                f"GGUF experts have intermediate size {self.w2.row_elements} "
                f"(gate+up rows {self.w13.rows}), the model expects "
                f"{intermediate}"
            )


def read_gguf_tensor_infos(gguf_files: Iterable[str]) -> list[GGUFTensorInfo]:
    """Read every tensor's name, type and shape without reading its data."""
    return [
        GGUFTensorInfo(
            tensor.name,
            int(tensor.tensor_type),
            tuple(int(dim) for dim in tensor.shape),
        )
        for gguf_file in gguf_files
        for tensor in gguf.GGUFReader(gguf_file).tensors
    ]


def _served_type(ggml_type: int) -> int:
    """The type the loader yields: Q2_0 is transcoded to Q4_0 (gguf_compat)."""
    return int(GGMLQuantizationType.Q4_0) if ggml_type == Q2_0 else ggml_type


def _tensor_spec(info: GGUFTensorInfo, module: str) -> GGUFExpertTensorSpec:
    if len(info.shape) != 3:
        raise GGUFMoESpecError(
            f"Stacked expert tensor {info.name} for {module} has shape "
            f"{info.shape}, expected (row elements, rows, experts)"
        )
    row_elements, rows, num_experts = info.shape
    return GGUFExpertTensorSpec(
        ggml_type=_served_type(info.ggml_type),
        num_experts=num_experts,
        rows=rows,
        row_elements=row_elements,
    )


def _merge_gate_up(
    module: str,
    gate: GGUFExpertTensorSpec,
    up: GGUFExpertTensorSpec,
) -> GGUFExpertTensorSpec:
    if gate != up:
        raise GGUFMoESpecError(
            f"{module}: gate and up expert tensors must share ggml type and "
            f"shape to fuse into w13, got {gate} and {up}"
        )
    return GGUFExpertTensorSpec(
        ggml_type=gate.ggml_type,
        num_experts=gate.num_experts,
        rows=2 * gate.rows,
        row_elements=gate.row_elements,
    )


def _layer_spec(
    module: str,
    parts: Mapping[ExpertProjection, GGUFExpertTensorSpec],
) -> GGUFMoEExpertSpec | None:
    down = parts.get(ExpertProjection.DOWN)
    if ExpertProjection.GATE_UP in parts:
        w13 = parts[ExpertProjection.GATE_UP]
    elif ExpertProjection.GATE in parts and ExpertProjection.UP in parts:
        w13 = _merge_gate_up(
            module, parts[ExpertProjection.GATE], parts[ExpertProjection.UP]
        )
    else:
        return None
    if down is None:
        return None
    if not {w13.ggml_type, down.ggml_type} <= {int(t) for t in DEQUANT_TYPES}:
        # Unquantized experts keep the lazily materialized parameters.
        return None
    if w13.num_experts != down.num_experts:
        raise GGUFMoESpecError(
            f"{module}: gate/up tensors hold {w13.num_experts} experts, down "
            f"holds {down.num_experts}"
        )
    return GGUFMoEExpertSpec(w13=w13, w2=down)


def build_moe_expert_specs(
    tensors: Iterable[GGUFTensorInfo],
    name_map: Mapping[str, str],
) -> dict[str, GGUFMoEExpertSpec]:
    """Expert specs keyed by fused-MoE module prefix (HF-side names).

    Only tensors whose mapped name is ``<module>.experts.0.<proj>.weight`` are
    considered. Layers with unquantized or incomplete expert tensors get no
    spec, which keeps their parameters lazily materialized.
    """
    parts: dict[str, dict[ExpertProjection, GGUFExpertTensorSpec]] = {}
    for info in tensors:
        mapped = name_map.get(info.name)
        if mapped is None or (match := _EXPERT_NAME.match(mapped)) is None:
            continue
        module = match["module"]
        projection = _PROJECTION_NAMES[match["proj"]]
        parts.setdefault(module, {})[projection] = _tensor_spec(info, module)
    return {
        module: spec
        for module, layer_parts in parts.items()
        if (spec := _layer_spec(module, layer_parts)) is not None
    }
