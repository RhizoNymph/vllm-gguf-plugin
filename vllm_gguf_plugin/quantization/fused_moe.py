# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
from functools import partial
from typing import Optional

import torch
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import direct_register_custom_op

from .. import ops
from .moe_expert_spec import GGUFMoEExpertSpec
from .moe_kernels import mask_padded_slots as _mask_padded_slots  # noqa: F401
from .moe_kernels import (
    grouped_vec_available,
    has_mma_tail,
    pad_for_mma,
    run_gguf_moe,
    select_moe_kernel,
)
from .params import (
    GGUFUninitializedWeightParameter,
    GGUFUninitializedWeightTypeParameter,
    _gguf_moe_expected_weight_type_loader,
    _gguf_moe_weight_loader,
    _gguf_moe_weight_type_loader,
)


@functools.cache
def _moe_mma_available(w13_type: int, w2_type: int, device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return ops.ggml_moe_mma_available(w13_type) and ops.ggml_moe_mma_available(
            w2_type
        )


def _fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weight_type: int,
    weight_type2: int,
    activation: str,
    w13_scale: Optional[torch.Tensor] = None,  # noqa: UP045 (op schema)
    w2_scale: Optional[torch.Tensor] = None,  # noqa: UP045
    situ_beta: float | None = None,
    situ_linear_beta: float | None = None,
    clamp_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    w1_host_resident: bool = False,
    w2_host_resident: bool = False,
) -> torch.Tensor:
    kernel = select_moe_kernel(
        num_tokens=x.shape[0],
        top_k=topk_ids.shape[1],
        num_experts=w1.shape[0],
        w13_type=weight_type,
        w2_type=weight_type2,
        host_resident=w1_host_resident or w2_host_resident,
        max_weight_bytes=max(w1.nbytes, w2.nbytes),
        mma_available=_moe_mma_available(weight_type, weight_type2, x.device)
        and has_mma_tail(w1, weight_type)
        and has_mma_tail(w2, weight_type2),
        grouped_vec=grouped_vec_available(weight_type, weight_type2),
    )
    return run_gguf_moe(
        kernel,
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        weight_type,
        weight_type2,
        activation,
        clamp_limit=clamp_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        w13_host_resident=w1_host_resident,
        w2_host_resident=w2_host_resident,
        w13_scale=w13_scale,
        w2_scale=w2_scale,
    )


def _gguf_moe_expert_scale_loader(
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    weight_name: str,
    shard_id: str,
    expert_id: int,
    return_success: bool = False,
) -> bool | None:
    """Load one expert's output scale (``…experts.<e>.<proj>.expert_scale``)."""
    del weight_name, shard_id
    param.data[expert_id] = loaded_weight.reshape(()).to(param.dtype)
    return True if return_success else None


def _fused_moe_gguf_fake(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    weight_type: int,
    weight_type2: int,
    activation: str,
    w13_scale: Optional[torch.Tensor] = None,  # noqa: UP045 (op schema)
    w2_scale: Optional[torch.Tensor] = None,  # noqa: UP045
    situ_beta: float | None = None,
    situ_linear_beta: float | None = None,
    clamp_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    w1_host_resident: bool = False,
    w2_host_resident: bool = False,
) -> torch.Tensor:
    return torch.empty_like(x)


try:
    direct_register_custom_op(
        op_name="_fused_moe_gguf",
        op_func=_fused_moe_gguf,
        fake_impl=_fused_moe_gguf_fake,
    )
    fused_moe_gguf = torch.ops.vllm._fused_moe_gguf
except AttributeError as error:
    raise error


def _is_host_resident(param: torch.Tensor) -> bool:
    """Whether UVA weight offloading left *param* in pinned host memory."""
    return getattr(param, "_vllm_is_uva_offloaded", False)


class GGUFMoEMethod(FusedMoEMethodBase):
    """MoE method for GGUF."""

    def __init__(
        self,
        quant_config,
        moe: FusedMoEConfig,
        expert_spec: GGUFMoEExpertSpec | None = None,
    ):
        super().__init__(moe)
        self.quant_config = quant_config
        self.expert_spec = expert_spec

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del params_dtype
        base_weight_loader = extra_weight_attrs.pop("weight_loader")
        if getattr(self.quant_config, "moe_expert_scales", False):
            # ggml's per-expert ``.scale`` beside NVFP4 experts (Inkling 2):
            # each expert's GEMM output is multiplied by it.
            for name in ("w13_expert_scale", "w2_expert_scale"):
                scale = torch.nn.Parameter(
                    torch.ones(num_experts, dtype=torch.float32), requires_grad=False
                )
                set_weight_attrs(scale, {"weight_loader": _gguf_moe_expert_scale_loader})
                layer.register_parameter(name, scale)
        if self.expert_spec is not None:
            self._create_sized_weights(
                layer,
                self.expert_spec,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                base_weight_loader,
                extra_weight_attrs,
            )
            return
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        w13_weight = GGUFUninitializedWeightParameter(requires_grad=False)
        set_weight_attrs(
            w13_weight,
            {
                "weight_loader": partial(
                    _gguf_moe_weight_loader, layer, base_weight_loader
                ),
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_weight, extra_weight_attrs)
        layer.register_parameter("w13_weight", w13_weight)

        w13_weight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
        set_weight_attrs(
            w13_weight_type,
            {
                "weight_loader": _gguf_moe_weight_type_loader,
                "weight_type": 0,
                "shard_weight_type": {},
                "num_elements": 1,
                "ignore_warning": True,
            },
        )
        set_weight_attrs(w13_weight_type, extra_weight_attrs)
        layer.register_parameter("w13_weight_type", w13_weight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        w2_weight = GGUFUninitializedWeightParameter(requires_grad=False)
        set_weight_attrs(
            w2_weight,
            {
                "weight_loader": partial(
                    _gguf_moe_weight_loader, layer, base_weight_loader
                ),
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_weight, extra_weight_attrs)
        layer.register_parameter("w2_weight", w2_weight)

        w2_weight_type = GGUFUninitializedWeightTypeParameter(requires_grad=False)
        set_weight_attrs(
            w2_weight_type,
            {
                "weight_loader": _gguf_moe_weight_type_loader,
                "weight_type": 0,
                "shard_weight_type": {},
                "num_elements": 1,
                "ignore_warning": True,
            },
        )
        set_weight_attrs(w2_weight_type, extra_weight_attrs)
        layer.register_parameter("w2_weight_type", w2_weight_type)

    def _create_sized_weights(
        self,
        layer: torch.nn.Module,
        spec: GGUFMoEExpertSpec,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        base_weight_loader,
        extra_weight_attrs: dict,
    ) -> None:
        """Allocate the packed experts up front from the GGUF expert spec.

        Real tensors at construction time are what lets vLLM's weight
        offloader move the experts to host memory (and count them against
        ``--cpu-offload-gb``); lazily materialized parameters would be
        allocated on the device during loading instead.
        """
        tp_size = self.moe.moe_parallel_config.tp_size
        shapes = {
            "w13": spec.w13_param_shape(
                num_experts, intermediate_size_per_partition, hidden_size, tp_size
            ),
            "w2": spec.w2_param_shape(
                num_experts, intermediate_size_per_partition, hidden_size, tp_size
            ),
        }
        types = {"w13": spec.w13.ggml_type, "w2": spec.w2.ggml_type}
        for name, shape in shapes.items():
            weight = torch.nn.Parameter(
                torch.empty(shape, dtype=torch.uint8), requires_grad=False
            )
            set_weight_attrs(
                weight,
                {
                    "weight_loader": partial(
                        _gguf_moe_weight_loader, layer, base_weight_loader
                    ),
                    "input_dim": 1,
                    "output_dim": 0,
                    "tensor_shape": shape,
                    "data_container": [],
                },
            )
            set_weight_attrs(weight, extra_weight_attrs)
            layer.register_parameter(f"{name}_weight", weight)

            weight_type = torch.nn.Parameter(
                torch.full((1,), types[name], dtype=torch.uint8), requires_grad=False
            )
            set_weight_attrs(
                weight_type,
                {
                    "weight_loader": _gguf_moe_expected_weight_type_loader,
                    "weight_type": types[name],
                    "ignore_warning": True,
                },
            )
            set_weight_attrs(weight_type, extra_weight_attrs)
            layer.register_parameter(f"{name}_weight_type", weight_type)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Give device-resident experts the zeroed tail the MMA kernels read
        past the last row (``pad_for_mma``); a no-op when K is a multiple of
        512 values, and for host-resident (UVA) experts, which never take the
        MMA path."""
        for name in ("w13_weight", "w2_weight"):
            param = getattr(layer, name, None)
            weight_type = getattr(getattr(layer, f"{name}_type", None), "weight_type", 0)
            if (
                not isinstance(param, torch.Tensor)
                or param.device.type != "cuda"
                or _is_host_resident(param)
                or not weight_type
                or not _moe_mma_available(weight_type, weight_type, param.device)
            ):
                continue
            padded = pad_for_mma(param.data, weight_type)
            if padded is not param.data:
                param.data = padded

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        del layer
        return None

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        if layer.apply_router_weight_on_input:
            raise NotImplementedError(
                "Apply router weight on input is not supported for"
                "fused GGUF MoE method."
            )

        from . import fused_moe_gguf as fused_moe_gguf_op

        moe = layer.moe_config
        return fused_moe_gguf_op(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            topk_ids,
            layer.w13_weight_type.weight_type,
            layer.w2_weight_type.weight_type,
            layer.activation.value,
            clamp_limit=moe.swiglu_limit,
            swiglu_alpha=moe.swiglu_alpha,
            swiglu_beta=moe.swiglu_beta,
            situ_beta=moe.activation_situ_beta,
            situ_linear_beta=moe.activation_situ_linear_beta,
            w1_host_resident=_is_host_resident(layer.w13_weight),
            w2_host_resident=_is_host_resident(layer.w2_weight),
            w13_scale=getattr(layer, "w13_expert_scale", None),
            w2_scale=getattr(layer, "w2_expert_scale", None),
        )
