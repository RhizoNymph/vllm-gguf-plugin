# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch

from ..gguf_files import GGUFModelFiles
from ..quantization.moe_expert_spec import (
    build_moe_expert_specs,
    read_gguf_tensor_infos,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import ModelConfig

    from ..quantization import GGUFConfig
    from ..quantization.layout import GGUFLinearLayout
    from ..quantization.moe_expert_spec import GGUFMoEExpertSpec


GGUFWeight = tuple[str, torch.Tensor]


class BaseGGUFWeightsAdapter(ABC):
    """Model-specific GGUF name mapping and tensor transformation hooks."""

    #: Modules that never load weights from GGUF (e.g. shared with the target
    #: model in speculative decoding) and must stay unquantized.
    extra_unquantized_modules: tuple[str, ...] = ()

    @classmethod
    @abstractmethod
    def matches(cls, config: PretrainedConfig) -> bool:
        """Return whether this adapter supports *config*."""

    @classmethod
    def architecture(cls, config: PretrainedConfig) -> str | None:
        """Return an architecture override required before model loading."""
        del config
        return None

    def shares_target_tensors(self, files: GGUFModelFiles) -> bool:
        """Whether *files* borrow tensors from the target model's GGUF.

        A speculative draft head shipped without the tensors it shares with
        its target (e.g. the token embedding) returns True; the loader then
        appends the target's backbone shards, and ``build_name_map`` picks the
        shared tensors from them.
        """
        del files
        return False

    @classmethod
    def config_defaults(cls, config: PretrainedConfig) -> dict[str, Any]:
        """HF config fields a GGUF serves differently from its checkpoint.

        The GGUF config parser applies them in every process, before vLLM
        applies ``--hf-overrides``, so an explicit override still wins.
        """
        del config
        return {}

    @abstractmethod
    def build_name_map(
        self,
        files: GGUFModelFiles,
        model_config: ModelConfig,
    ) -> dict[str, str]:
        """Map raw GGUF tensor names to names accepted by the model."""

    def patch_hf_config(
        self,
        files: GGUFModelFiles,
        hf_config: PretrainedConfig,
    ) -> PretrainedConfig:
        """Patch HF config before model init."""
        del files
        return hf_config

    def get_linear_layouts(
        self,
        files: GGUFModelFiles,
        model_config: ModelConfig,
        name_map: dict[str, str],
    ) -> dict[str, GGUFLinearLayout]:
        """Describe layouts required by GGUF linear weights."""
        del files, model_config, name_map
        return {}

    def get_moe_expert_specs(
        self,
        files: GGUFModelFiles,
        model_config: ModelConfig,
        name_map: dict[str, str],
    ) -> dict[str, GGUFMoEExpertSpec]:
        """Describe the packed expert tensors of each fused-MoE module.

        Keys are module prefixes on the HF side of the name map
        (``model.layers.3.mlp.experts``); the loader registers them on the
        quant config so ``GGUFMoEMethod`` can allocate real expert parameters
        at model build time (needed for weight offloading). The default reads
        the GGUF tensor infos and recognises every tensor mapped to
        ``<module>.experts.0.{gate,up,gate_up,down}_proj.weight`` (or
        ``w1``/``w3``/``w2``). Override only when ``transform_weights``
        changes an expert tensor's ggml type or shape.
        """
        del model_config
        return build_moe_expert_specs(read_gguf_tensor_infos(files.backbone), name_map)

    def dense_tensors_in_quantized_modules(self) -> frozenset[str]:
        """GGUF names of F32/F16/BF16 tensors served by a GGUF-quantized
        module (e.g. one dense shard of an otherwise quantized merged
        linear). They are kept out of the unquantized-module list; the
        adapter gives them a ``weight_type`` companion. Valid after
        :meth:`build_name_map`."""
        return frozenset()

    def configure_quant_config(
        self,
        files: GGUFModelFiles,
        quant_config: GGUFConfig,
    ) -> None:
        """Record per-model storage decisions on the quant config before the
        model is built."""
        del files, quant_config

    def transform_weights(
        self,
        weights: Iterable[GGUFWeight],
        model_config: ModelConfig,
    ) -> Iterable[GGUFWeight]:
        """Apply model-specific transformations to mapped weights."""
        del model_config
        yield from weights
