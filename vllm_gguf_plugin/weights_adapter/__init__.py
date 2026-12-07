# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from ..gguf_files import GGUFModelFiles
from .base import BaseGGUFWeightsAdapter
from .diffusion import (
    DiffusionGGUFAdapter,
    Flux2KleinDiffusionGGUFAdapter,
    QwenImageDiffusionGGUFAdapter,
    ZImageDiffusionGGUFAdapter,
    get_diffusion_gguf_adapter,
)
from .gemma3 import Gemma3GGUFAdapter
from .gemma4 import Gemma4GGUFAdapter
from .glm5next import Glm5NextGGUFAdapter
from .inkling2 import Inkling2GGUFAdapter
from .olmoe import OLMoEGGUFAdapter
from .qwen3_5 import Qwen35GGUFAdapter, Qwen35MtpGGUFAdapter
from .qwen4_exp import Qwen4ExpGGUFAdapter, Qwen4ExpMtpGGUFAdapter
from .transformers import TransformersGGUFWeightsAdapter

_ADAPTER_REGISTRY: list[type[BaseGGUFWeightsAdapter]] = [
    Gemma3GGUFAdapter,
    Gemma4GGUFAdapter,
    Glm5NextGGUFAdapter,
    Inkling2GGUFAdapter,
    OLMoEGGUFAdapter,
    Qwen35GGUFAdapter,
    Qwen35MtpGGUFAdapter,
    Qwen4ExpGGUFAdapter,
    Qwen4ExpMtpGGUFAdapter,
]


def get_weights_adapter(config) -> BaseGGUFWeightsAdapter:
    """Return the adapter for *config*, falling back to Transformers mappings."""
    for cls in _ADAPTER_REGISTRY:
        if cls.matches(config):
            return cls()
    return TransformersGGUFWeightsAdapter()


def get_adapter_architecture(config) -> str | None:
    """Return an architecture override declared by a registered adapter."""
    for cls in _ADAPTER_REGISTRY:
        if cls.matches(config):
            return cls.architecture(config)
    return None


def get_adapter_config_defaults(config) -> dict:
    """Return the GGUF config defaults declared by a registered adapter."""
    for cls in _ADAPTER_REGISTRY:
        if cls.matches(config):
            return cls.config_defaults(config)
    return {}


__all__ = [
    "BaseGGUFWeightsAdapter",
    "DiffusionGGUFAdapter",
    "Flux2KleinDiffusionGGUFAdapter",
    "GGUFModelFiles",
    "Gemma3GGUFAdapter",
    "Gemma4GGUFAdapter",
    "Glm5NextGGUFAdapter",
    "Inkling2GGUFAdapter",
    "OLMoEGGUFAdapter",
    "QwenImageDiffusionGGUFAdapter",
    "Qwen35GGUFAdapter",
    "Qwen35MtpGGUFAdapter",
    "Qwen4ExpGGUFAdapter",
    "Qwen4ExpMtpGGUFAdapter",
    "TransformersGGUFWeightsAdapter",
    "ZImageDiffusionGGUFAdapter",
    "get_adapter_architecture",
    "get_adapter_config_defaults",
    "get_diffusion_gguf_adapter",
    "get_weights_adapter",
]
