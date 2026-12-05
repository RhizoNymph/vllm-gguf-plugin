# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash (ggml ``glm5-next``) GGUF support; see
``docs/features/glm5next.md``."""

from .adapter import GLM5NEXT_ARCHITECTURES, Glm5NextGGUFAdapter
from .metadata import (
    Glm5NextConfigMismatch,
    Glm5NextGGUFMetadata,
    LayerKind,
    read_gguf_kv,
    validate_glm5next_config,
    validate_glm5next_vision_config,
)
from .names import (
    Conversion,
    TensorTarget,
    UnmappedTensorsError,
    glm5next_targets,
)
from .weights import (
    Glm5NextLoadPlan,
    build_load_plan,
    dequantize,
    glm5next_weights,
    merge_patch_embed,
    rebuild_kv_b,
)

__all__ = [
    "GLM5NEXT_ARCHITECTURES",
    "Conversion",
    "Glm5NextConfigMismatch",
    "Glm5NextGGUFAdapter",
    "Glm5NextGGUFMetadata",
    "Glm5NextLoadPlan",
    "LayerKind",
    "TensorTarget",
    "UnmappedTensorsError",
    "build_load_plan",
    "dequantize",
    "glm5next_targets",
    "glm5next_weights",
    "merge_patch_embed",
    "read_gguf_kv",
    "rebuild_kv_b",
    "validate_glm5next_config",
    "validate_glm5next_vision_config",
]
