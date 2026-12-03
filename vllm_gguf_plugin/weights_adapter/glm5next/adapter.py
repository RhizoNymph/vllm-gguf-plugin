# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""unsloth's GLM-5.3-Flash GGUF (ggml ``glm5-next``) -> vLLM
``Glm5NextForConditionalGeneration``.

The config always comes from the HF repo (``--tokenizer`` /
``--hf-config-path zai-org/GLM-5.3-Flash``): the GGUF has no vision config,
layer types or several flags the model reads. The backbone and mmproj
metadata are checked against it instead. See ``docs/features/glm5next.md``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import gguf
from vllm.logger import init_logger

from ...gguf_files import GGUFModelFiles
from ...pipeline import current_stage
from ..base import BaseGGUFWeightsAdapter, GGUFWeight
from .metadata import (
    Glm5NextGGUFMetadata,
    read_gguf_kv,
    validate_glm5next_config,
    validate_glm5next_vision_config,
)
from .weights import Glm5NextLoadPlan, build_load_plan, glm5next_weights

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import ModelConfig

    from ...quantization.moe_expert_spec import GGUFMoEExpertSpec

logger = init_logger(__name__)

GLM5NEXT_ARCHITECTURES = {"glm5_next": "Glm5NextForConditionalGeneration"}
#: The MTP draft config vLLM derives from the target's (SpeculativeConfig).
GLM5NEXT_MTP_MODEL_TYPE = "glm5_next_mtp"


def _tensor_types(paths: Iterable[str]) -> dict[str, gguf.GGMLQuantizationType]:
    return {
        tensor.name: tensor.tensor_type
        for path in paths
        for tensor in gguf.GGUFReader(path).tensors
    }


_EXPERT_STREAM = re.compile(r"\.experts\.(gate|up|down)_proj\.weight$")


def expert_spec_name_map(name_map: Mapping[str, str]) -> dict[str, str]:
    """The name map with routed-expert stream names (``…experts.<proj>.weight``,
    no expert index) in the ``…experts.0.<proj>.weight`` form the expert-spec
    reader recognises. The per-expert split keeps each expert's ggml type and
    bytes, so the stacked tensor infos describe the experts as they load."""
    return {
        gguf_name: _EXPERT_STREAM.sub(r".experts.0.\1_proj.weight", hf_name)
        for gguf_name, hf_name in name_map.items()
    }


def _builds_vision_tower(model_config: ModelConfig) -> bool:
    """Whether vLLM builds the vision tower (it skips it when every visual
    modality is limited to 0 per prompt)."""
    if getattr(model_config.hf_config, "vision_config", None) is None:
        return False
    mm = getattr(model_config, "multimodal_config", None)
    if mm is None:
        return False
    return any(mm.get_limit_per_prompt(m) for m in ("image", "video"))


class Glm5NextGGUFAdapter(BaseGGUFWeightsAdapter):
    """GLM-5.3-Flash backbone (+ mmproj) GGUF adapter; also the MTP draft."""

    #: ``kv_b_proj`` is rebuilt dense from ``attn_k_b`` / ``attn_v_b``;
    #: ``indexer.wk`` runs in BF16 inside the fused ``wk_weights_proj``.
    extra_unquantized_modules = ("kv_b_proj", "indexer.wk")

    def __init__(self) -> None:
        self.metadata: Glm5NextGGUFMetadata | None = None
        self.plan: Glm5NextLoadPlan | None = None

    @classmethod
    def matches(cls, config) -> bool:
        return config.model_type in GLM5NEXT_ARCHITECTURES or (
            config.model_type == GLM5NEXT_MTP_MODEL_TYPE
        )

    @classmethod
    def architecture(cls, config) -> str | None:
        return GLM5NEXT_ARCHITECTURES.get(config.model_type)

    def _load_metadata(self, files: GGUFModelFiles) -> Glm5NextGGUFMetadata:
        if self.metadata is None:
            self.metadata = Glm5NextGGUFMetadata.from_file(files.primary_backbone)
        return self.metadata

    def patch_hf_config(
        self,
        files: GGUFModelFiles,
        hf_config: PretrainedConfig,
    ) -> PretrainedConfig:
        validate_glm5next_config(
            self._load_metadata(files), hf_config.get_text_config()
        )
        vision = getattr(hf_config, "vision_config", None)
        if vision is not None and files.mm_proj is not None:
            validate_glm5next_vision_config(read_gguf_kv(files.mm_proj), vision)
        architecture = self.architecture(hf_config)
        if architecture is not None:
            hf_config.architectures = [architecture]
        return hf_config

    def build_name_map(
        self,
        files: GGUFModelFiles,
        model_config: ModelConfig,
    ) -> dict[str, str]:
        meta = self._load_metadata(files)
        is_mtp = model_config.hf_config.model_type == GLM5NEXT_MTP_MODEL_TYPE
        include_vision = not is_mtp and _builds_vision_tower(model_config)
        if include_vision and files.mm_proj is None:
            raise RuntimeError(
                "GLM-5.3-Flash GGUF without its vision tower: place "
                "mmproj-BF16.gguf beside the backbone, pass "
                "model_loader_extra_config={'mm_proj': ...}, or serve text "
                'only with --limit-mm-per-prompt \'{"image": 0, "video": 0}\'.'
            )
        paths = list(files.backbone)
        vision_depth = None
        if include_vision:
            paths.append(files.mm_proj)
            vision_depth = int(read_gguf_kv(files.mm_proj)["clip.vision.block_count"])
        types = _tensor_types(paths)
        stage = current_stage(meta.num_trunk_layers)
        self.plan = build_load_plan(
            types,
            meta,
            stage=stage,
            include_vision=include_vision,
            nextn_only=is_mtp,
            vision_depth=vision_depth,
        )
        logger.info(
            "GLM-5.3-Flash GGUF: pipeline rank %d/%d (layers %d-%d) loads %d of "
            "%d tensors%s",
            stage.rank,
            stage.world_size,
            stage.layers.start,
            stage.layers.stop - 1,
            len(self.plan.targets),
            len(types),
            " (MTP block)" if is_mtp else "",
        )
        return self.plan.name_map

    def get_moe_expert_specs(
        self,
        files: GGUFModelFiles,
        model_config: ModelConfig,
        name_map: dict[str, str],
    ) -> dict[str, GGUFMoEExpertSpec]:
        return super().get_moe_expert_specs(
            files, model_config, expert_spec_name_map(name_map)
        )

    def transform_weights(
        self,
        weights: Iterable[GGUFWeight],
        model_config: ModelConfig,
    ) -> Iterable[GGUFWeight]:
        del model_config
        if self.plan is None:
            raise RuntimeError("build_name_map must run before transform_weights")
        yield from glm5next_weights(weights, self.plan)
