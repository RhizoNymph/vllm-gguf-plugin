# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import gguf
from transformers import PretrainedConfig
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from vllm.logger import init_logger
from vllm.transformers_utils.config import HFConfigParser
from vllm.transformers_utils.config_parser_base import ConfigParserBase

from .gguf_utils import (
    check_gguf_file,
    is_gguf,
    is_remote_gguf,
    maybe_patch_hf_config_from_gguf,
    split_remote_gguf,
)
from .weights_adapter import get_adapter_architecture, get_adapter_config_defaults


def _find_local_gguf_file(model: str | Path) -> str | None:
    """Return a concrete local ``.gguf`` file for *model* (a file or dir).

    Pure-GGUF sources ship no ``config.json``; locating the actual file lets
    us hand transformers ``gguf_file`` so it reads the config from the GGUF
    metadata. Auxiliary files (mmproj projector, MTP) are skipped.
    """
    model_str = str(model)
    if check_gguf_file(model_str):
        return model_str
    path = Path(model_str)
    if path.is_dir():
        candidates = sorted(
            g
            for g in path.glob("*.gguf")
            if not g.name.lower().startswith("mmproj") and "mtp" not in g.name.lower()
        )
        if candidates:
            return str(candidates[0])
    return None


logger = init_logger(__name__)

# GGUF architectures whose config cannot be rebuilt from metadata: the file
# omits fields the vLLM model needs, so the HF repo has to supply it.
_CONFIG_REPOS = {
    "qwen4exp": "Qwen/Qwen3.8-Flash-Next",
    "glm5-next": "zai-org/GLM-5.3-Flash",
    # unsloth's GLM-5.3-Flash shard 1 before its 2026-10-05 key rename
    "glm5next": "zai-org/GLM-5.3-Flash",
    "inkling2": "thinkingmachines/Inkling-2-Mini",
    "inkling2_loop": "thinkingmachines/Inkling-2-Mini",
}


def _reject_config_from_metadata_only(gguf_file: str) -> None:
    try:
        reader = gguf.GGUFReader(gguf_file)
    except (ValueError, IndexError, OSError) as exc:
        # Not a readable GGUF: leave the diagnosis to transformers' parser,
        # which reports the file it could not read.
        logger.debug("Could not read GGUF metadata of %s: %s", gguf_file, exc)
        return
    field = reader.fields.get("general.architecture")
    architecture = field.contents() if field is not None else None
    repo = _CONFIG_REPOS.get(architecture)
    if repo is not None:
        raise RuntimeError(
            f"A {architecture} GGUF cannot provide its own HF config. Pass the "
            f"original repo for config and tokenizer, e.g. --tokenizer {repo} "
            f"(or --hf-config-path {repo})."
        )


class GGUFConfigParser(ConfigParserBase):
    def parse(
        self,
        model: str | Path,
        trust_remote_code: bool,
        revision: str | None = None,
        code_revision: str | None = None,
        **kwargs,
    ) -> tuple[dict, PretrainedConfig]:
        original_model = model
        gguf_file_path = _find_local_gguf_file(model)
        if gguf_file_path is not None:
            _reject_config_from_metadata_only(gguf_file_path)
            # Pure-GGUF source (no config.json): have transformers read the
            # config straight from the GGUF metadata via ``gguf_file``.
            resolved_model = Path(gguf_file_path).parent
            kwargs = {**kwargs, "gguf_file": Path(gguf_file_path).name}
        else:
            resolved_model = self._resolve_config_source(model)
        config_dict, config = HFConfigParser().parse(
            resolved_model,
            trust_remote_code=trust_remote_code,
            revision=revision,
            code_revision=code_revision,
            **kwargs,
        )

        if config.model_type == "qwen3_moe" and "norm_topk_prob" not in config_dict:
            config_dict["norm_topk_prob"] = True
            config.update({"norm_topk_prob": True})

        architecture = get_adapter_architecture(config)
        if (
            architecture is None
            and config.model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
        ):
            architecture = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES[config.model_type]
        if architecture is None:
            raise RuntimeError(f"Can't get gguf config for {config.model_type}.")

        config_dict["architectures"] = [architecture]
        config.update({"architectures": [architecture]})

        defaults = get_adapter_config_defaults(config)
        if defaults:
            config_dict.update(defaults)
            config.update(defaults)

        patch_source = gguf_file_path if gguf_file_path is not None else original_model
        if is_gguf(patch_source):
            config = maybe_patch_hf_config_from_gguf(str(patch_source), config)

        return config_dict, config

    @staticmethod
    def _resolve_config_source(model: str | Path) -> str | Path:
        if check_gguf_file(model):
            return Path(model).parent
        if is_remote_gguf(model):
            repo_id, _ = split_remote_gguf(model)
            return repo_id
        return model
