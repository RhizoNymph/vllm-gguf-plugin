# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GGUF metadata of GLM-5.3-Flash files, and checks of the HF config
against it.

Two files carry metadata: the backbone (``general.architecture`` =
``glm5-next``, mainline llama.cpp's name) and the vision projector
(``clip``, projector ``glm5v``). Unsloth's tensor shards 2..N were written
under the arch name ``glm5next`` of their own (closed) llama.cpp PR; on
2026-10-05 (repo revision a38483c8) they replaced only shard 1, renaming
every ``glm5next.*`` key to ``glm5-next.*`` and adding
``glm5-next.attention.indexer.index_share_mtp``. The tensors are the same in
both layouts, so only the current shard 1 is accepted.

``attention.head_count_kv`` is a per-layer marker (0: KDA linear attention,
1: sparse MLA), not a KV head count; ``block_count`` includes the NextN
(MTP) block. The HF config always comes from ``zai-org/GLM-5.3-Flash``;
these checks make sure it describes the model in the files.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import gguf

if TYPE_CHECKING:
    from transformers import PretrainedConfig

BACKBONE_ARCH = "glm5-next"
#: Unsloth's pre-2026-10-05 shard 1 (same tensors, renamed keys).
LEGACY_ARCH = "glm5next"
VISION_PROJECTOR = "glm5v"
CURRENT_REVISION = "a38483c8cd5df544f53d70fb281afe97369d5ab6"

#: Indexer key LayerNorm epsilon; the fork's model hard-codes it
#: (``Indexer.k_norm``), the GGUF stores it as ``attention.layer_norm_epsilon``.
INDEXER_K_NORM_EPS = 1e-6
#: ggml ``expert_gating_func`` values.
_GATING_FUNCS = {"softmax": 1, "sigmoid": 2}


class LayerKind(enum.Enum):
    """What a GGUF block holds."""

    #: KDA linear attention (``head_count_kv`` 0).
    KDA = "kda"
    #: DeepSeek sparse attention: NoPE MLA plus the k-pool indexer.
    DSA = "dsa"
    #: The NextN / MTP block past the trunk (DSA attention, no mHC).
    NEXTN = "nextn"


class Glm5NextConfigMismatch(ValueError):
    """The HF config and a GGUF file describe different models."""

    def __init__(self, source: str, mismatches: Sequence[str]) -> None:
        self.source = source
        self.mismatches = tuple(mismatches)
        super().__init__(
            f"The HF config does not describe this {source}:\n  "
            + "\n  ".join(self.mismatches)
        )


def read_gguf_kv(path: str) -> dict[str, Any]:
    """Every metadata key of *path* except the tokenizer tables."""
    reader = gguf.GGUFReader(path)
    return {
        key: field.contents()
        for key, field in reader.fields.items()
        if not key.startswith(("GGUF.", "tokenizer."))
    }


def _matches(got: Any, want: Any) -> bool:
    if isinstance(want, bool):
        return bool(got) == want
    if isinstance(want, float):
        return math.isclose(float(got), want, rel_tol=1e-6, abs_tol=0.0)
    if isinstance(want, tuple):
        got = tuple(got)
        return len(got) == len(want) and all(
            _matches(g, w) for g, w in zip(got, want, strict=True)
        )
    if isinstance(want, int):
        return int(got) == want
    return got == want


def _compare(
    prefix: str, kv: Mapping[str, Any], expected: Mapping[str, Any]
) -> list[str]:
    mismatches: list[str] = []
    for key, want in expected.items():
        full = f"{prefix}{key}"
        got = kv.get(full)
        if got is None:
            mismatches.append(f"{full}: missing from the GGUF (config={want!r})")
        elif not _matches(got, want):
            mismatches.append(f"{full}: gguf={got!r} config={want!r}")
    return mismatches


@dataclass(frozen=True)
class Glm5NextGGUFMetadata:
    """The ``glm5-next.*`` metadata of a backbone file."""

    kv: Mapping[str, Any]

    @classmethod
    def from_kv(cls, kv: Mapping[str, Any]) -> Glm5NextGGUFMetadata:
        arch = kv.get("general.architecture")
        if arch == LEGACY_ARCH:
            raise ValueError(
                "This is unsloth's GLM-5.3-Flash shard 1 from before 2026-10-05 "
                f"(keys {LEGACY_ARCH}.*). Fetch the current *-00001-of-*.gguf "
                f"(unsloth/GLM-5.3-Flash-GGUF @ {CURRENT_REVISION[:8]} or later): "
                "it renames the keys to glm5-next.*; the other shards are "
                "unchanged."
            )
        if arch != BACKBONE_ARCH:
            raise ValueError(
                f"Not a {BACKBONE_ARCH} GGUF: general.architecture={arch!r}"
            )
        return cls(dict(kv))

    @classmethod
    def from_file(cls, path: str) -> Glm5NextGGUFMetadata:
        return cls.from_kv(read_gguf_kv(path))

    def __getitem__(self, key: str) -> Any:
        return self.kv[f"{BACKBONE_ARCH}.{key}"]

    def get(self, key: str, default: Any = None) -> Any:
        return self.kv.get(f"{BACKBONE_ARCH}.{key}", default)

    @property
    def num_blocks(self) -> int:
        """GGUF blocks, NextN included."""
        return int(self["block_count"])

    @property
    def num_nextn_layers(self) -> int:
        return int(self.get("nextn_predict_layers", 0))

    @property
    def num_trunk_layers(self) -> int:
        return self.num_blocks - self.num_nextn_layers

    @property
    def num_dense_layers(self) -> int:
        return int(self["leading_dense_block_count"])

    @property
    def layer_kinds(self) -> tuple[LayerKind, ...]:
        markers = tuple(int(v) for v in self["attention.head_count_kv"])
        if len(markers) != self.num_blocks:
            raise ValueError(
                f"{BACKBONE_ARCH}.attention.head_count_kv has {len(markers)} "
                f"entries for {self.num_blocks} blocks"
            )
        trunk = self.num_trunk_layers
        return tuple(
            LayerKind.NEXTN
            if index >= trunk
            else (LayerKind.DSA if marker else LayerKind.KDA)
            for index, marker in enumerate(markers)
        )


def validate_glm5next_config(
    meta: Glm5NextGGUFMetadata, text_config: PretrainedConfig
) -> None:
    """Raise :class:`Glm5NextConfigMismatch` listing every way *text_config*
    differs from the backbone metadata *meta*.

    Settings the GGUF does not store but mainline llama.cpp assumes (all
    indexers ``full``, the incomplete k-pool tail always selected, NoPE) are
    checked against those assumptions.
    """
    c = text_config
    nextn = c.num_nextn_predict_layers or 0
    num_blocks = c.num_hidden_layers + nextn
    swiglu = (float(c.swiglu_limit),) * num_blocks
    linear = c.linear_attn_config or {}
    expected: dict[str, Any] = {
        "block_count": num_blocks,
        "nextn_predict_layers": nextn,
        "context_length": c.max_position_embeddings,
        "embedding_length": c.hidden_size,
        "feed_forward_length": c.intermediate_size,
        "vocab_size": c.vocab_size,
        "attention.head_count": c.num_attention_heads,
        "attention.head_count_kv": tuple(
            0 if kind == "linear_attention" else 1 for kind in c.layer_types
        )
        + (1,) * nextn,
        "attention.layer_norm_rms_epsilon": float(c.rms_norm_eps),
        "attention.layer_norm_epsilon": INDEXER_K_NORM_EPS,
        "attention.q_lora_rank": c.q_lora_rank,
        "attention.kv_lora_rank": c.kv_lora_rank,
        "attention.key_length": c.kv_lora_rank + c.qk_rope_head_dim,
        "attention.value_length": c.kv_lora_rank,
        "attention.key_length_mla": c.qk_nope_head_dim + c.qk_rope_head_dim,
        "attention.value_length_mla": c.v_head_dim,
        "rope.dimension_count": c.qk_rope_head_dim,
        "attention.indexer.head_count": c.index_n_heads,
        "attention.indexer.key_length": c.index_head_dim,
        "attention.indexer.top_k": c.index_topk,
        "attention.indexer.kpool": c.index_kpool,
        "attention.indexer.index_share_mtp": bool(c.index_share_for_mtp_iteration),
        "ssm.conv_kernel": c.linear_conv_kernel_dim,
        "kda.head_dim": c.linear_head_dim,
        "kda.gate_lower_bound": float(linear.get("gate_lower_bound", 0.0)),
        "hyper_connection.count": c.hc_mult,
        "hyper_connection.sinkhorn_iterations": c.hc_sinkhorn_iters,
        "hyper_connection.epsilon": float(c.hc_eps),
        "expert_count": c.n_routed_experts,
        "expert_used_count": c.num_experts_per_tok,
        "expert_group_count": c.n_group,
        "expert_group_used_count": c.topk_group,
        "expert_gating_func": _GATING_FUNCS.get(c.scoring_func, -1),
        "expert_feed_forward_length": c.moe_intermediate_size,
        "expert_shared_feed_forward_length": c.moe_intermediate_size
        * c.n_shared_experts,
        "expert_shared_count": c.n_shared_experts,
        "leading_dense_block_count": c.first_k_dense_replace,
        "expert_weights_scale": float(c.routed_scaling_factor),
        "expert_weights_norm": bool(c.norm_topk_prob),
        "swiglu_clamp_exp": swiglu,
        "swiglu_clamp_shexp": swiglu,
    }
    mismatches = _compare(f"{BACKBONE_ARCH}.", meta.kv, expected)
    if c.linear_num_heads != c.num_attention_heads:
        mismatches.append(
            f"linear_num_heads={c.linear_num_heads}: the GGUF has one head count "
            f"({BACKBONE_ARCH}.attention.head_count) for KDA and MLA layers"
        )
    if c.indexer_types is not None and any(t != "full" for t in c.indexer_types):
        mismatches.append(
            "indexer_types: the GGUF stores no indexer types; llama.cpp runs "
            "every indexer in full"
        )
    if not c.index_kpool_always_select_tail:
        mismatches.append(
            "index_kpool_always_select_tail=False: the GGUF does not store it; "
            "llama.cpp always selects the incomplete pool tail"
        )
    if bool(c.mla_use_nope) != (c.qk_rope_head_dim == 0):
        mismatches.append(
            f"mla_use_nope={c.mla_use_nope} with qk_rope_head_dim="
            f"{c.qk_rope_head_dim}: the GGUF MLA is NoPE exactly when it has "
            "no rope dimensions"
        )
    if mismatches:
        raise Glm5NextConfigMismatch(f"{BACKBONE_ARCH} GGUF", mismatches)


def _vision_field(vision_config: Mapping[str, Any] | PretrainedConfig, key: str):
    if isinstance(vision_config, Mapping):
        return vision_config[key]
    return getattr(vision_config, key)


def validate_glm5next_vision_config(
    kv: Mapping[str, Any], vision_config: Mapping[str, Any] | PretrainedConfig
) -> None:
    """Raise if the mmproj metadata *kv* is not the config's vision tower."""

    def v(key: str) -> Any:
        return _vision_field(vision_config, key)

    mismatches: list[str] = []
    projector = kv.get("clip.projector_type")
    if projector != VISION_PROJECTOR:
        mismatches.append(
            f"clip.projector_type: gguf={projector!r} config={VISION_PROJECTOR!r}"
        )
    mismatches += _compare(
        "clip.vision.",
        kv,
        {
            "block_count": v("depth"),
            "embedding_length": v("hidden_size"),
            "feed_forward_length": v("intermediate_size"),
            "attention.head_count": v("num_heads"),
            "attention.layer_norm_epsilon": float(v("rms_norm_eps")),
            "patch_size": v("patch_size"),
            "image_size": v("image_size"),
            "projection_dim": v("out_hidden_size"),
            "spatial_merge_size": v("spatial_merge_size"),
            "swiglu_clamp": float(v("swiglu_limit")),
        },
    )
    if mismatches:
        raise Glm5NextConfigMismatch("glm5v mmproj GGUF", mismatches)
