# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GGUF -> HF checkpoint names of GLM-5.3-Flash, and the conversion each
tensor needs.

The HF names are those of ``zai-org/GLM-5.3-Flash`` @ 46a050be
(``model.safetensors.index.json``). Every table is exact: several GGUF names
are prefixes of others (``ssm_a`` / ``ssm_dt``, ``attn_q`` / ``attn_q_a``),
and the same GGUF name means different HF tensors in KDA and MLA blocks
(``attn_output``), so a block's tensors are looked up in the tables of its
kind (``LayerKind``, from the metadata). A GGUF tensor without an entry is an
error.

The conversions undo llama.cpp's ``Glm5NextModel`` converter
(``conversion/glm.py``): routed experts stacked per layer, ``kv_b_proj``
split into a transposed ``attn_k_b`` and ``attn_v_b``, ``ssm_a =
-exp(A_log)``, ``.weight`` appended to suffix-less HF names, the temporal
patch-embedding kernel split in two. Each is checked against the published
bytes of both repos (``tests/test_glm5next_transforms.py``).
"""

from __future__ import annotations

import enum
from collections.abc import Iterable
from dataclasses import dataclass

from .metadata import BACKBONE_ARCH, Glm5NextGGUFMetadata, LayerKind

LM = "model.language_model."
VISUAL = "model.visual."


class Conversion(enum.Enum):
    """How a GGUF tensor becomes what vLLM's model loads."""

    #: Same values and shape; packed tensors keep their ``weight_type``.
    NONE = "none"
    #: The model builds this module unquantized (fp32 parameter): a packed
    #: GGUF tensor is dequantized to float32 on load.
    DEQUANT_F32 = "dequant_f32"
    #: As ``DEQUANT_F32``, dequantized to bfloat16 (the checkpoint's dtype).
    DEQUANT_BF16 = "dequant_bf16"
    #: ``ssm_a = -exp(A_log)``: ``A_log = log(-ssm_a)``.
    A_LOG = "a_log"
    #: Depthwise conv kernel ``[C, 1, K]`` (ggml may drop the 1).
    CONV = "conv"
    #: ``attn_k_b [H, kv_lora, nope]``: the transposed k rows of
    #: ``kv_b_proj``; joined with ``attn_v_b`` and served dense (bfloat16).
    KV_B_K = "kv_b_k"
    #: ``attn_v_b [H, v, kv_lora]``: the v rows of ``kv_b_proj``.
    KV_B_V = "kv_b_v"
    #: Routed experts stacked ``[E, out, in]``: served per expert.
    EXPERTS = "experts"
    #: The two temporal slices of the conv3d patch embedding
    #: ``[O, C, T=2, P, P]``.
    PATCH_EMBED_T0 = "patch_embed_t0"
    PATCH_EMBED_T1 = "patch_embed_t1"


DEQUANT_CONVERSIONS = frozenset({Conversion.DEQUANT_F32, Conversion.DEQUANT_BF16})


@dataclass(frozen=True)
class TensorTarget:
    """Where a GGUF tensor goes.

    ``stream_name`` is the name the GGUF iterator yields it under (unique per
    tensor, with a ``weight`` component when the tensor may be packed so it
    can carry a ``weight_type`` companion); ``hf_name`` is the checkpoint
    tensor the conversion produces (``{e}`` for each routed expert).
    """

    stream_name: str
    hf_name: str
    conversion: Conversion = Conversion.NONE


@dataclass(frozen=True)
class _Entry:
    """A per-block table entry: name below the block prefix."""

    hf: str
    conversion: Conversion = Conversion.NONE
    #: Stream name below the block prefix, when it differs from ``hf``.
    stream: str | None = None


def _e(hf: str, conversion: Conversion = Conversion.NONE, stream: str | None = None):
    return _Entry(hf, conversion, stream)


# Every block, NextN included.
_NORMS: dict[str, _Entry] = {
    "attn_norm.weight": _e("input_layernorm.weight"),
    "ffn_norm.weight": _e("post_attention_layernorm.weight"),
}

# mHC: trunk blocks only. HF names have no ``.weight``; the 24 x 16384 mixing
# matrices are fp32 parameters in vLLM (Q8_0 in unsloth's files, which
# predate the converter forcing them to F32).
_MHC: dict[str, _Entry] = {
    f"hc_{branch}_{part}.weight": _e(
        f"hc_{branch}_{part}",
        Conversion.DEQUANT_F32 if part == "fn" else Conversion.NONE,
        stream=f"hc_{branch}_{part}.weight" if part == "fn" else None,
    )
    for branch in ("attn", "ffn")
    for part in ("fn", "base", "scale")
}

_KDA: dict[str, _Entry] = {
    "attn_q.weight": _e("self_attn.q_proj.weight"),
    "attn_k.weight": _e("self_attn.k_proj.weight"),
    "attn_v.weight": _e("self_attn.v_proj.weight"),
    "attn_output.weight": _e("self_attn.o_proj.weight"),
    "ssm_conv1d_q.weight": _e("self_attn.q_conv1d.weight", Conversion.CONV),
    "ssm_conv1d_k.weight": _e("self_attn.k_conv1d.weight", Conversion.CONV),
    "ssm_conv1d_v.weight": _e("self_attn.v_conv1d.weight", Conversion.CONV),
    "ssm_f_a.weight": _e("self_attn.f_a_proj.weight"),
    "ssm_f_b.weight": _e("self_attn.f_b_proj.weight"),
    "ssm_g_a.weight": _e("self_attn.g_a_proj.weight"),
    "ssm_g_b.weight": _e("self_attn.g_b_proj.weight"),
    "ssm_beta.weight": _e("self_attn.b_proj.weight"),
    "ssm_a": _e("self_attn.A_log", Conversion.A_LOG),
    "ssm_dt.bias": _e("self_attn.dt_bias"),
    "ssm_norm.weight": _e("self_attn.o_norm.weight"),
}

_DSA: dict[str, _Entry] = {
    "attn_q_a.weight": _e("self_attn.q_a_proj.weight"),
    "attn_q_a_norm.weight": _e("self_attn.q_a_layernorm.weight"),
    "attn_q_b.weight": _e("self_attn.q_b_proj.weight"),
    "attn_kv_a_mqa.weight": _e("self_attn.kv_a_proj_with_mqa.weight"),
    "attn_kv_a_norm.weight": _e("self_attn.kv_a_layernorm.weight"),
    "attn_k_b.weight": _e(
        "self_attn.kv_b_proj.weight",
        Conversion.KV_B_K,
        stream="self_attn.kv_b_proj.k_b.weight",
    ),
    "attn_v_b.weight": _e(
        "self_attn.kv_b_proj.weight",
        Conversion.KV_B_V,
        stream="self_attn.kv_b_proj.v_b.weight",
    ),
    "attn_output.weight": _e("self_attn.o_proj.weight"),
    # sparse indexer; ``wk`` and ``weights_proj`` run as one BF16 GEMM in
    # vLLM and the k-pool gate is a plain parameter
    "indexer.attn_q_b.weight": _e("self_attn.indexer.wq_b.weight"),
    "indexer.attn_k.weight": _e("self_attn.indexer.wk.weight", Conversion.DEQUANT_BF16),
    "indexer.k_norm.weight": _e("self_attn.indexer.k_norm.weight"),
    "indexer.k_norm.bias": _e("self_attn.indexer.k_norm.bias"),
    "indexer.proj.weight": _e(
        "self_attn.indexer.weights_proj.weight", Conversion.DEQUANT_BF16
    ),
    # GGUF: underscore and a ``.weight`` the HF names lack
    "indexer_compressor_gate.weight": _e(
        "self_attn.indexer.index_kpool_compress_gate",
        Conversion.DEQUANT_BF16,
        stream="self_attn.indexer.index_kpool_compress_gate.weight",
    ),
    "indexer_compressor_ape.weight": _e("self_attn.indexer.index_kpool_compress_ape"),
}

_DENSE_FFN: dict[str, _Entry] = {
    "ffn_gate.weight": _e("mlp.gate_proj.weight"),
    "ffn_up.weight": _e("mlp.up_proj.weight"),
    "ffn_down.weight": _e("mlp.down_proj.weight"),
}

_MOE: dict[str, _Entry] = {
    "ffn_gate_inp.weight": _e("mlp.gate.weight"),
    "exp_probs_b.bias": _e("mlp.gate.e_score_correction_bias"),
    **{
        f"ffn_{proj}_exps.weight": _e(
            f"mlp.experts.{{e}}.{proj}_proj.weight",
            Conversion.EXPERTS,
            stream=f"mlp.experts.{proj}_proj.weight",
        )
        for proj in ("gate", "up", "down")
    },
    **{
        f"ffn_{proj}_shexp.weight": _e(f"mlp.shared_experts.{proj}_proj.weight")
        for proj in ("gate", "up", "down")
    },
}

_NEXTN: dict[str, _Entry] = {
    # a plain nn.Linear in vLLM's MTP layer
    "nextn.eh_proj.weight": _e("eh_proj.weight", Conversion.DEQUANT_BF16),
    "nextn.enorm.weight": _e("enorm.weight"),
    "nextn.hnorm.weight": _e("hnorm.weight"),
    "nextn.shared_head_norm.weight": _e("shared_head.norm.weight"),
}

_GLOBAL: dict[str, TensorTarget] = {
    "token_embd.weight": TensorTarget(
        LM + "embed_tokens.weight", LM + "embed_tokens.weight"
    ),
    "output_norm.weight": TensorTarget(LM + "norm.weight", LM + "norm.weight"),
    "output.weight": TensorTarget("lm_head.weight", "lm_head.weight"),
}

_VISION_BLOCK: dict[str, str] = {
    "attn_qkv.weight": "attn.qkv.weight",
    "attn_qkv.bias": "attn.qkv.bias",
    "attn_q_norm.weight": "attn.q_norm.weight",
    "attn_k_norm.weight": "attn.k_norm.weight",
    "attn_out.weight": "attn.proj.weight",
    "attn_out.bias": "attn.proj.bias",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_gate.bias": "mlp.gate_proj.bias",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_up.bias": "mlp.up_proj.bias",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_down.bias": "mlp.down_proj.bias",
    "ln1.weight": "norm1.weight",
    "ln2.weight": "norm2.weight",
}

_PATCH = VISUAL + "patch_embed.proj.weight"
_VISION_GLOBAL: dict[str, TensorTarget] = {
    "v.patch_embd.weight": TensorTarget(
        _PATCH + ".t0", _PATCH, Conversion.PATCH_EMBED_T0
    ),
    "v.patch_embd.weight.1": TensorTarget(
        _PATCH + ".t1", _PATCH, Conversion.PATCH_EMBED_T1
    ),
    **{
        gguf: TensorTarget(VISUAL + hf, VISUAL + hf)
        for gguf, hf in {
            "v.patch_embd.bias": "patch_embed.proj.bias",
            "v.post_ln.weight": "post_layernorm.weight",
            "mm.patch_merger.weight": "downsample.weight",
            "mm.patch_merger.bias": "downsample.bias",
            "mm.model.fc.weight": "merger.proj.weight",
            "mm.gate.weight": "merger.gate_proj.weight",
            "mm.up.weight": "merger.up_proj.weight",
            "mm.down.weight": "merger.down_proj.weight",
            "mm.post_norm.weight": "merger.post_projection_norm.weight",
            "mm.post_norm.bias": "merger.post_projection_norm.bias",
        }.items()
    },
}


class UnmappedTensorsError(ValueError):
    """GGUF tensors with no HF counterpart."""

    def __init__(self, source: str, names: Iterable[str]) -> None:
        self.names = tuple(sorted(names))
        super().__init__(
            f"No HF name for {len(self.names)} {source} tensor(s): {list(self.names)}"
        )


def split_block(name: str) -> tuple[int, str] | None:
    """``blk.N.suffix`` -> ``(N, suffix)``."""
    head, _, rest = name.partition(".")
    if head != "blk":
        return None
    index, _, suffix = rest.partition(".")
    if not index.isdigit() or not suffix:
        return None
    return int(index), suffix


def _block_tables(
    meta: Glm5NextGGUFMetadata, layer: int
) -> tuple[dict[str, _Entry], ...] | None:
    kinds = meta.layer_kinds
    if layer >= len(kinds):
        return None
    kind = kinds[layer]
    attention = _KDA if kind is LayerKind.KDA else _DSA
    ffn = _DENSE_FFN if layer < meta.num_dense_layers else _MOE
    extra = _NEXTN if kind is LayerKind.NEXTN else _MHC
    return _NORMS, attention, ffn, extra


def _layer_target(
    meta: Glm5NextGGUFMetadata, layer: int, suffix: str
) -> TensorTarget | None:
    tables = _block_tables(meta, layer)
    if tables is None:
        return None
    for table in tables:
        entry = table.get(suffix)
        if entry is not None:
            prefix = f"{LM}layers.{layer}."
            stream = prefix + (entry.stream or entry.hf)
            return TensorTarget(stream, prefix + entry.hf, entry.conversion)
    return None


def _vision_target(name: str, vision_depth: int | None) -> TensorTarget | None:
    if name in _VISION_GLOBAL:
        return _VISION_GLOBAL[name]
    if not name.startswith("v.blk."):
        return None
    block = split_block(name.removeprefix("v."))
    if block is None:
        return None
    index, suffix = block
    if vision_depth is not None and index >= vision_depth:
        return None
    hf = _VISION_BLOCK.get(suffix)
    if hf is None:
        return None
    full = f"{VISUAL}blocks.{index}.{hf}"
    return TensorTarget(full, full)


def glm5next_targets(
    tensor_names: Iterable[str],
    meta: Glm5NextGGUFMetadata,
    *,
    vision_depth: int | None = None,
) -> dict[str, TensorTarget]:
    """Map every backbone and mmproj GGUF tensor to its target.

    *vision_depth* (``clip.vision.block_count``) bounds the vision block
    indices. Raises :class:`UnmappedTensorsError` on any tensor without a
    target: a tensor that is not loaded leaves its parameter at its
    initialisation without an error.
    """
    targets: dict[str, TensorTarget] = {}
    unmapped: list[str] = []
    for name in tensor_names:
        target: TensorTarget | None
        if name.startswith(("v.", "mm.")):
            target = _vision_target(name, vision_depth)
        elif (block := split_block(name)) is not None:
            target = _layer_target(meta, *block)
        else:
            target = _GLOBAL.get(name)
        if target is None:
            unmapped.append(name)
        else:
            targets[name] = target
    if unmapped:
        raise UnmappedTensorsError(f"{BACKBONE_ARCH} GGUF", unmapped)
    return targets
