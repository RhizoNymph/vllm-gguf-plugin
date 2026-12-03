# SPDX-License-Identifier: Apache-2.0
"""Readers for ``fixtures/glm5next`` (see ``scripts/glm5next_fixtures.py``).

* ``ud_iq4_xs.{metadata,tensors}.json`` / ``mmproj_bf16.*``: header-only
  extracts of ``unsloth/GLM-5.3-Flash-GGUF`` @ a38483c8 (shard 1 metadata;
  every tensor's name, ggml type and torch-order shape).
* ``hf_checkpoint_shapes.json``: every tensor of ``zai-org/GLM-5.3-Flash`` @
  46a050be with dtype and shape; routed experts are collapsed to
  ``…mlp.experts.{e}.…`` with their count.
* ``config.json``: that repo's config.
* ``transform_samples.json``: byte ranges of selected tensors of both
  checkpoints (rows of the tensor viewed as ``[rows, last dim]``, one column
  range).
"""

from __future__ import annotations

import base64
import copy
import json
from functools import cache
from pathlib import Path

import gguf
import numpy as np
import torch
from gguf import GGMLQuantizationType

FIXTURES = Path(__file__).parent / "fixtures" / "glm5next"
T = GGMLQuantizationType
DENSE = {T.F32, T.F16, T.BF16}


@cache
def load_json(name: str):
    return json.loads((FIXTURES / name).read_text())


def tensors(name: str) -> dict[str, tuple[GGMLQuantizationType, tuple[int, ...]]]:
    return {n: (T[t], tuple(s)) for n, t, s in load_json(f"{name}.tensors.json")}


def backbone_and_mmproj() -> dict[str, tuple[GGMLQuantizationType, tuple[int, ...]]]:
    return {**tensors("ud_iq4_xs"), **tensors("mmproj_bf16")}


def metadata_kv() -> dict:
    return copy.deepcopy(load_json("ud_iq4_xs.metadata.json"))


def mmproj_kv() -> dict:
    return copy.deepcopy(load_json("mmproj_bf16.metadata.json"))


def hf_config(**text_overrides):
    from transformers import Glm5NextConfig

    raw = copy.deepcopy(load_json("config.json"))
    raw["text_config"].update(text_overrides)
    return Glm5NextConfig(**raw)


def hf_shapes() -> dict[str, tuple[str, tuple[int, ...], int]]:
    """HF tensor -> (dtype, shape, count); FP8 scales dropped."""
    return {
        name: (dtype, tuple(shape), count)
        for name, (dtype, shape, count) in load_json(
            "hf_checkpoint_shapes.json"
        ).items()
        if not name.endswith("_scale_inv")
    }


# ---------------------------------------------------------------- samples


def _bf16(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)


def decode_gguf(sample: dict) -> np.ndarray:
    """The sampled rows of a GGUF tensor, ``[rows, cols]`` float32, and the
    raw bytes (for quantized types)."""
    side = sample["gguf"]
    raw = base64.b64decode(side["data"])
    rows = len(side["rows"])
    qtype = T[side["type"]]
    if qtype == T.F32:
        return np.frombuffer(raw, np.float32).reshape(rows, -1).copy()
    if qtype == T.BF16:
        return _bf16(raw).reshape(rows, -1).copy()
    packed = np.frombuffer(raw, np.uint8).reshape(rows, -1)
    return gguf.quants.dequantize(packed, qtype).astype(np.float32)


def gguf_packed(sample: dict) -> tuple[torch.Tensor, GGMLQuantizationType]:
    """The sampled rows as the GGUF reader yields them (packed bytes for
    quantized types)."""
    side = sample["gguf"]
    raw = base64.b64decode(side["data"])
    rows = len(side["rows"])
    qtype = T[side["type"]]
    if qtype == T.F32:
        return torch.from_numpy(
            np.frombuffer(raw, np.float32).reshape(rows, -1).copy()
        ), qtype
    if qtype == T.BF16:
        data = np.frombuffer(raw, np.uint16).reshape(rows, -1).copy()
        return torch.from_numpy(data).view(torch.bfloat16), qtype
    return torch.from_numpy(
        np.frombuffer(raw, np.uint8).reshape(rows, -1).copy()
    ), qtype


def decode_hf(sample: dict) -> np.ndarray:
    """The sampled rows of the HF tensor, float32; FP8 rows are multiplied
    by their 128x128 block scales."""
    side = sample["hf"]
    raw = base64.b64decode(side["data"])
    rows = len(side["rows"])
    dtype = side["dtype"]
    if dtype == "F32":
        return np.frombuffer(raw, np.float32).reshape(rows, -1).copy()
    if dtype == "BF16":
        return _bf16(raw).reshape(rows, -1).copy()
    if dtype != "F8_E4M3":
        raise ValueError(dtype)
    values = (
        torch.frombuffer(bytearray(raw), dtype=torch.float8_e4m3fn)
        .to(torch.float32)
        .reshape(rows, -1)
        .numpy()
    )
    scale = side["scale_inv"]
    s_raw = np.frombuffer(base64.b64decode(scale["data"]), np.float32).reshape(
        len(scale["rows"]), -1
    )
    c0 = side["cols"][0]
    out = np.empty_like(values)
    for i, r in enumerate(side["rows"]):
        s_row = s_raw[scale["rows"].index(r // 128)]
        cols = np.arange(c0, c0 + values.shape[1])
        out[i] = values[i] * s_row[cols // 128 - scale["cols"][0]]
    return out


def samples() -> dict[str, dict]:
    return load_json("transform_samples.json")


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
