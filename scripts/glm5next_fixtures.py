#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regenerate ``tests/fixtures/glm5next`` from the published files.

Everything is read with HTTP range requests (no full download):

* the GGUF headers of ``unsloth/GLM-5.3-Flash-GGUF`` @ a38483c8 (UD-IQ4_XS
  shards 1-5 and ``mmproj-BF16.gguf``): metadata and every tensor's name,
  ggml type and logical (torch-order) shape;
* the safetensors headers of ``zai-org/GLM-5.3-Flash`` @ 46a050be: every
  tensor's dtype and shape (routed experts collapsed to one entry per layer
  and projection, with their count);
* small byte ranges of selected tensors on both sides
  (``transform_samples.json``), so the tests can check each GGUF -> HF
  conversion numerically, offline.

Stdlib only. Usage: ``python3 scripts/glm5next_fixtures.py [out_dir]``.
"""

from __future__ import annotations

import base64
import json
import re
import struct
import sys
import urllib.request
from pathlib import Path

GGUF_REPO = "unsloth/GLM-5.3-Flash-GGUF"
GGUF_REV = "a38483c8cd5df544f53d70fb281afe97369d5ab6"
HF_REPO = "zai-org/GLM-5.3-Flash"
HF_REV = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"
SHARDS = [
    f"UD-IQ4_XS/GLM-5.3-Flash-UD-IQ4_XS-{i:05d}-of-00005.gguf" for i in range(1, 6)
]
MMPROJ = "mmproj-BF16.gguf"

# ggml type -> (name, block size, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    8: ("Q8_0", 32, 34),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    14: ("Q6_K", 256, 210),
    21: ("IQ3_S", 256, 110),
    23: ("IQ4_XS", 256, 136),
    30: ("BF16", 1, 2),
}


def url(repo: str, rev: str, path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{path}"


def fetch(address: str, start: int, length: int, exact: bool = True) -> bytes:
    request = urllib.request.Request(
        address, headers={"Range": f"bytes={start}-{start + length - 1}"}
    )
    with urllib.request.urlopen(request) as response:
        data = response.read()
    if exact and len(data) != length:
        raise RuntimeError(
            f"{address}: wanted {length} bytes at {start}, got {len(data)}"
        )
    return data


class _Cursor:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, fmt: str):
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise EOFError
        (value,) = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return value

    def string(self) -> str:
        n = self.take("<Q")
        if self.pos + n > len(self.data):
            raise EOFError
        value = self.data[self.pos : self.pos + n].decode("utf-8")
        self.pos += n
        return value


_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}


def _value(cur: _Cursor, vtype: int):
    if vtype in _SCALARS:
        return cur.take(_SCALARS[vtype])
    if vtype == 8:
        return cur.string()
    if vtype == 9:
        item_type = cur.take("<I")
        return [_value(cur, item_type) for _ in range(cur.take("<Q"))]
    raise ValueError(f"unknown GGUF value type {vtype}")


def gguf_header(address: str) -> dict:
    """Metadata, tensor infos and the data offset of a GGUF file."""
    size = 1 << 20
    while True:
        data = fetch(address, 0, size, exact=False)
        cur = _Cursor(data)
        try:
            if cur.take("<I") != 0x46554747:
                raise ValueError(f"{address}: not a GGUF file")
            version = cur.take("<I")
            n_tensors = cur.take("<Q")
            n_kv = cur.take("<Q")
            kv = {}
            for _ in range(n_kv):
                key = cur.string()
                kv[key] = _value(cur, cur.take("<I"))
            tensors = []
            for _ in range(n_tensors):
                name = cur.string()
                ne = [cur.take("<Q") for _ in range(cur.take("<I"))]
                ggml_type = cur.take("<I")
                offset = cur.take("<Q")
                tensors.append((name, ggml_type, ne, offset))
        except EOFError:
            if len(data) < size:
                raise
            size *= 4
            continue
        alignment = int(kv.get("general.alignment", 32))
        data_start = -(-cur.pos // alignment) * alignment
        return {
            "version": version,
            "kv": kv,
            "tensors": tensors,
            "data_start": data_start,
        }


def safetensors_header(address: str) -> tuple[dict, int]:
    (n,) = struct.unpack("<Q", fetch(address, 0, 8))
    header = json.loads(fetch(address, 8, n))
    header.pop("__metadata__", None)
    return header, 8 + n


def _metadata_json(kv: dict) -> dict:
    return {k: v for k, v in kv.items() if not k.startswith(("tokenizer.", "GGUF."))}


def _tensor_rows(tensors) -> list:
    out = []
    for name, ggml_type, ne, _ in tensors:
        out.append([name, GGML_TYPES[ggml_type][0], list(reversed(ne))])
    return out


# ------------------------------------------------------------------ samples
#
# A sample takes rows (indices into the tensor viewed as [rows, last dim])
# and one column range of the last dim, on both sides. Quantized column
# ranges must be whole ggml blocks.

_EXPERT = re.compile(r"\.mlp\.experts\.(\d+)\.")


def _row_bytes(ggml_or_dtype: str, cols: int) -> int:
    for name, block, size in GGML_TYPES.values():
        if name == ggml_or_dtype:
            return cols // block * size
    return cols * {"F8_E4M3": 1, "BF16": 2, "F32": 4}[ggml_or_dtype]


def _col_bytes(kind: str, c0: int, c1: int) -> tuple[int, int]:
    return _row_bytes(kind, c0), _row_bytes(kind, c1) - _row_bytes(kind, c0)


def _read_rows(address, base, kind, shape, rows, cols):
    last = shape[-1]
    row_size = _row_bytes(kind, last)
    skip, length = _col_bytes(kind, *cols)
    return b"".join(fetch(address, base + r * row_size + skip, length) for r in rows)


SAMPLES = [
    # name, gguf tensor, rows, cols, hf tensor, hf rows, hf cols
    ("a_log", "blk.0.ssm_a", [0], (0, 64), "layers.0.self_attn.A_log", [0], (0, 64)),
    (
        "dt_bias",
        "blk.0.ssm_dt.bias",
        [0],
        (0, 256),
        "layers.0.self_attn.dt_bias",
        [0],
        (0, 256),
    ),
    (
        "q_conv1d",
        "blk.0.ssm_conv1d_q.weight",
        list(range(16)),
        (0, 4),
        "layers.0.self_attn.q_conv1d.weight",
        list(range(16)),
        (0, 4),
    ),
    (
        "o_norm",
        "blk.0.ssm_norm.weight",
        [0],
        (0, 128),
        "layers.0.self_attn.o_norm.weight",
        [0],
        (0, 128),
    ),
    (
        "hc_attn_fn",
        "blk.0.hc_attn_fn.weight",
        [0, 23],
        (0, 1024),
        "layers.0.hc_attn_fn",
        [0, 23],
        (0, 1024),
    ),
    (
        "hc_ffn_base",
        "blk.0.hc_ffn_base.weight",
        [0],
        (0, 24),
        "layers.0.hc_ffn_base",
        [0],
        (0, 24),
    ),
    (
        "kda_q_proj",
        "blk.0.attn_q.weight",
        [0, 8191],
        (0, 1024),
        "layers.0.self_attn.q_proj.weight",
        [0, 8191],
        (0, 1024),
    ),
    (
        "kda_beta",
        "blk.0.ssm_beta.weight",
        [0, 63],
        (0, 1024),
        "layers.0.self_attn.b_proj.weight",
        [0, 63],
        (0, 1024),
    ),
    (
        "kda_o_proj",
        "blk.0.attn_output.weight",
        [0],
        (0, 1024),
        "layers.0.self_attn.o_proj.weight",
        [0],
        (0, 1024),
    ),
    (
        "dense_down",
        "blk.0.ffn_down.weight",
        [0],
        (0, 1024),
        "layers.0.mlp.down_proj.weight",
        [0],
        (0, 1024),
    ),
    # kv_b_proj = per head [k_nope (256 rows) | v (256 rows)] x 512.
    # k_b is [64, 512, 256] (head, lora, nope): head 0 and head 63, lora
    # rows 0..511, nope columns 0..31 -> kv_b rows h*512 + 0..31.
    (
        "k_b_h0",
        "blk.3.attn_k_b.weight",
        list(range(512)),
        (0, 32),
        "layers.3.self_attn.kv_b_proj.weight",
        list(range(32)),
        (0, 512),
    ),
    (
        "k_b_h63",
        "blk.3.attn_k_b.weight",
        [63 * 512 + j for j in range(512)],
        (224, 256),
        "layers.3.self_attn.kv_b_proj.weight",
        [63 * 512 + 224 + i for i in range(32)],
        (0, 512),
    ),
    # v_b is [64, 256, 512] (head, v, lora): head 0 v rows 0..3 and head 63
    # v rows 252..255 -> kv_b rows h*512 + 256 + i.
    (
        "v_b_h0",
        "blk.3.attn_v_b.weight",
        [0, 1, 2, 3],
        (0, 512),
        "layers.3.self_attn.kv_b_proj.weight",
        [256, 257, 258, 259],
        (0, 512),
    ),
    (
        "v_b_h63",
        "blk.3.attn_v_b.weight",
        [63 * 256 + 252 + i for i in range(4)],
        (0, 512),
        "layers.3.self_attn.kv_b_proj.weight",
        [63 * 512 + 256 + 252 + i for i in range(4)],
        (0, 512),
    ),
    (
        "q_a",
        "blk.3.attn_q_a.weight",
        [0, 1535],
        (0, 1024),
        "layers.3.self_attn.q_a_proj.weight",
        [0, 1535],
        (0, 1024),
    ),
    (
        "kv_a_mqa",
        "blk.3.attn_kv_a_mqa.weight",
        [0, 511],
        (0, 1024),
        "layers.3.self_attn.kv_a_proj_with_mqa.weight",
        [0, 511],
        (0, 1024),
    ),
    (
        "mla_o_proj",
        "blk.3.attn_output.weight",
        [0],
        (0, 1024),
        "layers.3.self_attn.o_proj.weight",
        [0],
        (0, 1024),
    ),
    (
        "indexer_wq_b",
        "blk.3.indexer.attn_q_b.weight",
        [0],
        (0, 1024),
        "layers.3.self_attn.indexer.wq_b.weight",
        [0],
        (0, 1024),
    ),
    (
        "indexer_wk",
        "blk.3.indexer.attn_k.weight",
        [0, 127],
        (0, 1024),
        "layers.3.self_attn.indexer.wk.weight",
        [0, 127],
        (0, 1024),
    ),
    (
        "indexer_weights_proj",
        "blk.3.indexer.proj.weight",
        [0, 31],
        (0, 1024),
        "layers.3.self_attn.indexer.weights_proj.weight",
        [0, 31],
        (0, 1024),
    ),
    (
        "indexer_k_norm_bias",
        "blk.3.indexer.k_norm.bias",
        [0],
        (0, 128),
        "layers.3.self_attn.indexer.k_norm.bias",
        [0],
        (0, 128),
    ),
    (
        "kpool_ape",
        "blk.3.indexer_compressor_ape.weight",
        [0, 1, 2, 3],
        (0, 128),
        "layers.3.self_attn.indexer.index_kpool_compress_ape",
        [0, 1, 2, 3],
        (0, 128),
    ),
    (
        "kpool_gate",
        "blk.3.indexer_compressor_gate.weight",
        [0, 127],
        (0, 1024),
        "layers.3.self_attn.indexer.index_kpool_compress_gate",
        [0, 127],
        (0, 1024),
    ),
    (
        "router",
        "blk.3.ffn_gate_inp.weight",
        [0, 287],
        (0, 1024),
        "layers.3.mlp.gate.weight",
        [0, 287],
        (0, 1024),
    ),
    (
        "exp_probs_b",
        "blk.3.exp_probs_b.bias",
        [0],
        (0, 288),
        "layers.3.mlp.gate.e_score_correction_bias",
        [0],
        (0, 288),
    ),
    (
        "shexp_gate",
        "blk.3.ffn_gate_shexp.weight",
        [0],
        (0, 1024),
        "layers.3.mlp.shared_experts.gate_proj.weight",
        [0],
        (0, 1024),
    ),
    # routed experts: GGUF [288, out, in]; expert e row r = e * out + r.
    (
        "exp_down_0",
        "blk.3.ffn_down_exps.weight",
        [0],
        (0, 2048),
        "layers.3.mlp.experts.0.down_proj.weight",
        [0],
        (0, 2048),
    ),
    (
        "exp_down_137",
        "blk.3.ffn_down_exps.weight",
        [137 * 4096 + 5],
        (0, 2048),
        "layers.3.mlp.experts.137.down_proj.weight",
        [5],
        (0, 2048),
    ),
    (
        "exp_gate_287",
        "blk.3.ffn_gate_exps.weight",
        [287 * 2048 + 7],
        (0, 4096),
        "layers.3.mlp.experts.287.gate_proj.weight",
        [7],
        (0, 4096),
    ),
    (
        "exp_up_42",
        "blk.3.ffn_up_exps.weight",
        [42 * 2048 + 2047],
        (0, 4096),
        "layers.3.mlp.experts.42.up_proj.weight",
        [2047],
        (0, 4096),
    ),
    (
        "mtp_eh_proj",
        "blk.45.nextn.eh_proj.weight",
        [0, 4095],
        (0, 1024),
        "layers.45.eh_proj.weight",
        [0, 4095],
        (0, 1024),
    ),
    (
        "mtp_shared_head_norm",
        "blk.45.nextn.shared_head_norm.weight",
        [0],
        (0, 256),
        "layers.45.shared_head.norm.weight",
        [0],
        (0, 256),
    ),
    (
        "mtp_exp_down_3",
        "blk.45.ffn_down_exps.weight",
        [3 * 4096 + 1],
        (0, 2048),
        "layers.45.mlp.experts.3.down_proj.weight",
        [1],
        (0, 2048),
    ),
    (
        "token_embd",
        "token_embd.weight",
        [154819],
        (0, 1024),
        "embed_tokens.weight",
        [154819],
        (0, 1024),
    ),
    ("output", "output.weight", [0], (0, 1024), "lm_head.weight", [0], (0, 1024)),
    # mmproj
    (
        "patch_embd_t0",
        "v.patch_embd.weight",
        list(range(3 * 14)),
        (0, 14),
        "visual.patch_embed.proj.weight",
        [c * 28 + r for c in range(3) for r in range(14)],
        (0, 14),
    ),
    (
        "patch_embd_t1",
        "v.patch_embd.weight.1",
        list(range(3 * 14)),
        (0, 14),
        "visual.patch_embed.proj.weight",
        [c * 28 + 14 + r for c in range(3) for r in range(14)],
        (0, 14),
    ),
    (
        "patch_merger",
        "mm.patch_merger.weight",
        list(range(64)),
        (0, 2),
        "visual.downsample.weight",
        list(range(64)),
        (0, 2),
    ),
    (
        "vision_qkv",
        "v.blk.0.attn_qkv.weight",
        [0, 3071],
        (0, 1024),
        "visual.blocks.0.attn.qkv.weight",
        [0, 3071],
        (0, 1024),
    ),
    (
        "vision_q_norm",
        "v.blk.0.attn_q_norm.weight",
        [0],
        (0, 64),
        "visual.blocks.0.attn.q_norm.weight",
        [0],
        (0, 64),
    ),
    (
        "vision_ffn_gate",
        "v.blk.23.ffn_gate.weight",
        [0],
        (0, 1024),
        "visual.blocks.23.mlp.gate_proj.weight",
        [0],
        (0, 1024),
    ),
    (
        "vision_ln1",
        "v.blk.5.ln1.weight",
        [0],
        (0, 1024),
        "visual.blocks.5.norm1.weight",
        [0],
        (0, 1024),
    ),
    (
        "vision_post_ln",
        "v.post_ln.weight",
        [0],
        (0, 1024),
        "visual.post_layernorm.weight",
        [0],
        (0, 1024),
    ),
    (
        "merger_fc",
        "mm.model.fc.weight",
        [0],
        (0, 1024),
        "visual.merger.proj.weight",
        [0],
        (0, 1024),
    ),
    (
        "merger_gate",
        "mm.gate.weight",
        [0],
        (0, 1024),
        "visual.merger.gate_proj.weight",
        [0],
        (0, 1024),
    ),
    (
        "merger_up",
        "mm.up.weight",
        [10239],
        (0, 1024),
        "visual.merger.up_proj.weight",
        [10239],
        (0, 1024),
    ),
    (
        "merger_down",
        "mm.down.weight",
        [0],
        (0, 1024),
        "visual.merger.down_proj.weight",
        [0],
        (0, 1024),
    ),
    (
        "merger_post_norm_bias",
        "mm.post_norm.bias",
        [0],
        (0, 1024),
        "visual.merger.post_projection_norm.bias",
        [0],
        (0, 1024),
    ),
]


def _hf_full_name(short: str) -> str:
    if short.startswith(("visual.", "layers.", "embed_tokens", "norm")):
        prefix = "model." if short.startswith("visual.") else "model.language_model."
        return prefix + short
    return short


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_config = urllib.request.urlopen(url(HF_REPO, HF_REV, "config.json")).read()
    (out_dir / "config.json").write_bytes(hf_config)

    gguf_infos: dict[str, tuple[str, str, list[int], int]] = {}
    tensors: list = []
    metadata = None
    for shard in SHARDS:
        address = url(GGUF_REPO, GGUF_REV, shard)
        header = gguf_header(address)
        if metadata is None:
            metadata = _metadata_json(header["kv"])
        tensors += _tensor_rows(header["tensors"])
        for name, ggml_type, ne, offset in header["tensors"]:
            gguf_infos[name] = (
                address,
                GGML_TYPES[ggml_type][0],
                list(reversed(ne)),
                header["data_start"] + offset,
            )
    (out_dir / "ud_iq4_xs.metadata.json").write_text(json.dumps(metadata, indent=1))
    (out_dir / "ud_iq4_xs.tensors.json").write_text(
        "[\n" + ",\n".join(json.dumps(t) for t in tensors) + "\n]\n"
    )

    address = url(GGUF_REPO, GGUF_REV, MMPROJ)
    header = gguf_header(address)
    (out_dir / "mmproj_bf16.metadata.json").write_text(
        json.dumps(_metadata_json(header["kv"]), indent=1)
    )
    (out_dir / "mmproj_bf16.tensors.json").write_text(
        "[\n"
        + ",\n".join(json.dumps(t) for t in _tensor_rows(header["tensors"]))
        + "\n]\n"
    )
    for name, ggml_type, ne, offset in header["tensors"]:
        gguf_infos[name] = (
            address,
            GGML_TYPES[ggml_type][0],
            list(reversed(ne)),
            header["data_start"] + offset,
        )

    index = json.loads(
        urllib.request.urlopen(
            url(HF_REPO, HF_REV, "model.safetensors.index.json")
        ).read()
    )["weight_map"]
    hf_infos: dict[str, tuple[str, str, list[int], int]] = {}
    shapes: dict[str, list] = {}
    for shard in sorted(set(index.values())):
        address = url(HF_REPO, HF_REV, shard)
        header, data_start = safetensors_header(address)
        for name, info in header.items():
            hf_infos[name] = (
                address,
                info["dtype"],
                info["shape"],
                data_start + info["data_offsets"][0],
            )
            collapsed = _EXPERT.sub(".mlp.experts.{e}.", name)
            entry = shapes.setdefault(collapsed, [info["dtype"], info["shape"], 0])
            if entry[:2] != [info["dtype"], info["shape"]]:
                raise RuntimeError(f"{name}: experts differ in dtype/shape")
            entry[2] += 1
    if set(hf_infos) != set(index):
        raise RuntimeError("safetensors headers and the index disagree")
    (out_dir / "hf_checkpoint_shapes.json").write_text(
        "{\n"
        + ",\n".join(
            f"{json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(shapes.items())
        )
        + "\n}\n"
    )

    samples = {}
    for key, g_name, g_rows, g_cols, h_short, h_rows, h_cols in SAMPLES:
        g_addr, g_type, g_shape, g_base = gguf_infos[g_name]
        h_name = _hf_full_name(h_short)
        h_addr, h_dtype, h_shape, h_base = hf_infos[h_name]
        g_shape2 = g_shape if len(g_shape) > 1 else [1, g_shape[0]]
        h_shape2 = h_shape if len(h_shape) > 1 else [1, h_shape[0]]
        sample = {
            "gguf": {
                "tensor": g_name,
                "type": g_type,
                "shape": g_shape,
                "rows": g_rows,
                "cols": list(g_cols),
                "data": base64.b64encode(
                    _read_rows(g_addr, g_base, g_type, g_shape2, g_rows, g_cols)
                ).decode(),
            },
            "hf": {
                "tensor": h_name,
                "dtype": h_dtype,
                "shape": h_shape,
                "rows": h_rows,
                "cols": list(h_cols),
                "data": base64.b64encode(
                    _read_rows(h_addr, h_base, h_dtype, h_shape2, h_rows, h_cols)
                ).decode(),
            },
        }
        scale = h_name.removesuffix("weight") + "weight_scale_inv"
        if h_dtype == "F8_E4M3" and scale in hf_infos:
            s_addr, s_dtype, s_shape, s_base = hf_infos[scale]
            s_rows = sorted({r // 128 for r in h_rows})
            s_cols = (h_cols[0] // 128, -(-h_cols[1] // 128))
            sample["hf"]["scale_inv"] = {
                "shape": s_shape,
                "rows": s_rows,
                "cols": list(s_cols),
                "data": base64.b64encode(
                    _read_rows(s_addr, s_base, s_dtype, s_shape, s_rows, s_cols)
                ).decode(),
            }
        samples[key] = sample
        print(key, "ok", file=sys.stderr)
    (out_dir / "transform_samples.json").write_text(json.dumps(samples, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/glm5next"))
