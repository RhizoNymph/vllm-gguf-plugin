# SPDX-License-Identifier: Apache-2.0
"""moe_vec_q with several rows per warp computes the same dot products in the
same order as one row per warp, so outputs are bit-identical for every
VLLM_GGUF_MOE_VEC_ROWS setting (read once per process, hence subprocesses)."""

import os
import subprocess
import sys

import pytest
import torch

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_SCRIPT = r"""
import sys, torch
from gguf import GGMLQuantizationType as T
import vllm_gguf_plugin.ops as ops
from tests.utils import get_gguf_moe_tensors, seed_everything
out = {}
for name in ("IQ2_S", "IQ3_XXS", "IQ4_NL", "IQ4_XS", "Q4_K", "Q8_0"):
    qt = T[name]
    w13, w2 = get_gguf_moe_tensors(512, qt)
    w = torch.tensor(w13.data, device="cuda")
    hidden = w.shape[-1] // __import__("gguf").GGML_QUANT_SIZES[qt][1] * __import__("gguf").GGML_QUANT_SIZES[qt][0]
    for tokens in (1, 3, 12):
        seed_everything(0)
        x = torch.rand(tokens, hidden, device="cuda", dtype=torch.bfloat16) - 0.5
        ids = torch.randint(0, w.shape[0], (tokens, 4), device="cuda", dtype=torch.int32)
        out[(name, tokens)] = ops.ggml_moe_a8_vec(x, w, ids, 4, qt, w.shape[1], tokens).cpu()
torch.save(out, sys.argv[1])
"""


def _run(tmp_path, rows):
    path = tmp_path / f"rows{rows}.pt"
    env = {**os.environ, "VLLM_GGUF_MOE_VEC_ROWS": str(rows)}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "-c", _SCRIPT, str(path)], check=True, env=env, cwd=root)
    return torch.load(path)


@needs_cuda
def test_rows_per_warp_do_not_change_results(tmp_path):
    base = _run(tmp_path, 1)
    for rows in (2, 4):
        other = _run(tmp_path, rows)
        for key, value in base.items():
            assert torch.equal(value, other[key]), (rows, key)
