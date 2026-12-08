# SPDX-License-Identifier: Apache-2.0
"""The interleaved Q6_K small-batch kernel (VLLM_GGUF_MMVQ_IL=1) matches the
per-vector mmvq within float rounding for 1..8 rows, odd row counts and rows
past the 512-padded width, and is deterministic; with it on, Q6_K batches of
up to 8 rows go to mmvq whatever VLLM_GGUF_MMA_MMQ says, other types are
unchanged. The extension reads the variable once per process, hence the
subprocesses."""

import os
import subprocess
import sys

import pytest
import torch
from gguf import GGMLQuantizationType

import vllm_gguf_plugin.quantization.linear as gguf_linear

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_SCRIPT = r"""
import sys, torch, gguf
import vllm_gguf_plugin.ops as ops
from tests.utils import get_gguf_sample_tensors, seed_everything
T = gguf.GGMLQuantizationType
out = {}
for hidden in (256, 1024):
    for t in get_gguf_sample_tensors(hidden, T.Q6_K):
        w = torch.tensor(t.data, device="cuda")
        block, size = gguf.GGML_QUANT_SIZES[T.Q6_K]
        cols = w.shape[1] // size * block
        for rows in (w.shape[0], w.shape[0] - 3):
            for m in (1, 2, 3, 4, 5, 8):
                seed_everything(0)
                x = torch.rand(m, cols, device="cuda", dtype=torch.bfloat16) - 0.5
                out[(t.name, rows, m)] = ops.ggml_mul_mat_vec_a8(w[:rows].contiguous(), x, int(T.Q6_K), rows).float().cpu()
        break
torch.save(out, sys.argv[1])
"""


def _run(tmp_path, il: bool, tag: str):
    path = tmp_path / f"{tag}.pt"
    env = {**os.environ, "VLLM_GGUF_MMVQ_IL": "1" if il else "0"}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "-c", _SCRIPT, str(path)], check=True, env=env, cwd=root)
    return torch.load(path)


@needs_cuda
def test_interleaved_matches_per_vector_mmvq(tmp_path):
    ref = _run(tmp_path, False, "ref")
    got = _run(tmp_path, True, "il")
    assert ref.keys() == got.keys()
    for key, expected in ref.items():
        scale = expected.abs().max().item()
        torch.testing.assert_close(got[key], expected, rtol=2e-2, atol=2e-2 * scale, msg=str(key))


@needs_cuda
def test_interleaved_is_deterministic(tmp_path):
    first = _run(tmp_path, True, "a")
    second = _run(tmp_path, True, "b")
    for key, value in first.items():
        assert torch.equal(value, second[key]), key


def _packed(rows: int, cols: int, quant_type: GGMLQuantizationType) -> torch.Tensor:
    from gguf import GGML_QUANT_SIZES

    block, size = GGML_QUANT_SIZES[quant_type]
    return torch.empty(rows, cols // block * size, dtype=torch.uint8)


@pytest.mark.parametrize("mma", [False, True])
def test_interleaved_takes_q6_k_up_to_eight_rows(monkeypatch, mma):
    monkeypatch.setattr(gguf_linear, "_MMA_MMQ", mma)
    monkeypatch.setattr(gguf_linear, "_MMVQ_IL", True)
    for rows, cols in ((10240, 2560), (248320, 2560), (640, 2560)):
        weight = _packed(rows, cols, GGMLQuantizationType.Q6_K)
        assert gguf_linear._mmvq_max_rows(weight, int(GGMLQuantizationType.Q6_K)) == 8
    # Other types keep their thresholds.
    weight = _packed(10240, 2560, GGMLQuantizationType.Q4_K)
    assert gguf_linear._mmvq_max_rows(weight, int(GGMLQuantizationType.Q4_K)) == 2
