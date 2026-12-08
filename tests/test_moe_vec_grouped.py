# SPDX-License-Identifier: Apache-2.0
"""The grouped i-quant MoE vec kernel (one block per distinct expert, each weight
sub-block decoded once for every route to it) matches moe_vec_q up to float
rounding, for routes that share experts, prefill-sized batches that need several
rounds per expert, and the down projection's one-route-per-row layout; and it is
deterministic. VLLM_GGUF_MOE_VEC_GROUPED is read once per process, hence the
subprocesses."""

import os
import subprocess
import sys

import pytest
import torch

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_SCRIPT = r"""
import sys, torch, gguf
from gguf import GGMLQuantizationType as T
import vllm_gguf_plugin.ops as ops
from tests.utils import get_gguf_moe_tensors, seed_everything

def width(w, qt):
    block, size = gguf.GGML_QUANT_SIZES[qt]
    return w.shape[-1] // size * block

out = {}
for name in ("IQ2_S", "IQ3_XXS", "IQ4_NL"):
    qt = T[name]
    w13, w2 = get_gguf_moe_tensors(512, qt)
    w13 = torch.tensor(w13.data, device="cuda")
    w2 = torch.tensor(w2.data, device="cuda")
    experts = w13.shape[0]
    for tokens, mode in ((1, "rand"), (3, "rand"), (4, "shared"), (12, "rand"), (12, "shared"),
                         (40, "shared"), (40, "rand")):
        seed_everything(0)
        if mode == "rand":
            ids = torch.randint(0, experts, (tokens, 4), device="cuda", dtype=torch.int32)
        else:
            # Six experts for every token: each expert gets about 2/3 of the tokens (several rounds at 40 tokens).
            pool = torch.randperm(experts, device="cuda")[:6]
            ids = torch.stack([pool[torch.randperm(6, device="cuda")[:4]] for _ in range(tokens)]).to(torch.int32)
        x = torch.rand(tokens, width(w13, qt), device="cuda", dtype=torch.bfloat16) - 0.5
        out[(name, "w13", tokens, mode)] = ops.ggml_moe_a8_vec(
            x, w13, ids, 4, qt, w13.shape[1], tokens).float().cpu()
        h = torch.rand(tokens * 4, width(w2, qt), device="cuda", dtype=torch.bfloat16) - 0.5
        out[(name, "w2", tokens, mode)] = ops.ggml_moe_a8_vec(
            h, w2, ids.reshape(-1, 1), 1, qt, w2.shape[1], tokens * 4).float().cpu()
torch.save(out, sys.argv[1])
"""


def _run(tmp_path, grouped: bool, tag: str):
    path = tmp_path / f"{tag}.pt"
    env = {**os.environ, "VLLM_GGUF_MOE_VEC_GROUPED": "1" if grouped else "0"}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "-c", _SCRIPT, str(path)], check=True, env=env, cwd=root)
    return torch.load(path)


@needs_cuda
def test_grouped_matches_per_route_kernel(tmp_path):
    ref = _run(tmp_path, False, "ref")
    got = _run(tmp_path, True, "grouped")
    assert ref.keys() == got.keys()
    for key, expected in ref.items():
        scale = expected.abs().max().item()
        torch.testing.assert_close(got[key], expected, rtol=2e-2, atol=2e-2 * scale, msg=str(key))


@needs_cuda
def test_grouped_is_deterministic(tmp_path):
    first = _run(tmp_path, True, "a")
    second = _run(tmp_path, True, "b")
    for key, value in first.items():
        assert torch.equal(value, second[key]), key
