# SPDX-License-Identifier: Apache-2.0
"""The vec MoE path's fused epilogue (triton/moe_epilogue.py): the gated
activation with per-expert gate/up scales, and the router-weighted top-k sum
with per-expert down scales, against torch references; and the vec path with
and without it. Needs CUDA (Triton) and the _C_gguf extension for the path
tests."""

import pytest
import torch
from gguf import GGMLQuantizationType as T

import vllm_gguf_plugin.quantization.moe_kernels as moe_kernels
from vllm_gguf_plugin import ops
from vllm_gguf_plugin.quantization.moe_kernels import GGUFMoEKernel, run_gguf_moe

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

E = 16


def _situ(g, u, beta, linear_beta):
    gate = 0.5 * beta * torch.tanh(g / beta) * (1 + torch.tanh(g / 2))
    up = linear_beta * torch.tanh(u / linear_beta) if linear_beta else u
    return gate * up


def _ids(tokens, top_k, seed, padded_token=False):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E, generator=g)[:top_k] for _ in range(tokens)])
    ids = ids.to(torch.int32)
    if padded_token:
        ids[-1] = -1
    return ids.cuda()


@pytest.mark.parametrize("act", ["silu", "situ"])
@pytest.mark.parametrize("with_scale", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_gated_act_rows_matches_torch(act, with_scale, dtype):
    from vllm_gguf_plugin.triton.moe_epilogue import ACT_SILU, ACT_SITU, gated_act_rows

    tokens, top_k, width = 5, 4, 1152
    torch.manual_seed(0)
    ids = _ids(tokens, top_k, seed=1, padded_token=True)
    x = (torch.randn(tokens * top_k, 2 * width, device="cuda") * 3).to(dtype)
    scale = (torch.rand(E, device="cuda") + 0.5) if with_scale else None
    got = gated_act_rows(x, ids, scale, ACT_SITU if act == "situ" else ACT_SILU, 4.0, 25.0)

    xf = x.float()
    if scale is not None:
        xf = xf * scale[ids.reshape(-1).clamp_min(0).long()][:, None]
    g, u = xf[:, :width], xf[:, width:]
    want = _situ(g, u, 4.0, 25.0) if act == "situ" else torch.nn.functional.silu(g) * u
    assert got.dtype == dtype and got.shape == (tokens * top_k, width)
    # fp32: the kernel's exp-based tanh is within ~1e-6 relative of torch.tanh.
    tol = {torch.float32: 1e-4, torch.float16: 2e-3, torch.bfloat16: 1e-2}[dtype]
    torch.testing.assert_close(got.float(), want, rtol=tol, atol=tol)


@pytest.mark.parametrize("with_scale", [False, True])
@pytest.mark.parametrize("tokens,top_k", [(1, 8), (6, 4)])
@torch.inference_mode()
def test_weighted_route_sum_matches_torch_and_skips_padded_slots(with_scale, tokens, top_k):
    from vllm_gguf_plugin.triton.moe_epilogue import weighted_route_sum

    hidden = 2304
    torch.manual_seed(0)
    ids = _ids(tokens, top_k, seed=2, padded_token=tokens > 1)
    y = torch.randn(tokens * top_k, hidden, device="cuda").to(torch.bfloat16)
    if tokens > 1:
        y.view(tokens, top_k, hidden)[-1] = float("nan")  # never read into the sum
    w = torch.rand(tokens, top_k, device="cuda")
    scale = (torch.rand(E, device="cuda") + 0.5) if with_scale else None
    got = weighted_route_sum(y, w, ids, scale)

    valid = (ids >= 0).float()
    ww = w * valid
    if scale is not None:
        ww = ww * scale[ids.clamp_min(0).long()]
    yf = torch.nan_to_num(y.float().view(tokens, top_k, hidden)) * valid[..., None]
    want = (yf * ww[..., None]).sum(1)
    assert got.dtype == y.dtype and torch.isfinite(got).all()
    torch.testing.assert_close(got.float(), want, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not ops._CUDA_ENABLED, reason="needs the _C_gguf extension")
@pytest.mark.parametrize("w_type", [T.Q4_K, T.IQ4_NL])
@pytest.mark.parametrize("tokens", [1, 3])
@torch.inference_mode()
def test_vec_path_with_and_without_the_fused_epilogue(monkeypatch, w_type, tokens):
    """IQ4_NL takes the grouped vec kernel, which needs clamped ids."""
    from .utils import get_gguf_moe_tensors

    w13_t, w2_t = get_gguf_moe_tensors(512, w_type)
    w13 = torch.tensor(w13_t.data, device="cuda")
    w2 = torch.tensor(w2_t.data, device="cuda")
    experts, top_k = w13.shape[0], 4
    hidden = 512
    g = torch.Generator().manual_seed(3)
    x = torch.rand(tokens, hidden, generator=g).to(torch.bfloat16).cuda()
    ids = torch.stack(
        [torch.randperm(experts, generator=g)[:top_k] for _ in range(tokens)]
    ).to(torch.int32).cuda()
    if tokens > 1:
        ids[-1] = -1
    w = torch.rand(tokens, top_k, generator=g).cuda()
    s13 = (torch.rand(experts, generator=g) + 0.5).cuda()
    s2 = (torch.rand(experts, generator=g) + 0.5).cuda()

    def run():
        return run_gguf_moe(
            GGUFMoEKernel.VEC, x, w13, w2, w, ids, int(w_type), int(w_type), "situ",
            situ_beta=4.0, situ_linear_beta=25.0, w13_scale=s13, w2_scale=s2,
        ).float()

    monkeypatch.setattr(moe_kernels, "FUSED_VEC_EPILOGUE", False)
    ref = run()
    monkeypatch.setattr(moe_kernels, "FUSED_VEC_EPILOGUE", True)
    got = run()
    assert torch.isfinite(got).all()
    if tokens > 1:
        assert torch.all(got[-1] == 0) and torch.all(ref[-1] == 0)
    assert ((got - ref).norm() / ref.norm()).item() < 2e-2
