# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GGUF GEMMs on row-strided activations.

Models split one fused projection into views (GLM-5.3-Flash's KDA feeds the
``f_a`` / ``g_a`` slices of ``in_proj_qkvbfg_a``'s output into ``f_b_proj`` /
``g_b_proj``), so a GGUF linear can receive ``x`` whose row stride is larger
than its width. The ggml kernels (``ggml_mul_mat_vec_a8`` / ``ggml_mul_mat_a8``
quantize ``x`` assuming dense rows), so only row 0 used to be right: every
later row read the neighbouring columns of the fused output.
"""

import contextlib

import pytest
import torch
from gguf import GGMLQuantizationType

from vllm_gguf_plugin.quantization import linear as gguf_linear

KERNELS = ("ggml_mul_mat_vec_a8", "ggml_mul_mat_a8")


def _strided(rows: int, width: int, stride: int, offset: int) -> torch.Tensor:
    base = torch.arange(rows * stride, dtype=torch.float32).view(rows, stride)
    return base[:, offset : offset + width]


@contextlib.contextmanager
def recorded_kernels():
    """Replace the ggml GEMMs with recorders of the activations they get."""
    seen: list[torch.Tensor] = []
    original = {name: getattr(gguf_linear.ops, name) for name in KERNELS}

    def record(weight, x, weight_type, rows):
        seen.append(x)
        return torch.zeros(x.shape[0], rows, dtype=x.dtype)

    for name in KERNELS:
        setattr(gguf_linear.ops, name, record)
    try:
        yield seen
    finally:
        for name, fn in original.items():
            setattr(gguf_linear.ops, name, fn)


@pytest.mark.parametrize("rows", [3, 15, 64])
def test_ggml_kernels_get_dense_rows(rows):
    x = _strided(rows, 128, stride=24896, offset=24640)
    assert not x.is_contiguous()
    weight = torch.zeros(256, 136, dtype=torch.uint8)  # Q8_0: 4 blocks of 34 B
    with recorded_kernels() as seen:
        gguf_linear._fused_mul_mat_gguf(x, weight, int(GGMLQuantizationType.Q8_0))
    assert len(seen) == 1
    assert seen[0].is_contiguous()
    torch.testing.assert_close(seen[0], x, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("rows", [1, 4, 15, 100])
@torch.inference_mode()
def test_strided_matches_contiguous_on_gpu(rows):
    """End to end on the real kernels (MMVQ for few rows, MMQ for more)."""
    torch.manual_seed(0)
    width, out = 128, 512
    q8_block_bytes = 34
    weight = torch.randint(0, 255, (out, width // 32 * q8_block_bytes), dtype=torch.uint8)
    # Keep the fp16 block scales finite and small.
    blocks = weight.view(out, width // 32, q8_block_bytes)
    blocks[..., :2] = torch.tensor([0x00, 0x20], dtype=torch.uint8)  # 2**-7 in fp16
    weight = weight.cuda()
    fused = torch.randn(rows, 3 * width, dtype=torch.bfloat16, device="cuda")
    x = fused[:, width : 2 * width]
    qtype = int(GGMLQuantizationType.Q8_0)
    strided = gguf_linear._fused_mul_mat_gguf(x, weight, qtype)
    dense = gguf_linear._fused_mul_mat_gguf(x.contiguous(), weight, qtype)
    torch.testing.assert_close(strided, dense, rtol=0, atol=0)
