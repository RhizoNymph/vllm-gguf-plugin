# SPDX-License-Identifier: Apache-2.0
"""With the grouped vec kernel serving both expert types, i-quant experts stay on
the vec path up to 3 routes per expert before the tensor-core path takes over."""

from gguf import GGMLQuantizationType as T

from vllm_gguf_plugin.quantization.moe_kernels import (
    GGUFMoEKernel,
    grouped_vec_available,
    select_moe_kernel,
)

# Qwen3.8-Flash-Next: 512 experts, top-10.
_SHAPE = dict(top_k=10, num_experts=512, host_resident=False, mma_available=True)


def test_grouped_vec_types():
    assert grouped_vec_available(T.IQ2_S, T.IQ4_NL)
    assert grouped_vec_available(T.IQ3_XXS, T.IQ4_NL)
    # Q2_0 layers (down transcoded to Q4_0) and the IQ4_XS gate/up layer keep the per-route kernel.
    assert not grouped_vec_available(T.IQ2_S, T.Q4_0)
    assert not grouped_vec_available(T.IQ4_XS, T.IQ4_NL)


def test_grouped_vec_moves_the_mma_switch_to_three_routes_per_expert():
    iq = dict(w13_type=T.IQ2_S, w2_type=T.IQ4_NL, grouped_vec=True)
    for n in (1, 12, 72, 128, 153):
        assert select_moe_kernel(n, **_SHAPE, **iq) == GGUFMoEKernel.VEC, n
    assert select_moe_kernel(154, **_SHAPE, **iq) == GGUFMoEKernel.MMA


def test_without_grouped_vec_the_i_quant_switch_is_unchanged():
    iq = dict(w13_type=T.IQ2_S, w2_type=T.IQ4_NL)
    assert select_moe_kernel(71, **_SHAPE, **iq) == GGUFMoEKernel.VEC
    assert select_moe_kernel(72, **_SHAPE, **iq) == GGUFMoEKernel.MMA
    mixed = dict(w13_type=T.IQ2_S, w2_type=T.Q4_0, grouped_vec=grouped_vec_available(T.IQ2_S, T.Q4_0))
    assert select_moe_kernel(72, **_SHAPE, **mixed) == GGUFMoEKernel.MMA
