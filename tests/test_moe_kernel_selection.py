"""Which GGUF MoE kernel runs for a given batch and expert placement."""

import pytest
from gguf import GGMLQuantizationType as T

from vllm_gguf_plugin.quantization.moe_kernels import (
    HOST_GROUPED_ROUTES_PER_EXPERT,
    MMQ_GROUPED_ROUTES_PER_EXPERT,
    MMQ_MIN_TOKENS,
    RESIDENT_GROUPED_ROUTES_PER_EXPERT,
    GGUFMoEKernel,
    select_moe_kernel,
)

GLM = dict(top_k=8, num_experts=288)
IQ = dict(w13_type=T.IQ3_S, w2_type=T.IQ4_XS)
KQ = dict(w13_type=T.Q4_K, w2_type=T.Q6_K)


@pytest.mark.parametrize("host_resident", [False, True])
def test_decode_reads_routed_experts_with_the_vec_kernel(host_resident):
    for types in (IQ, KQ):
        assert (
            select_moe_kernel(1, **GLM, **types, host_resident=host_resident)
            == GGUFMoEKernel.VEC
        )


@pytest.mark.parametrize("num_tokens", [512, 2048])
@pytest.mark.parametrize("types", [IQ, KQ], ids=["iq", "k-quant"])
def test_host_resident_prefill_moves_each_expert_once(num_tokens, types):
    assert (
        select_moe_kernel(num_tokens, **GLM, **types, host_resident=True)
        == GGUFMoEKernel.DEQUANT_GROUPED
    )


def test_host_resident_threshold_is_routes_per_expert():
    # 288 experts, top-8: grouped once tokens * 8 / 288 reaches the threshold.
    first_grouped = next(
        t for t in range(1, 1000) if t * 8 / 288 >= HOST_GROUPED_ROUTES_PER_EXPERT
    )
    assert (
        select_moe_kernel(first_grouped - 1, **GLM, **IQ, host_resident=True)
        == GGUFMoEKernel.VEC
    )
    assert (
        select_moe_kernel(first_grouped, **GLM, **IQ, host_resident=True)
        == GGUFMoEKernel.DEQUANT_GROUPED
    )


def test_resident_k_quants_use_mmq_for_prefill_then_grouped():
    assert (
        select_moe_kernel(MMQ_MIN_TOKENS, **GLM, **KQ, host_resident=False)
        == GGUFMoEKernel.VEC
    )
    assert (
        select_moe_kernel(MMQ_MIN_TOKENS + 1, **GLM, **KQ, host_resident=False)
        == GGUFMoEKernel.MMQ
    )
    first_grouped = next(
        t for t in range(1, 100_000) if t * 8 / 288 >= MMQ_GROUPED_ROUTES_PER_EXPERT
    )
    assert (
        select_moe_kernel(first_grouped - 1, **GLM, **KQ, host_resident=False)
        == GGUFMoEKernel.MMQ
    )
    assert (
        select_moe_kernel(first_grouped, **GLM, **KQ, host_resident=False)
        == GGUFMoEKernel.DEQUANT_GROUPED
    )


def test_resident_iq_experts_switch_to_grouped_for_large_batches():
    first_grouped = next(
        t
        for t in range(1, 100_000)
        if t * 8 / 288 >= RESIDENT_GROUPED_ROUTES_PER_EXPERT
    )
    assert (
        select_moe_kernel(first_grouped - 1, **GLM, **IQ, host_resident=False)
        == GGUFMoEKernel.VEC
    )
    assert (
        select_moe_kernel(first_grouped, **GLM, **IQ, host_resident=False)
        == GGUFMoEKernel.DEQUANT_GROUPED
    )


def test_mixed_iq_and_k_quant_layer_has_no_mmq_kernel():
    assert (
        select_moe_kernel(
            128, **GLM, w13_type=T.Q4_K, w2_type=T.IQ4_XS, host_resident=False
        )
        != GGUFMoEKernel.MMQ
    )


@pytest.mark.parametrize("unquantized", [T.F32, T.F16, T.BF16])
def test_unquantized_experts_use_the_naive_fallback(unquantized):
    assert (
        select_moe_kernel(
            16, **GLM, w13_type=unquantized, w2_type=unquantized, host_resident=False
        )
        == GGUFMoEKernel.NAIVE
    )


def test_mmq_is_avoided_for_expert_tensors_past_int32_offsets():
    # ggml_moe_a8 (CUDA MMQ) indexes the stacked experts with 32-bit offsets
    # and faults past 2 GiB (Q4_K gate/up of a 288-expert, 4096x2048 layer).
    assert (
        select_moe_kernel(
            512, **GLM, **KQ, host_resident=False, max_weight_bytes=(1 << 31) - 1
        )
        == GGUFMoEKernel.MMQ
    )
    assert (
        select_moe_kernel(
            512, **GLM, **KQ, host_resident=False, max_weight_bytes=1 << 31
        )
        == GGUFMoEKernel.DEQUANT_GROUPED
    )
