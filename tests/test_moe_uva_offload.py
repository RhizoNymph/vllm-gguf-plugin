"""GGUF fused-MoE experts under vLLM's UVA weight offload.

With an expert spec registered on ``GGUFConfig``, ``GGUFMoEMethod`` allocates
real packed expert parameters at model build time, so ``UVAOffloader`` moves
them to pinned host memory and counts them against ``--cpu-offload-gb``.
Weights then load into the host copy and every kernel path (vec, MMQ, Triton,
dequantize-then-grouped-GEMM) reads them through UVA.
"""

from collections.abc import Iterator

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as T
from gguf import dequantize
from torch.nn.parameter import UninitializedParameter

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

from vllm.config import (  # noqa: E402
    VllmConfig,
    get_current_vllm_config,
    set_current_vllm_config,
)
from vllm.distributed import (  # noqa: E402
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory  # noqa: E402
from vllm.model_executor.offloader.base import set_offloader  # noqa: E402
from vllm.model_executor.offloader.uva import UVAOffloader  # noqa: E402

from vllm_gguf_plugin import ops  # noqa: E402
from vllm_gguf_plugin.quantization.config import GGUFConfig  # noqa: E402
from vllm_gguf_plugin.quantization.moe_expert_spec import (  # noqa: E402
    GGUFExpertTensorSpec,
    GGUFMoEExpertSpec,
)
from vllm_gguf_plugin.quantization.moe_kernels import (  # noqa: E402
    GGUFMoEKernel,
    run_gguf_moe,
)

from .utils import get_gguf_moe_tensors  # noqa: E402

PREFIX = "model.layers.0.mlp.experts"
E, H, N, TOP_K = 16, 1024, 512, 4


@pytest.fixture(scope="module", autouse=True)
def dist_env(tmp_path_factory) -> Iterator[VllmConfig]:
    config = VllmConfig()
    path = tmp_path_factory.mktemp("dist")
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            backend="nccl",
            distributed_init_method=f"file://{path / 'init'}",
        )
        initialize_model_parallel(1, 1)
        yield config
    cleanup_dist_env_and_memory()


class _Experts:
    """Packed sample experts of one ggml type, first ``E`` experts."""

    def __init__(self, w13_type: T, w2_type: T):
        self.w13_type, self.w2_type = w13_type, w2_type
        self.w13 = np.ascontiguousarray(get_gguf_moe_tensors(512, w13_type)[0].data[:E])
        self.w2 = np.ascontiguousarray(get_gguf_moe_tensors(512, w2_type)[1].data[:E])
        assert self.w13.shape[:2] == (E, 2 * N) and self.w2.shape[:2] == (E, H)

    @property
    def spec(self) -> GGUFMoEExpertSpec:
        return GGUFMoEExpertSpec(
            w13=GGUFExpertTensorSpec(self.w13_type, E, 2 * N, H),
            w2=GGUFExpertTensorSpec(self.w2_type, E, H, N),
        )

    def dequantized(self) -> tuple[torch.Tensor, torch.Tensor]:
        w13 = torch.from_numpy(dequantize(self.w13, self.w13_type)).cuda()
        w2 = torch.from_numpy(dequantize(self.w2, self.w2_type)).cuda()
        return w13.float(), w2.float()


def _build_layer(
    experts: _Experts | None,
    offloader: UVAOffloader | None = None,
    swiglu_limit: float | None = None,
):
    quant_config = GGUFConfig()
    if experts is not None:
        quant_config.register_moe_expert_specs({PREFIX: experts.spec})
    # Layers register under their prefix; tests build the same layer repeatedly.
    get_current_vllm_config().compilation_config.static_forward_context.pop(
        PREFIX, None
    )
    set_offloader(offloader)
    try:
        with torch.device("cuda"):
            runner = FusedMoEFactory(
                num_experts=E,
                top_k=TOP_K,
                hidden_size=H,
                intermediate_size=N,
                quant_config=quant_config,
                prefix=PREFIX,
                swiglu_limit=swiglu_limit,
            )
        if offloader is not None:
            offloader.wrap_modules(iter([runner]), prefix=PREFIX)
    finally:
        set_offloader(None)
    return runner.routed_experts


def _load(layer, experts: _Experts) -> None:
    """Feed per-expert tensors the way a model's load_weights does."""
    for e in range(E):
        w13 = torch.from_numpy(experts.w13[e])
        w2 = torch.from_numpy(experts.w2[e])
        for shard_id, tensor in (("w1", w13[:N]), ("w3", w13[N:])):
            name = f"{PREFIX}.{e}.{'gate' if shard_id == 'w1' else 'up'}_proj.weight"
            layer.w13_weight.weight_loader(
                layer.w13_weight, tensor, name, shard_id=shard_id, expert_id=e
            )
            layer.w13_weight_type.weight_loader(
                layer.w13_weight_type,
                torch.tensor(int(experts.w13_type)),
                name,
                shard_id=shard_id,
                expert_id=e,
            )
        name = f"{PREFIX}.{e}.down_proj.weight"
        layer.w2_weight.weight_loader(
            layer.w2_weight, w2, name, shard_id="w2", expert_id=e
        )
        layer.w2_weight_type.weight_loader(
            layer.w2_weight_type,
            torch.tensor(int(experts.w2_type)),
            name,
            shard_id="w2",
            expert_id=e,
        )
    layer.quant_method.process_weights_after_loading(layer)


def _routing(num_tokens: int, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(num_tokens, H, device="cuda", generator=gen).to(torch.bfloat16)
    scores = torch.rand(num_tokens, E, device="cuda", generator=gen)
    weights, ids = scores.topk(TOP_K, dim=-1)
    return x, (weights / weights.sum(-1, keepdim=True)).to(torch.bfloat16), ids.int()


def _reference(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    clamp_limit: float | None = None,
) -> torch.Tensor:
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xf = x.float()
    for e in ids.unique().tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = xf[tok] @ w13[e].T
        gate, up = h[:, :N], h[:, N:]
        if clamp_limit is not None:
            gate = gate.clamp(max=clamp_limit)
            up = up.clamp(min=-clamp_limit, max=clamp_limit)
        y = (F.silu(gate) * up) @ w2[e].T
        out.index_add_(0, tok, y * weights[tok, slot, None].float())
    return out


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref).norm() / ref.norm()).item()


TYPE_PAIRS = [
    (T.IQ3_S, T.IQ4_XS),
    (T.IQ4_XS, T.Q6_K),
    (T.Q4_K, T.Q6_K),
    (T.Q6_K, T.IQ3_S),
]


# --- Offload accounting -------------------------------------------------------


def test_offloaded_experts_live_in_pinned_host_memory_and_use_the_budget():
    experts = _Experts(T.IQ3_S, T.IQ4_XS)
    expert_bytes = experts.w13.nbytes + experts.w2.nbytes
    offloader = UVAOffloader(1 << 30, {"experts"})

    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    layer = _build_layer(experts, offloader)
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()

    for param in (layer.w13_weight, layer.w2_weight):
        assert not isinstance(param, UninitializedParameter)
        assert param.dtype == torch.uint8
        assert param.is_cuda
        assert getattr(param, "_vllm_is_uva_offloaded", False)
    assert tuple(layer.w13_weight.shape) == experts.w13.shape
    assert tuple(layer.w2_weight.shape) == experts.w2.shape
    # The weight-type params (one byte each) are offloaded too.
    assert expert_bytes <= offloader.cpu_offload_bytes <= expert_bytes + 16
    # Nothing for the experts stays allocated on the device.
    assert after - before < (1 << 20)


def test_budget_smaller_than_the_layer_keeps_the_rest_on_the_device():
    experts = _Experts(T.IQ3_S, T.IQ4_XS)
    offloader = UVAOffloader(experts.w13.nbytes, {"experts"})

    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    layer = _build_layer(experts, offloader)
    after = torch.cuda.memory_allocated()

    assert getattr(layer.w13_weight, "_vllm_is_uva_offloaded", False)
    assert not getattr(layer.w2_weight, "_vllm_is_uva_offloaded", False)
    assert after - before >= experts.w2.nbytes


def test_without_a_spec_experts_stay_lazily_materialized():
    layer = _build_layer(None, UVAOffloader(1 << 30, {"experts"}))
    assert isinstance(layer.w13_weight, UninitializedParameter)
    assert isinstance(layer.w2_weight, UninitializedParameter)


def test_loading_copies_exact_bytes_into_host_memory():
    experts = _Experts(T.IQ3_S, T.IQ4_XS)
    layer = _build_layer(experts, UVAOffloader(1 << 30, {"experts"}))
    _load(layer, experts)

    assert np.array_equal(layer.w13_weight.cpu().numpy(), experts.w13)
    assert np.array_equal(layer.w2_weight.cpu().numpy(), experts.w2)
    assert layer.w13_weight_type.weight_type == experts.w13_type
    assert layer.w2_weight_type.weight_type == experts.w2_type
    # Still host memory after post-processing.
    assert getattr(layer.w13_weight, "_vllm_is_uva_offloaded", False)


def test_loading_a_different_type_than_the_spec_fails():
    experts = _Experts(T.IQ3_S, T.IQ4_XS)
    layer = _build_layer(experts)
    with pytest.raises(ValueError, match="ggml type"):
        layer.w13_weight_type.weight_loader(
            layer.w13_weight_type,
            torch.tensor(int(T.Q4_K)),
            f"{PREFIX}.0.gate_proj.weight",
            shard_id="w1",
            expert_id=0,
        )


# --- Correctness: offloaded vs resident vs dequantized reference --------------


@pytest.mark.parametrize("num_tokens", [3, 40, 200])
@pytest.mark.parametrize("types", TYPE_PAIRS, ids=lambda p: f"{p[0].name}-{p[1].name}")
@torch.inference_mode()
def test_offloaded_and_resident_layers_match_the_reference(types, num_tokens):
    experts = _Experts(*types)
    w13_ref, w2_ref = experts.dequantized()
    x, weights, ids = _routing(num_tokens)
    ref = _reference(x, w13_ref, w2_ref, weights, ids)

    outputs = {}
    for where, offloader in (
        ("resident", None),
        ("offloaded", UVAOffloader(1 << 30, {"experts"})),
    ):
        layer = _build_layer(experts, offloader)
        _load(layer, experts)
        outputs[where] = layer.quant_method.apply(layer, x, weights, ids, None, None)

    for where, out in outputs.items():
        assert _rel_err(out, ref) < 3e-2, where
    # The two may run different kernels (e.g. MMQ resident, grouped offloaded).
    assert _rel_err(outputs["offloaded"], outputs["resident"].float()) < 3e-2


# --- swiglu clamp ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("types", "num_tokens", "offload", "cuda"),
    [
        ((T.IQ3_S, T.IQ4_XS), 3, False, True),  # vec kernel
        ((T.Q4_K, T.Q6_K), 200, False, True),  # CUDA MMQ
        ((T.Q4_K, T.Q6_K), 200, False, False),  # Triton grouped kernel
        ((T.IQ3_S, T.IQ4_XS), 200, True, True),  # dequantize + grouped GEMM
    ],
    ids=["vec", "mmq", "triton", "dequant-grouped"],
)
@torch.inference_mode()
def test_swiglu_limit_clamps_gate_and_up(types, num_tokens, offload, cuda, monkeypatch):
    if not cuda:
        monkeypatch.setattr(ops, "_CUDA_ENABLED", False)
    experts = _Experts(*types)
    w13_ref, w2_ref = experts.dequantized()
    x, weights, ids = _routing(num_tokens)
    h = x.float() @ w13_ref[ids.unique()].reshape(-1, H).T
    limit = 0.25 * h.abs().max().item()

    layer = _build_layer(
        experts,
        UVAOffloader(1 << 30, {"experts"}) if offload else None,
        swiglu_limit=limit,
    )
    _load(layer, experts)
    out = layer.quant_method.apply(layer, x, weights, ids, None, None)

    clamped = _reference(x, w13_ref, w2_ref, weights, ids, clamp_limit=limit)
    unclamped = _reference(x, w13_ref, w2_ref, weights, ids)
    assert _rel_err(clamped, unclamped) > 0.1  # the clamp matters here
    assert _rel_err(out, clamped) < 3e-2


# --- Kernel paths -----------------------------------------------------------------


def _packed(experts: _Experts, offloaded: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if not offloaded:
        return torch.from_numpy(experts.w13).cuda(), torch.from_numpy(experts.w2).cuda()
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    return (
        get_accelerator_view_from_cpu_tensor(
            torch.from_numpy(experts.w13).pin_memory()
        ),
        get_accelerator_view_from_cpu_tensor(torch.from_numpy(experts.w2).pin_memory()),
    )


@pytest.mark.parametrize("offloaded", [False, True], ids=["resident", "offloaded"])
@pytest.mark.parametrize("types", TYPE_PAIRS, ids=lambda p: f"{p[0].name}-{p[1].name}")
@torch.inference_mode()
def test_dequant_grouped_matches_vec(types, offloaded):
    experts = _Experts(*types)
    w13, w2 = _packed(experts, offloaded)
    w13_ref, w2_ref = experts.dequantized()
    x, weights, ids = _routing(96, seed=3)
    ids[5] = -1  # padded token
    weights[5] = 0
    kwargs = dict(
        w13_type=int(experts.w13_type),
        w2_type=int(experts.w2_type),
        activation="silu",
        w13_host_resident=offloaded,
        w2_host_resident=offloaded,
    )

    vec = run_gguf_moe(GGUFMoEKernel.VEC, x, w13, w2, weights, ids, **kwargs)
    grouped = run_gguf_moe(
        GGUFMoEKernel.DEQUANT_GROUPED, x, w13, w2, weights, ids, **kwargs
    )

    valid = ids[:, 0] >= 0
    ref = _reference(x[valid], w13_ref, w2_ref, weights[valid], ids[valid])
    assert (grouped[5] == 0).all()
    assert _rel_err(grouped[valid], ref) < 1e-2
    assert _rel_err(vec[valid], ref) < 3e-2
    assert _rel_err(grouped, vec) < 3e-2


@pytest.mark.parametrize("chunk_experts", [1, 3, 7])
@torch.inference_mode()
def test_dequant_grouped_is_independent_of_the_expert_chunking(chunk_experts):
    experts = _Experts(T.IQ3_S, T.IQ4_XS)
    w13, w2 = _packed(experts, offloaded=True)
    x, weights, ids = _routing(64, seed=5)
    kwargs = dict(
        w13_type=int(experts.w13_type),
        w2_type=int(experts.w2_type),
        activation="silu",
        w13_host_resident=True,
        w2_host_resident=False,
    )

    whole = run_gguf_moe(
        GGUFMoEKernel.DEQUANT_GROUPED,
        x,
        w13,
        w2,
        weights,
        ids,
        chunk_experts=E,
        **kwargs,
    )
    chunked = run_gguf_moe(
        GGUFMoEKernel.DEQUANT_GROUPED,
        x,
        w13,
        w2,
        weights,
        ids,
        chunk_experts=chunk_experts,
        **kwargs,
    )
    torch.testing.assert_close(chunked, whole, atol=1e-2, rtol=1e-2)


@torch.inference_mode()
def test_dequant_grouped_with_host_experts_replays_in_a_cuda_graph():
    experts = _Experts(T.IQ3_S, T.IQ4_XS)
    w13, w2 = _packed(experts, offloaded=True)
    x, weights, ids = _routing(80, seed=7)
    kwargs = dict(
        w13_type=int(experts.w13_type),
        w2_type=int(experts.w2_type),
        activation="silu",
        w13_host_resident=True,
        w2_host_resident=True,
        chunk_experts=5,
    )
    eager = run_gguf_moe(
        GGUFMoEKernel.DEQUANT_GROUPED, x, w13, w2, weights, ids, **kwargs
    )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):  # warm up the Triton kernels outside capture
        run_gguf_moe(GGUFMoEKernel.DEQUANT_GROUPED, x, w13, w2, weights, ids, **kwargs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run_gguf_moe(
            GGUFMoEKernel.DEQUANT_GROUPED, x, w13, w2, weights, ids, **kwargs
        )
    x2, weights2, ids2 = _routing(80, seed=8)
    x.copy_(x2)
    weights.copy_(weights2)
    ids.copy_(ids2)
    graph.replay()
    torch.cuda.synchronize()

    expected = run_gguf_moe(
        GGUFMoEKernel.DEQUANT_GROUPED, x, w13, w2, weights, ids, **kwargs
    )
    torch.testing.assert_close(captured, expected)
    assert not torch.equal(captured, eager)
