# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash GGUF conversions, checked numerically against the HF
checkpoint (real bytes of both repos, ``transform_samples.json``) and on
synthetic tensors that run llama.cpp's forward conversion."""

import gguf
import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType

from vllm_gguf_plugin.weight_utils import weight_type_name
from vllm_gguf_plugin.weights_adapter.glm5next import (
    Conversion,
    Glm5NextGGUFMetadata,
    build_load_plan,
    glm5next_targets,
    glm5next_weights,
    merge_patch_embed,
    rebuild_kv_b,
)

from .glm5next_fixtures import (
    DENSE,
    backbone_and_mmproj,
    cosine,
    decode_gguf,
    decode_hf,
    gguf_packed,
    metadata_kv,
    rel_err,
    samples,
)

pytestmark = [pytest.mark.cpu]

T = GGMLQuantizationType
SAMPLES = samples()


@pytest.fixture(scope="module")
def meta():
    return Glm5NextGGUFMetadata.from_kv(metadata_kv())


def _stream(meta, parts):
    """Run ``parts`` ([(gguf name, packed tensor, ggml type)]) through the
    adapter's weight stream as the GGUF reader would yield them."""
    types = {name: qtype for name, _, qtype in parts}
    # the NextN block is loaded by the MTP draft only
    nextn_only = all(name.startswith("blk.45.") for name in types)
    plan = build_load_plan(types, meta, nextn_only=nextn_only)
    raw = []
    for name, packed, qtype in parts:
        stream_name = plan.name_map[name]
        if qtype not in DENSE:
            raw.append((weight_type_name(stream_name), torch.tensor(int(qtype))))
        raw.append((stream_name, packed))
    return list(glm5next_weights(raw, plan))


def _single(meta, key, shape=None):
    sample = SAMPLES[key]
    packed, qtype = gguf_packed(sample)
    if shape is not None:
        packed = packed.reshape(shape)
    out = _stream(meta, [(sample["gguf"]["tensor"], packed, qtype)])
    values = [(n, t) for n, t in out if not n.endswith("weight_type")]
    assert len(values) == 1, [n for n, _ in out]
    return values[0], [n for n, _ in out if n.endswith("weight_type")]


def _check_name(meta, key):
    sample = SAMPLES[key]
    target = glm5next_targets([sample["gguf"]["tensor"]], meta)[
        sample["gguf"]["tensor"]
    ]
    hf = sample["hf"]["tensor"]
    if target.conversion is Conversion.EXPERTS:
        expert = int(hf.split(".mlp.experts.")[1].split(".")[0])
        assert target.hf_name.format(e=expert) == hf
    else:
        assert target.hf_name == hf
    return target


# Exact: F32 copies of BF16 / F32 tensors, BF16 copies of BF16 tensors.
EXACT = [
    "dt_bias",
    "o_norm",
    "hc_ffn_base",
    "indexer_weights_proj",
    "indexer_k_norm_bias",
    "kpool_ape",
    "router",
    "exp_probs_b",
    "mtp_shared_head_norm",
    "vision_qkv",
    "vision_q_norm",
    "vision_ffn_gate",
    "vision_ln1",
    "vision_post_ln",
    "merger_fc",
    "merger_gate",
    "merger_up",
    "merger_down",
    "merger_post_norm_bias",
    "patch_merger",
]
# Q8_0 requantizations of BF16 or block-FP8 tensors, and Q6_K of BF16.
CLOSE = {
    "kda_q_proj": 1e-2,
    "kda_beta": 1e-2,
    "kda_o_proj": 1e-2,
    "dense_down": 1e-2,
    "q_a": 1e-2,
    "kv_a_mqa": 1e-2,
    "mla_o_proj": 1e-2,
    "indexer_wq_b": 1e-2,
    "shexp_gate": 1e-2,
    "token_embd": 1e-2,
    "output": 3e-2,
}
# Dequantized to dense on load (stream output compared to HF).
DEQUANTIZED = {
    "hc_attn_fn": (torch.float32, 1e-2),
    "indexer_wk": (torch.bfloat16, 1e-2),
    "kpool_gate": (torch.bfloat16, 1e-2),
    "mtp_eh_proj": (torch.bfloat16, 1e-2),
}


def test_every_sample_is_checked():
    checked = (
        set(EXACT)
        | set(CLOSE)
        | set(DEQUANTIZED)
        | {"a_log", "q_conv1d", "k_b_h0", "k_b_h63", "v_b_h0", "v_b_h63"}
        | {"patch_embd_t0", "patch_embd_t1"}
        | {"exp_down_0", "exp_down_137", "exp_gate_287", "exp_up_42", "mtp_exp_down_3"}
    )
    assert checked == set(SAMPLES)


@pytest.mark.parametrize("key", EXACT)
def test_exact_copies(meta, key):
    target = _check_name(meta, key)
    # dense in the GGUF: served as is (also for modules built unquantized)
    assert target.conversion in (Conversion.NONE, Conversion.DEQUANT_BF16)
    (_, value), types = _single(meta, key)
    assert not types
    np.testing.assert_array_equal(value.float().numpy(), decode_hf(SAMPLES[key]))


@pytest.mark.parametrize("key", sorted(CLOSE))
def test_packed_tensors_are_served_packed_and_match(meta, key):
    sample = SAMPLES[key]
    target = _check_name(meta, key)
    assert target.conversion is Conversion.NONE
    packed, qtype = gguf_packed(sample)
    (_, value), types = _single(meta, key)
    assert len(types) == 1
    assert value.dtype == torch.uint8 and torch.equal(value, packed)
    assert rel_err(decode_gguf(sample), decode_hf(sample)) < CLOSE[key]


@pytest.mark.parametrize("key", sorted(DEQUANTIZED))
def test_dequantized_on_load(meta, key):
    dtype, tol = DEQUANTIZED[key]
    target = _check_name(meta, key)
    assert target.conversion in (Conversion.DEQUANT_F32, Conversion.DEQUANT_BF16)
    (name, value), types = _single(meta, key)
    assert not types, "a dequantized tensor must not carry a weight_type"
    assert name == target.hf_name
    assert value.dtype == dtype
    sample = SAMPLES[key]
    np.testing.assert_array_equal(
        value.float().numpy(), torch.from_numpy(decode_gguf(sample)).to(dtype).float()
    )
    assert rel_err(value.float().numpy(), decode_hf(sample)) < tol


def test_a_log_is_recovered_from_ssm_a(meta):
    target = _check_name(meta, "a_log")
    assert target.conversion is Conversion.A_LOG
    (_, value), _ = _single(meta, "a_log", shape=(64,))
    hf = decode_hf(SAMPLES["a_log"]).ravel()
    np.testing.assert_allclose(value.numpy(), hf, atol=2e-6, rtol=1e-6)


def test_conv_weights_take_the_hf_layout(meta):
    target = _check_name(meta, "q_conv1d")
    assert target.conversion is Conversion.CONV
    # GGUF ne [4, 1, C] (torch [C, 1, 4]); some converters drop the 1.
    for shape in ((16, 1, 4), (16, 4)):
        (_, value), _ = _single(meta, "q_conv1d", shape=shape)
        assert tuple(value.shape) == (16, 1, 4)
        np.testing.assert_array_equal(
            value.reshape(16, 4).numpy(), decode_hf(SAMPLES["q_conv1d"])
        )


@pytest.mark.parametrize("head", ["h0", "h63"])
def test_kv_b_is_rebuilt_from_k_b_and_v_b(meta, head):
    k_sample, v_sample = SAMPLES[f"k_b_{head}"], SAMPLES[f"v_b_{head}"]
    k_packed, k_type = gguf_packed(k_sample)
    v_packed, v_type = gguf_packed(v_sample)
    # one head, 512 lora rows, one Q8_0 block of 32 nope columns; and 4 v rows
    k_packed = k_packed.reshape(1, 512, -1)
    v_packed = v_packed.reshape(1, 4, -1)
    out = _stream(
        meta,
        [
            ("blk.3.attn_k_b.weight", k_packed, k_type),
            ("blk.3.attn_v_b.weight", v_packed, v_type),
        ],
    )
    assert [n for n, _ in out] == [
        "model.language_model.layers.3.self_attn.kv_b_proj.weight"
    ]
    kv_b = out[0][1]
    assert kv_b.dtype == torch.bfloat16 and tuple(kv_b.shape) == (36, 512)
    k_hf, v_hf = decode_hf(k_sample), decode_hf(v_sample)
    assert rel_err(kv_b[:32].float().numpy(), k_hf) < 1e-2
    assert rel_err(kv_b[32:].float().numpy(), v_hf) < 1e-2
    # k_b is stored transposed: the untransposed reading does not match
    k_wrong = decode_gguf(k_sample).reshape(512, 32)[:32]
    assert rel_err(k_wrong, k_hf[:, :32]) > 0.5


def test_patch_embedding_is_stacked_over_time(meta):
    parts = []
    for key in ("patch_embd_t0", "patch_embd_t1"):
        sample = SAMPLES[key]
        packed, qtype = gguf_packed(sample)
        parts.append((sample["gguf"]["tensor"], packed.reshape(1, 3, 14, 14), qtype))
    out = _stream(meta, parts)
    assert [n for n, _ in out] == ["model.visual.patch_embed.proj.weight"]
    weight = out[0][1]
    assert tuple(weight.shape) == (1, 3, 2, 14, 14)
    np.testing.assert_array_equal(
        weight[:, :, 0].reshape(-1, 14).numpy(), decode_hf(SAMPLES["patch_embd_t0"])
    )
    np.testing.assert_array_equal(
        weight[:, :, 1].reshape(-1, 14).numpy(), decode_hf(SAMPLES["patch_embd_t1"])
    )


EXPERT_SAMPLES = {
    "exp_down_0": 0.99,
    "exp_down_137": 0.99,
    "exp_gate_287": 0.97,
    "exp_up_42": 0.97,
    "mtp_exp_down_3": 0.99,
}


@pytest.mark.parametrize("key", sorted(EXPERT_SAMPLES))
def test_stacked_expert_rows_are_the_hf_experts(meta, key):
    """Row ``e * out + r`` of a stacked GGUF expert tensor is row ``r`` of
    HF expert ``e`` (the per-expert split relies on this order)."""
    sample = SAMPLES[key]
    target = _check_name(meta, key)
    assert target.conversion is Conversion.EXPERTS
    assert cosine(decode_gguf(sample), decode_hf(sample)) > EXPERT_SAMPLES[key]


def test_expert_rows_do_not_match_other_experts():
    gguf_137 = decode_gguf(SAMPLES["exp_down_137"])
    hf_0 = decode_hf(SAMPLES["exp_down_0"])
    assert abs(cosine(gguf_137, hf_0)) < 0.2


# ------------------------------------------------------------------ synthetic


def _q8_0(values: torch.Tensor) -> torch.Tensor:
    packed = gguf.quants.quantize(values.float().numpy(), T.Q8_0)
    return torch.from_numpy(packed)


def _deq(packed: torch.Tensor, qtype=T.Q8_0) -> torch.Tensor:
    return torch.from_numpy(gguf.quants.dequantize(packed.numpy(), qtype))


def test_rebuild_kv_b_inverts_llama_cpp_split():
    heads, lora, nope, v_dim = 3, 64, 32, 64
    kv_b = torch.randn(heads * (nope + v_dim), lora)
    # convert_hf_to_gguf: view(H, nope + v, lora), split, k transposed
    k, v = kv_b.view(heads, nope + v_dim, lora).split([nope, v_dim], dim=1)
    k_b, v_b = k.transpose(1, 2).contiguous(), v.contiguous()
    assert torch.equal(rebuild_kv_b(k_b, v_b), kv_b)


def test_kv_b_from_q8_0_dequantizes_k_b_along_its_own_rows(meta):
    heads, lora, nope, v_dim = 2, 64, 32, 64
    k_b = torch.randn(heads, lora, nope)
    v_b = torch.randn(heads, v_dim, lora)
    k_packed = _q8_0(k_b.reshape(-1, nope)).reshape(heads, lora, -1)
    v_packed = _q8_0(v_b.reshape(-1, lora)).reshape(heads, v_dim, -1)
    out = _stream(
        meta,
        [
            ("blk.7.attn_v_b.weight", v_packed, T.Q8_0),
            ("blk.7.attn_k_b.weight", k_packed, T.Q8_0),
        ],
    )
    ((name, kv_b),) = out
    assert name.endswith("layers.7.self_attn.kv_b_proj.weight")
    expected = rebuild_kv_b(
        _deq(k_packed.reshape(-1, k_packed.shape[-1])).reshape(heads, lora, nope),
        _deq(v_packed.reshape(-1, v_packed.shape[-1])).reshape(heads, v_dim, lora),
    ).to(torch.bfloat16)
    assert torch.equal(kv_b, expected)


def test_a_k_b_without_its_v_b_is_an_error(meta):
    k_packed = _q8_0(torch.randn(2 * 64, 32)).reshape(2, 64, -1)
    types = {"blk.7.attn_k_b.weight": T.Q8_0, "blk.7.attn_v_b.weight": T.Q8_0}
    plan = build_load_plan(types, meta)
    raw = [
        (weight_type_name(plan.name_map["blk.7.attn_k_b.weight"]), torch.tensor(8)),
        (plan.name_map["blk.7.attn_k_b.weight"], k_packed),
    ]
    with pytest.raises(RuntimeError, match="kv_b_proj"):
        list(glm5next_weights(raw, plan))


def test_experts_are_split_per_expert_with_their_type(meta):
    experts = torch.arange(4 * 3 * 34, dtype=torch.uint8).reshape(4, 3, 34)
    out = _stream(meta, [("blk.5.ffn_down_exps.weight", experts, T.Q8_0)])
    base = "model.language_model.layers.5.mlp.experts."
    names = [n for n, _ in out]
    assert names == [
        name
        for e in range(4)
        for name in (f"{base}{e}.down_proj.weight_type", f"{base}{e}.down_proj.weight")
    ]
    for e in range(4):
        assert int(out[2 * e][1]) == int(T.Q8_0)
        assert torch.equal(out[2 * e + 1][1], experts[e])


def test_gate_and_up_experts_keep_their_own_projection(meta):
    experts = torch.zeros(2, 3, 110, dtype=torch.uint8)
    out = _stream(
        meta,
        [
            ("blk.5.ffn_gate_exps.weight", experts, T.IQ3_S),
            ("blk.5.ffn_up_exps.weight", experts, T.IQ3_S),
        ],
    )
    names = {n for n, _ in out}
    base = "model.language_model.layers.5.mlp.experts."
    assert names == {
        f"{base}{e}.{p}.{s}"
        for e in range(2)
        for p in ("gate_proj", "up_proj")
        for s in ("weight", "weight_type")
    }


def test_packed_linears_keep_their_type_companion(meta):
    q_b = torch.zeros(4, 34, dtype=torch.uint8)
    out = _stream(meta, [("blk.3.attn_q_b.weight", q_b, T.Q8_0)])
    base = "model.language_model.layers.3.self_attn.q_b_proj."
    assert [n for n, _ in out] == [base + "weight_type", base + "weight"]


def test_hc_fn_from_q8_0_arrives_as_float32_without_type(meta):
    values = torch.randn(24, 64)
    packed = _q8_0(values)
    out = _stream(meta, [("blk.9.hc_attn_fn.weight", packed, T.Q8_0)])
    ((name, tensor),) = out
    assert name == "model.language_model.layers.9.hc_attn_fn"
    assert tensor.dtype == torch.float32
    assert torch.equal(tensor, _deq(packed))


def test_dense_tensors_pass_through_for_dequant_targets(meta):
    """A dense GGUF (e.g. a BF16 quant) needs no dequantization."""
    wk = torch.randn(128, 64, dtype=torch.bfloat16)
    out = _stream(meta, [("blk.3.indexer.attn_k.weight", wk, T.BF16)])
    ((name, tensor),) = out
    assert name.endswith("layers.3.self_attn.indexer.wk.weight")
    assert torch.equal(tensor, wk)


def test_type_companion_without_tensor_is_an_error(meta):
    plan = build_load_plan({"blk.3.attn_q_b.weight": T.Q8_0}, meta)
    raw = [(weight_type_name(plan.name_map["blk.3.attn_q_b.weight"]), torch.tensor(8))]
    with pytest.raises(RuntimeError, match="weight_type"):
        list(glm5next_weights(raw, plan))


def test_merge_patch_embed_stacks_time_in_dim_2():
    t0, t1 = torch.randn(2, 3, 4, 4), torch.randn(2, 3, 4, 4)
    merged = merge_patch_embed(t0, t1)
    assert torch.equal(merged[:, :, 0], t0) and torch.equal(merged[:, :, 1], t1)


def _placeholder_stream(plan, gguf_tensors):
    raw = []
    for name, target in plan.targets.items():
        qtype, shape = gguf_tensors[name]
        stream = plan.name_map[name]
        if qtype not in DENSE:
            raw.append((weight_type_name(stream), torch.tensor(int(qtype))))
            block, size = gguf.GGML_QUANT_SIZES[qtype]
            if target.conversion is Conversion.EXPERTS:
                data = torch.zeros(2, 1, size, dtype=torch.uint8)
            elif target.conversion in (Conversion.KV_B_K, Conversion.KV_B_V):
                data = torch.zeros(1, block, size, dtype=torch.uint8)
            else:
                data = torch.zeros(1, size, dtype=torch.uint8)
        elif target.conversion in (
            Conversion.PATCH_EMBED_T0,
            Conversion.PATCH_EMBED_T1,
        ):
            data = torch.zeros(1, 3, 2, 2)
        else:
            data = torch.zeros((1,) * len(shape))
        raw.append((stream, data))
    return raw


def test_full_stream_names_and_dtypes(meta):
    """Every tensor of the real files through the stream (tiny placeholders),
    the main model's plan and the MTP draft's: final names are HF checkpoint
    names (experts per expert); dense targets carry no type companion."""
    from .glm5next_fixtures import hf_shapes

    gguf_tensors = backbone_and_mmproj()
    types = {n: t for n, (t, _) in gguf_tensors.items()}
    hf = hf_shapes()
    allowed = set(hf) | {weight_type_name(n) for n in hf if "weight" in n}
    seen = set()
    for plan in (
        build_load_plan(types, meta),
        build_load_plan(types, meta, nextn_only=True),
    ):
        raw = _placeholder_stream(plan, gguf_tensors)
        for name, tensor in glm5next_weights(raw, plan):
            generic = name
            if ".mlp.experts." in name:
                expert = name.split(".mlp.experts.")[1].split(".")[0]
                generic = name.replace(f".mlp.experts.{expert}.", ".mlp.experts.{e}.")
            assert generic in allowed, name
            seen.add(generic)
            if name.endswith("weight_type"):
                assert _is_packed(generic), name
            else:
                assert tensor.dtype.is_floating_point or tensor.dtype == torch.uint8
    assert seen >= set(hf)


def _is_packed(name):
    from .test_glm5next_names import _is_unquantized_in_model

    return not _is_unquantized_in_model(name.removesuffix("_type"))


def test_real_gguf_reader_and_iterator_end_to_end(meta, tmp_path):
    """A small file written by gguf-py, read by the plugin's iterator (the
    loader's path), through the adapter stream."""
    from gguf import GGUFWriter

    from vllm_gguf_plugin.weight_utils import gguf_quant_weights_iterator_multi

    rng = np.random.default_rng(0)
    experts = rng.standard_normal((3, 4, 64), dtype=np.float32)
    k_b = rng.standard_normal((2, 64, 32), dtype=np.float32)
    v_b = rng.standard_normal((2, 32, 64), dtype=np.float32)
    conv = rng.standard_normal((16, 1, 4), dtype=np.float32)
    ssm_a = -np.exp(rng.standard_normal(4, dtype=np.float32))
    q8 = {
        "blk.3.ffn_down_exps.weight": experts,
        "blk.3.attn_k_b.weight": k_b,
        "blk.3.attn_v_b.weight": v_b,
        "blk.3.attn_q_b.weight": experts[0],
    }
    path = tmp_path / "glm.gguf"
    writer = GGUFWriter(str(path), "glm5-next")
    for name, values in q8.items():
        packed = gguf.quants.quantize(values, T.Q8_0)
        writer.add_tensor(name, packed, raw_dtype=T.Q8_0)
    writer.add_tensor("blk.0.ssm_conv1d_q.weight", conv)
    writer.add_tensor("blk.0.ssm_a", ssm_a)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    types = {t.name: t.tensor_type for t in gguf.GGUFReader(str(path)).tensors}
    plan = build_load_plan(types, meta)
    stream = gguf_quant_weights_iterator_multi([str(path)], plan.name_map)
    out = dict(glm5next_weights(stream, plan))

    def deq(values):
        packed = gguf.quants.quantize(values, T.Q8_0)
        return gguf.quants.dequantize(packed, T.Q8_0)

    lm = "model.language_model.layers."
    for e in range(3):
        name = f"{lm}3.mlp.experts.{e}.down_proj.weight"
        assert int(out[name.replace("weight", "weight_type")]) == int(T.Q8_0)
        np.testing.assert_array_equal(
            gguf.quants.dequantize(out[name].numpy(), T.Q8_0), deq(experts[e])
        )
    kv_b = out[f"{lm}3.self_attn.kv_b_proj.weight"]
    expected = rebuild_kv_b(torch.from_numpy(deq(k_b)), torch.from_numpy(deq(v_b)))
    assert torch.equal(kv_b, expected.to(torch.bfloat16))
    assert int(out[f"{lm}3.self_attn.q_b_proj.weight_type"]) == int(T.Q8_0)
    np.testing.assert_array_equal(out[f"{lm}0.self_attn.q_conv1d.weight"].numpy(), conv)
    np.testing.assert_allclose(
        out[f"{lm}0.self_attn.A_log"].numpy(), np.log(-ssm_a), rtol=1e-6
    )
