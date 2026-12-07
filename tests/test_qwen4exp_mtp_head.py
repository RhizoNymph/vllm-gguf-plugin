# SPDX-License-Identifier: Apache-2.0
"""Standalone qwen4exp MTP head GGUFs (unsloth ``MTP/mtp-<model>-shared-*.gguf``).

A ``shared`` head holds only ``blk.<trunk>.*`` and sets
``qwen4exp.nextn_shared_target_tensors``: its token embedding comes from the
target GGUF and its LM head is shared after loading. It carries no PLE
metadata (the draft runs without PLE).
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_gguf_plugin import loader as loader_module
from vllm_gguf_plugin.gguf_files import GGUFModelFiles
from vllm_gguf_plugin.weights_adapter import Qwen4ExpMtpGGUFAdapter
from vllm_gguf_plugin.weights_adapter.base import BaseGGUFWeightsAdapter
from vllm_gguf_plugin.weights_adapter.qwen4_exp import (
    Qwen4ExpGGUFMetadata,
    qwen4exp_mtp_name_map,
    validate_qwen4exp_config,
)

from .test_qwen4_moe_mtp_adapter import TENSORS, _json, _mtp_hf_config

pytestmark = [pytest.mark.cpu]

FIXTURES = Path(__file__).parent / "fixtures" / "qwen4_moe"
FILES = GGUFModelFiles(backbone=("/head.gguf",))


def _head_kv(shared: bool) -> dict:
    """The fixture's metadata as a standalone head writes it: no PLE keys."""
    kv = {k: v for k, v in _json("ud_q4_k_xl.metadata.json").items() if ".ple." not in k}
    kv.pop("qwen4exp.embedding_length_per_layer_input", None)
    if shared:
        kv["qwen4exp.nextn_shared_target_tensors"] = True
    return kv


def _adapter(kv: dict) -> Qwen4ExpMtpGGUFAdapter:
    adapter = Qwen4ExpMtpGGUFAdapter()
    adapter.metadata = Qwen4ExpGGUFMetadata.from_kv(kv)
    return adapter


def test_only_a_head_marked_shared_borrows_target_tensors():
    assert _adapter(_head_kv(shared=True)).shares_target_tensors(FILES)
    assert not _adapter(_head_kv(shared=False)).shares_target_tensors(FILES)
    assert not BaseGGUFWeightsAdapter.shares_target_tensors(object(), FILES)


def test_a_shared_head_validates_without_ple_metadata():
    text = _mtp_hf_config().get_text_config()
    meta = Qwen4ExpGGUFMetadata.from_kv(_head_kv(shared=True))
    with pytest.raises(ValueError, match="ple"):
        validate_qwen4exp_config(meta, text)
    validate_qwen4exp_config(meta, text, check_ple=False)
    hf = _adapter(_head_kv(shared=True)).patch_hf_config(FILES, _mtp_hf_config())
    assert hf.architectures == ["Qwen4ExpMTP"]


def test_a_non_shared_head_still_checks_ple():
    with pytest.raises(ValueError, match="ple"):
        _adapter(_head_kv(shared=False)).patch_hf_config(FILES, _mtp_hf_config())


def test_head_plus_target_names_map_the_block_and_the_target_embedding():
    head = [n for n in TENSORS if n.startswith("blk.40.")]
    target = [n for n in TENSORS if not n.startswith("blk.40.")]
    assert "token_embd.weight" in target and "output.weight" in target
    name_map = qwen4exp_mtp_name_map(
        head + target, Qwen4ExpGGUFMetadata.from_kv(_head_kv(shared=True))
    )
    assert set(name_map) == set(head) | {"token_embd.weight"}


class _RecordingAdapter(BaseGGUFWeightsAdapter):
    @classmethod
    def matches(cls, config):
        return False

    def __init__(self, shares: bool):
        self.shares = shares
        self.files = None

    def shares_target_tensors(self, files):
        return self.shares

    def patch_hf_config(self, files, hf_config):
        return hf_config

    def build_name_map(self, files, model_config):
        self.files = files
        return {}

    def get_linear_layouts(self, files, model_config, name_map):
        return {}

    def get_moe_expert_specs(self, files, model_config, name_map):
        return {}


def _loader(monkeypatch, adapter):
    files = {
        "draft": GGUFModelFiles(backbone=("/m/head.gguf",), mm_proj="/m/mmproj.gguf"),
        "target": GGUFModelFiles(backbone=("/m/t-00001-of-00002.gguf", "/m/t-00002-of-00002.gguf")),
    }
    monkeypatch.setattr(loader_module, "get_weights_adapter", lambda hf_config: adapter)
    monkeypatch.setattr(loader_module, "get_gguf_tensor_names", lambda paths: set())
    monkeypatch.setattr(loader_module, "_get_unquantized_modules", lambda f, m: ())
    loader = object.__new__(loader_module.GGUFModelLoader)
    loader._prepare_model_files = lambda cfg: files[cfg.name]
    text = SimpleNamespace(update=lambda d: None)
    cfg = lambda name: SimpleNamespace(name=name, hf_config=SimpleNamespace(get_text_config=lambda: text))
    return loader, cfg("draft"), cfg("target")


def test_loader_appends_the_target_shards_for_a_shared_head(monkeypatch):
    adapter = _RecordingAdapter(shares=True)
    loader, draft, target = _loader(monkeypatch, adapter)
    _, plan = loader._prepare_adapter(draft, target_model_config=target)
    assert plan.files.backbone == (
        "/m/head.gguf", "/m/t-00001-of-00002.gguf", "/m/t-00002-of-00002.gguf"
    )
    assert plan.files.mm_proj == "/m/mmproj.gguf"
    assert adapter.files == plan.files


def test_a_shared_head_without_its_target_is_an_error(monkeypatch):
    loader, draft, _ = _loader(monkeypatch, _RecordingAdapter(shares=True))
    with pytest.raises(ValueError, match="shares tensors"):
        loader._prepare_adapter(draft)
    with pytest.raises(ValueError, match="shares tensors"):
        loader._prepare_adapter(draft, target_model_config=draft)


def test_other_models_keep_their_own_files(monkeypatch):
    adapter = _RecordingAdapter(shares=False)
    loader, draft, target = _loader(monkeypatch, adapter)
    _, plan = loader._prepare_adapter(draft, target_model_config=target)
    assert plan.files.backbone == ("/m/head.gguf",)
