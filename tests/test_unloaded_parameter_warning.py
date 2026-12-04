# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GGUF loader names every parameter the checkpoint did not fill."""

from unittest import mock

import torch.nn as nn

from vllm_gguf_plugin import loader


def _model() -> nn.Module:
    return nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2, bias=False))


def test_warns_with_every_unloaded_parameter():
    with mock.patch.object(loader.logger, "warning") as warning:
        loader._warn_unloaded_parameters(_model(), {"0.weight"})
    warning.assert_called_once()
    _, count, names = warning.call_args.args
    assert count == 2
    assert names == ["0.bias", "1.weight"]


def test_silent_when_everything_loaded():
    with mock.patch.object(loader.logger, "warning") as warning:
        loader._warn_unloaded_parameters(_model(), {"0.weight", "0.bias", "1.weight"})
    warning.assert_not_called()


def test_silent_when_the_model_does_not_report_loaded_names():
    with mock.patch.object(loader.logger, "warning") as warning:
        loader._warn_unloaded_parameters(_model(), None)
    warning.assert_not_called()
