# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The K3.1 DFlash2 draft spec on the DFlash2 drafts plugin.SPECS maps to it: SGLang's
requirement check at draft load accepts a draft as wide as the chain (K3.1's) and
refuses another width, naming config.hidden_size, so that draft keeps its own forward."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sgl_nvidia_mega import plugin
from sgl_nvidia_mega.common.host import host_module
from sgl_nvidia_mega.kimi_k31.draft import serving
from sgl_nvidia_mega.kimi_k31.sm103.draft import kernels

sglang_runtime = host_module()

SPEC_PATH = "sgl_nvidia_mega.kimi_k31.draft.serving:SPEC"
# architectures and hidden_size in config.json of RadixArk/Kimi-K3.1-Dflash2-Preview
# (ea257b38a8ee), RadixArk/Kimi-K3.1-Dflash2-Preview-v2 (b5459bb8e22f, the E2E tests'
# draft) and RadixArk/Muse-Spark-Open-DFlash2 (46c90f412549)
K3_1_DRAFTS = [
    {"architectures": ["DFlash2DraftModel"], "hidden_size": 7168},
    {"architectures": ["DFlash2DominoDraftModel"], "hidden_size": 7168},
]
MUSE_SPARK_DRAFT = {"architectures": ["DFlash2DraftModel"], "hidden_size": 8192}


def _reasons(config: dict) -> list[str]:
    """SGLang's requirement check of the draft spec at load, on 16 ranks with full
    decode graphs, reading the config as SGLang does (an attribute per field)."""
    graphs = SimpleNamespace(decode=SimpleNamespace(backend="full"))
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(
                sglang_runtime,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=16),
            )
        )
        stack.enter_context(
            patch.object(
                sglang_runtime,
                "get_exec",
                return_value=SimpleNamespace(
                    graph=SimpleNamespace(cuda_graph_config=graphs)
                ),
            )
        )
        if hasattr(sglang_runtime, "ForwardBinding"):
            from sgl_nvidia_mega.binding import BINDING

            return BINDING.requirement_reasons(
                spec=serving.SPEC, hf_config=SimpleNamespace(**config)
            )
        return sglang_runtime._requirement_reasons(
            spec=serving.SPEC, hf_config=SimpleNamespace(**config)
        )


def test_both_dflash2_architectures_map_to_the_draft_spec():
    rows = dict(plugin.SPECS)
    assert rows["DFlash2DraftModel"] == SPEC_PATH
    assert rows["DFlash2DominoDraftModel"] == SPEC_PATH


def test_the_spec_pins_the_chain_width():
    assert serving.HIDDEN == kernels.HIDDEN
    assert dict(serving.SPEC.requires.hf_config) == {"hidden_size": kernels.HIDDEN}


@pytest.mark.parametrize("config", K3_1_DRAFTS)
def test_the_k3_1_drafts_are_accepted(config):
    assert _reasons(config) == []


@pytest.mark.parametrize("config", [MUSE_SPARK_DRAFT, {"hidden_size": 6144}, {}])
def test_another_width_is_refused(config):
    got = config.get("hidden_size")
    assert _reasons(config) == [f"config.hidden_size {got!r} is not 7168"]
