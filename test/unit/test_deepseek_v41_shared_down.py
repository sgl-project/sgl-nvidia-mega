# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The shared expert's down_proj on CPU (moe/shared_ll.py): the folded GEMM releases
down_proj's GEMM at its loads only on FlashInfer's cute-dsl MXFP8 GEMM from a release read
for the kernel directory, and says once (not per layer) when it does not. The GPU race
on the installed release is test/kernels/test_deepseek_v41_shared_down_release.py."""

import logging
from types import SimpleNamespace

import pytest

from sgl_nvidia_mega.deepseek_v41.moe import shared_ll


def _mlp(cutedsl: bool = True):
    backend = SimpleNamespace(is_flashinfer_cutedsl=lambda: cutedsl)
    quant_method = SimpleNamespace(mxfp8_dense_backend=backend)
    down = SimpleNamespace(quant_method=quant_method)
    return SimpleNamespace(shared_experts=SimpleNamespace(down_proj=down))


@pytest.fixture
def flashinfer(monkeypatch):
    flashinfer = pytest.importorskip("flashinfer")
    monkeypatch.setattr(shared_ll, "_WARNED", set())
    return flashinfer


@pytest.mark.parametrize("directory", sorted(shared_ll.EARLY_RELEASE_FLASHINFER))
def test_a_release_read_for_the_directory_takes_the_early_release(
    flashinfer, monkeypatch, directory
):
    monkeypatch.setattr(shared_ll.arch, "directory", lambda: directory)
    for version in shared_ll.EARLY_RELEASE_FLASHINFER[directory]:
        monkeypatch.setattr(flashinfer, "__version__", version)
        assert shared_ll.why_not_early_release(_mlp()) == ""


@pytest.mark.parametrize("directory", sorted(shared_ll.EARLY_RELEASE_FLASHINFER))
@pytest.mark.parametrize("version", ["0.7.1", "0.8.0", "0.0.0", "unknown"])
def test_a_release_not_read_is_unchecked(flashinfer, monkeypatch, directory, version):
    monkeypatch.setattr(shared_ll.arch, "directory", lambda: directory)
    monkeypatch.setattr(flashinfer, "__version__", version)
    why = shared_ll.why_not_early_release(_mlp())
    assert "unchecked" in why and version in why


def test_only_the_cute_dsl_gemm_takes_it(flashinfer, monkeypatch):
    monkeypatch.setattr(shared_ll.arch, "directory", lambda: "sm107")
    monkeypatch.setattr(flashinfer, "__version__", "0.7.6.post1")
    assert "cute-dsl" in shared_ll.why_not_early_release(_mlp(cutedsl=False))


def test_the_refusal_is_said_once_not_per_layer(flashinfer, monkeypatch, caplog):
    monkeypatch.setattr(shared_ll.arch, "directory", lambda: "sm107")
    monkeypatch.setattr(flashinfer, "__version__", "0.7.1")
    with caplog.at_level(logging.WARNING, logger=shared_ll.logger.name):
        taken = [shared_ll.takes_early_release(_mlp()) for _ in range(43)]
    assert taken == [False] * 43
    said = [r for r in caplog.records if "shared_fold_early_release off" in r.message]
    assert len(said) == 1 and "0.7.1" in said[0].message
    monkeypatch.setattr(flashinfer, "__version__", "0.7.6.post1")
    assert shared_ll.takes_early_release(_mlp())
