# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""boundary/ll_release.py on CPU: a hop consumer releases FlashInfer's low-latency GEMM at
its start only from the checked FlashInfer floor on; before it, or with a version that
does not parse, it says why and warns once per post."""

import logging

import pytest

from sgl_nvidia_mega.deepseek_v41.boundary import ll_release


@pytest.fixture
def flashinfer_at(monkeypatch):
    flashinfer = pytest.importorskip("flashinfer")
    monkeypatch.setattr(ll_release, "_WARNED", set())

    def at(version):
        monkeypatch.setattr(flashinfer, "__version__", version)

    return at


def test_an_unchecked_flashinfer_keeps_the_end_release(flashinfer_at, caplog):
    """From MIN_FLASHINFER on (releases, post-releases and dev builds after it) the
    GEMM may be released at the start; before it, or with a version that does not
    parse, not, and takes() warns once per post however often it is asked."""
    for version in (ll_release.MIN_FLASHINFER, "0.7.5.post1", "0.8.0.dev3+g1234"):
        flashinfer_at(version)
        assert ll_release.why_not() == "", version
        assert ll_release.takes("hop B"), version
    for version in ("0.7.1", "0.6.9.post2", "not-a-version"):
        flashinfer_at(version)
        assert "unchecked" in ll_release.why_not(), version
    flashinfer_at("0.7.1")
    caplog.set_level(logging.WARNING)
    for _ in range(2):  # asked twice, warned once
        assert not ll_release.takes("hop B")
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1 and "FlashInfer 0.7.1" in warned[0]
    assert "hop B releases" in warned[0]
