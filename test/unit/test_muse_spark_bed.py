# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""bed.file_sha256 reads ``flashinfer/...`` pins next to the installed ``flashinfer`` package and every other pin
under the directory that holds ``sglang``; the two differ with an editable SGLang install."""

from __future__ import annotations

import hashlib
import importlib.util
import types

from sgl_nvidia_mega.muse_spark.components import bed


def _install(monkeypatch, tmp_path):
    roots = {"sglang": tmp_path / "checkout", "flashinfer": tmp_path / "site-packages"}
    files = {
        "checkout/sglang/srt/models/muse_spark.py": b"sglang source",
        "checkout/flashinfer/decode.py": b"stale copy next to the checkout",
        "site-packages/flashinfer/decode.py": b"installed flashinfer source",
    }
    for rel, data in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    specs = {
        name: types.SimpleNamespace(submodule_search_locations=[str(root / name)])
        for name, root in roots.items()
    }
    monkeypatch.setattr(importlib.util, "find_spec", specs.get)


def test_flashinfer_pin_reads_the_installed_flashinfer(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    assert bed.package_root("flashinfer") == (tmp_path / "site-packages").resolve()
    assert (
        bed.file_sha256("flashinfer/decode.py")
        == hashlib.sha256(b"installed flashinfer source").hexdigest()
    )


def test_sglang_pin_reads_under_the_sglang_root(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    assert bed.sglang_root() == (tmp_path / "checkout").resolve()
    assert (
        bed.file_sha256("sglang/srt/models/muse_spark.py")
        == hashlib.sha256(b"sglang source").hexdigest()
    )


def test_missing_package_or_file_gives_none(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    assert bed.file_sha256("sglang/srt/models/absent.py") is None
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert bed.file_sha256("flashinfer/decode.py") is None
