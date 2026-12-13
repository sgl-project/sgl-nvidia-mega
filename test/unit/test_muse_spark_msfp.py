# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Muse Spark's GB300 serving plugins (muse_spark/sm103/msfp): every entry has its package and is a slot, and the plugins
register only on the GB300 set's architecture; anywhere else nothing is imported or hooked. The slot plugins read no
switch of their own: only the variables of SGLang, PyTorch and FlashInfer listed below."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from sgl_nvidia_mega.muse_spark import components
from sgl_nvidia_mega.muse_spark.components import bed
from sgl_nvidia_mega.muse_spark.sm103 import msfp

MSFP = Path(msfp.__file__).resolve().parent


def test_every_entry_has_its_package():
    for name, (module, entry) in msfp.ENTRIES.items():
        path = MSFP.joinpath(*module.split("."))
        assert (path / "__init__.py").is_file() or path.with_suffix(".py").is_file(), (
            name
        )
        assert entry == "register", name
    assert set(msfp.ENTRIES) == set(msfp.ORDER) == msfp.SLOT_PLUGINS


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(msfp, "_registered", None)
    reports = []
    monkeypatch.setattr(
        bed,
        "report",
        lambda name, engaged, reason="": reports.append((name, engaged, reason)),
    )
    return reports


@pytest.mark.parametrize("capability", [(10, 0), (9, 0), None])
def test_other_architectures_stay_stock(fresh, monkeypatch, capability):
    monkeypatch.setattr(components, "_capability", lambda: capability)
    before = set(sys.modules)
    assert msfp.register_all() == {}
    assert fresh == []
    assert not msfp.arch_ok()
    assert not {
        m for m in set(sys.modules) - before if m.startswith(msfp.__name__ + ".")
    }
    assert msfp.register_all() is msfp.register_all()  # once per process


# The variables a slot plugin may read: SGLang's, PyTorch's and FlashInfer's (each plugin checks or logs them; none is
# a switch of this package).
_ALLOWED_ENV = {
    "FLASHINFER_TOPK_ALGO",
    "SGLANG_OPT_DFLASH_FUSED_CANDIDATE_AG",
    "SGLANG_OPT_DFLASH_SPARSE_VERIFY",
    "SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW",
    "SGLANG_SANITIZE_NAN_LOGITS",
    "TORCH_EXTENSIONS_DIR",
}
_ENV_READ = re.compile(
    r"""(?:environ\.get|environ\.setdefault|getenv|environ\[|_env_on)\(?\s*["']([A-Za-z0-9_]+)["']"""
)


def test_the_slot_plugins_read_no_switch_of_their_own():
    read = {}
    for path in sorted(MSFP.rglob("*")):
        rel = path.relative_to(MSFP)
        if path.suffix not in (".py", ".cuh") or rel.as_posix() == "__init__.py":
            continue
        for name in _ENV_READ.findall(path.read_text()):
            if name not in _ALLOWED_ENV:
                read.setdefault(name, []).append(rel.as_posix())
    assert read == {}
