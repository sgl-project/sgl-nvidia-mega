# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Muse Spark's GB300 serving plugins (muse_spark/msfp): every name MUSE_VR_MSFP accepts has its package, and the
plugins register only on the GB300 set's architecture; anywhere else each named plugin is refused with the reason and
nothing is imported or hooked."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from sgl_nvidia_mega.muse_spark import components, msfp
from sgl_nvidia_mega.muse_spark.components import bed

MSFP = Path(msfp.__file__).resolve().parent


def test_every_entry_has_its_package():
    for name, (module, entry) in msfp.ENTRIES.items():
        path = MSFP.joinpath(*module.split("."))
        assert (path / "__init__.py").is_file() or path.with_suffix(".py").is_file(), (
            name
        )
        assert entry == "register", name
    assert set(msfp.ALIASES) <= set(msfp.ENTRIES)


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


def test_unset_registers_nothing(fresh, monkeypatch):
    monkeypatch.delenv(msfp.SWITCH, raising=False)
    assert msfp.register_all() == {}
    assert fresh == []


@pytest.mark.parametrize("capability", [(10, 0), (9, 0), None])
def test_other_architectures_stay_stock(fresh, monkeypatch, capability):
    monkeypatch.setenv(msfp.SWITCH, "agx, dswa,host2")
    monkeypatch.setattr(components, "_capability", lambda: capability)
    before = set(sys.modules)
    assert msfp.register_all() == {"agx": False, "dswa": False, "host2": False}
    assert [r[:2] for r in fresh] == [
        ("msfp:agx", False),
        ("msfp:dswa", False),
        ("msfp:host2", False),
    ]
    assert all("sm_103" in r[2] for r in fresh)
    assert not {
        m for m in set(sys.modules) - before if m.startswith(msfp.__name__ + ".")
    }
    assert msfp.register_all() is msfp.register_all()  # once per process
