# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Rubin (sm_107) keeps the Rubin line as it was before the slots: the loader runs the Rubin loader there
(``components._register_all_sm107``), the modules the slots changed come from their Rubin-line copies
(``components/rubin_shared``), and ``--enable-nvidia-megakernel`` is refused (GB300 only)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from sgl_nvidia_mega.muse_spark import components

HERE = Path(components.__file__).resolve().parent


def test_the_rubin_loader_reads_the_spec_architecture_table():
    pytest.importorskip("sglang")
    from sgl_nvidia_mega.muse_spark.spec import COMPONENT_ISAS

    assert components.SM107_COMPONENT_ISAS == COMPONENT_ISAS


def test_the_rubin_loader_keeps_the_rubin_set_in_its_order():
    assert components.SM107 <= set(components.SM107_COMPONENTS)
    assert len(set(components.SM107_COMPONENTS)) == len(components.SM107_COMPONENTS)
    assert set(components.SM107_ENTRY) <= set(components.SM107_COMPONENTS)
    assert components.SM107_ARCH_SETS["sm107"][1] == components.SM107_PACKAGE
    assert components.SM107_ARCH_SETS["sm103"][1] == components.SM103_PACKAGE


def test_each_rubin_shared_copy_sits_next_to_the_module_it_replaces():
    assert components.RUBIN_SHARED_DIR == HERE / "rubin_shared"
    for name, rel in components.RUBIN_SHARED.items():
        assert name == f"{components.__name__}.{rel[:-3].replace('/', '.')}"
        assert (HERE / rel).is_file(), rel
        assert (components.RUBIN_SHARED_DIR / rel).is_file(), rel


def _run(code: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MUSE_VR_")}
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )


def test_a_rubin_shared_module_imports_from_its_copy_under_its_own_name():
    # in a fresh process: the finder stays installed for the life of the process
    r = _run(
        """
import importlib
from pathlib import Path
from sgl_nvidia_mega.muse_spark import components as c
c._install_rubin_shared()
c._install_rubin_shared()  # once
assert sum(isinstance(f, c._RubinSharedFinder) for f in __import__("sys").meta_path) == 1
m = importlib.import_module("sgl_nvidia_mega.muse_spark.components.sgl_compat")
assert Path(m.__file__) == c._HERE / "sgl_compat.py", m.__file__
assert Path(m.__spec__.loader.path) == c.RUBIN_SHARED_DIR / "sgl_compat.py", m.__spec__.loader.path
# the Rubin line's alias of the megakernel binding (verify_mk hooked it there)
assert "sglang.srt.megakernels.runtime" in m.MODULE_MOVES
print("ok")
"""
    )
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]


def test_register_all_on_sm107_runs_the_rubin_loader_only():
    pytest.importorskip("sglang")
    r = _run(
        """
import sys
from pathlib import Path
from sgl_nvidia_mega.muse_spark import components as c
c._capability = lambda: (10, 7)
got = c.register_all()
assert list(got) == list(c.SM107_COMPONENTS), list(got)
assert not any(got.values()), got  # no MUSE_VR_* setting: nothing engages
assert "sgl_nvidia_mega.muse_spark.sm103.msfp" not in sys.modules
assert "sgl_nvidia_mega.muse_spark.gate" not in sys.modules
for name, rel in c.RUBIN_SHARED.items():
    m = sys.modules.get(name)
    if m is not None:
        assert Path(m.__spec__.loader.path) == c.RUBIN_SHARED_DIR / rel, name
print("ok")
"""
    )
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]


def test_the_megakernel_flag_is_refused_on_rubin(monkeypatch):
    megakernels = pytest.importorskip("sglang.kernels.plugin_kernels.nvidia.spec")
    monkeypatch.setattr(megakernels, "_REGISTRY", {})
    megakernels.register(
        architecture="MuseSparkForConditionalGeneration",
        path="sgl_nvidia_mega.muse_spark.spec:SPEC",
    )
    archs = ["MuseSparkForConditionalGeneration"]
    spec, why = megakernels.find_spec(architectures=archs, isa="sm_107")
    assert spec is None
    assert why == (
        "sgl_nvidia_mega.muse_spark.spec:SPEC supports ['sm_103'], not sm_107"
    )
    spec, why = megakernels.find_spec(architectures=archs, isa="sm_103")
    assert spec is not None and why == ""
