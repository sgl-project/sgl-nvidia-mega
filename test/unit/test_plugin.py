# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The plugin entry point on CPU: it registers each spec with SGLang's megakernels
registry and no hook on SGLang's code, except the parity test's own."""

import pytest

try:
    from sglang.kernels.plugin_kernels.nvidia import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.megakernels import spec as registry

from sgl_nvidia_mega import plugin


@pytest.fixture
def hooks(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    monkeypatch.setattr(registry, "_REGISTRY", {})
    seen = []
    monkeypatch.setattr(
        HookRegistry, "register", lambda target, hook, kind: seen.append(target)
    )
    return seen


@pytest.mark.parametrize("capability", [None, (10, 3)])
def test_register_registers_every_spec_and_no_hook(hooks, monkeypatch, capability):
    # On GB300 too: Muse Spark's hooks register only with the flag (its spec's
    # register_hooks), and nothing of SGLang's is replaced at plugin load.
    from sgl_nvidia_mega.muse_spark import components
    from sgl_nvidia_mega.muse_spark.components import sgl_compat, sgl_shims
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    monkeypatch.delenv(plugin.PARITY_SORT_ENV, raising=False)
    monkeypatch.setattr(components, "_capability", lambda: capability)
    monkeypatch.setattr(components, "_registered", None)
    monkeypatch.setattr(msfp, "_registered", None)
    for module, name in ((sgl_compat, "install_aliases"), (sgl_shims, "install")):
        monkeypatch.setattr(module, name, lambda: pytest.fail(f"{name} ran"))
    plugin.register()
    assert registry._REGISTRY == dict(plugin.SPECS)
    assert hooks == []
    # Every registered path resolves to the spec SGLang checks.
    for architecture, _ in plugin.SPECS:
        spec, why = registry.find_spec(architectures=[architecture], isa="sm_103")
        assert spec is not None, (architecture, why)


def test_the_parity_sort_hook_registers_only_for_its_test(hooks, monkeypatch):
    monkeypatch.setenv(plugin.PARITY_SORT_ENV, "1")
    plugin.register()
    assert hooks == [target for target, _, _ in plugin.TEST_HOOKS]


def test_the_entry_point_is_the_one_sglang_checks():
    import tomllib
    from pathlib import Path

    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    entry_points = project["project"]["entry-points"]["sglang.srt.plugins"]
    assert entry_points == {registry.ENTRY_POINT: "sgl_nvidia_mega.plugin:register"}
