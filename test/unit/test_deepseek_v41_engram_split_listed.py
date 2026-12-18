# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot engram_split_wkv in the startup summary, on CPU: listed only where the start
took it (Rubin, attention TP8) and the prefetch built on it, never where a prefetch
built on the bitwise column quarters without it (GB300, or attention TP4)."""

from types import SimpleNamespace

import pytest

from sgl_nvidia_mega.deepseek_v41 import arch, engram, runtime
from sgl_nvidia_mega.deepseek_v41.engram import prefetch


def _listed(monkeypatch, directory, heads):
    monkeypatch.setattr(arch, "directory", lambda: directory)
    monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())
    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    asked = {}

    def build(model, ctx, group, **kwargs):
        asked.update(kwargs)
        # the quarters built (bitwise, or within tolerance with the slot)
        return SimpleNamespace(whole=False, exchange=None, tail=None), ""

    monkeypatch.setattr(prefetch, "build", build)
    attn = SimpleNamespace(n_local_heads=heads)
    model = SimpleNamespace(
        model=SimpleNamespace(
            start_layer=0, layers=[SimpleNamespace(self_attn=attn)], engram_hasher=None
        )
    )
    bound = {
        "engram": engram.build(model, None, None),
        "attention": {},
        "embedding": None,
        "moe": SimpleNamespace(),
    }
    listed = runtime.built_slots({}, bound, SimpleNamespace(routed=False))
    return asked["split_wkv"], listed["engram_split_wkv"]


@pytest.mark.parametrize(
    "directory, heads, taken",
    [
        ("sm103", 8, False),
        ("sm103", 16, False),
        ("sm107", 16, False),
        ("sm107", 8, True),
    ],
)
def test_listed_only_where_the_start_took_it(monkeypatch, directory, heads, taken):
    assert _listed(monkeypatch, directory, heads) == (taken, taken)


def test_no_prefetch_lists_nothing():
    bound = {
        "engram": engram.Bound(None, "off"),
        "attention": {},
        "embedding": None,
        "moe": SimpleNamespace(),
    }
    listed = runtime.built_slots({}, bound, SimpleNamespace(routed=False))
    assert listed["engram_split_wkv"] is False
