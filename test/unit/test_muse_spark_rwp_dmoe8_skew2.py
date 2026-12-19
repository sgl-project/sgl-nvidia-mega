# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU contracts for the replica-window placement (``sm103/verify_mk/rwp``) and the two slots on its windows,
dmoe8 (BF16 layers 0 / 61) and skew2 (the windows without verify_mk): their class-level hooks pass through for every
module they did not install on, and they reach each other through rwp's public entries, not by rebinding each other's
functions."""

from __future__ import annotations

import importlib
import types

import pytest
import torch

RWP = "sgl_nvidia_mega.muse_spark.sm103.verify_mk.rwp"
DMOE8 = "sgl_nvidia_mega.muse_spark.sm103.msfp.dmoe8.dmoe8_plugin"
SKEW2 = "sgl_nvidia_mega.muse_spark.sm103.msfp.skew2.skew2_plugin"


@pytest.fixture
def rwp(monkeypatch):
    """rwp with its install state, windows, wrappers and listeners reset around each test."""
    mod = importlib.import_module(RWP)
    monkeypatch.setattr(mod, "STATE", types.SimpleNamespace(**vars(mod.STATE)))
    for name in (
        "_WINDOWS",
        "_ROUTED",
    ):
        monkeypatch.setattr(mod, name, {})
    for name in ("_PLACE_WRAPPERS", "_INSTALL_LISTENERS", "_ARM_LISTENERS"):
        monkeypatch.setattr(mod, name, [])
    monkeypatch.setattr(mod, "place_", mod.place_kernel)
    return mod


@pytest.fixture
def hooks(monkeypatch):
    """The HookRegistry registrations a ``register`` makes."""
    from sglang.srt.plugins.hook_registry import HookRegistry

    seen = []
    monkeypatch.setattr(
        HookRegistry,
        "register",
        classmethod(
            lambda cls, target, hook, hook_type=None, **kw: seen.append(
                (target, hook, hook_type)
            )
        ),
    )
    return seen


class Mode:
    def __init__(self, verify):
        self.verify = verify

    def is_target_verify(self):
        return self.verify


def batch(verify=True):
    return types.SimpleNamespace(forward_mode=Mode(verify))


def routed(packed):
    return ("logits", "scores", "ids", packed)


# ---- rwp ----
def test_rwp_register(rwp, hooks, monkeypatch):
    from sglang.srt.plugins.hook_registry import HookType

    monkeypatch.setattr(rwp, "HOOK_REFUSAL", rwp.HOOK_REFUSAL)
    assert rwp.HOOK_REFUSAL
    rwp.register()
    assert hooks == [
        (
            "sglang.srt.models.muse_spark.MuseSpark1xMoE.route",
            rwp._route_around,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.muse_spark.muse_spark_fp4_moe.MuseSpark1xFp4Experts.prepare_input",
            rwp._prepare_input_around,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.muse_spark.muse_spark_fp4_moe.MuseSpark1xFp4Experts.forward",
            rwp._forward_around,
            HookType.AROUND,
        ),
    ]
    assert rwp.HOOK_REFUSAL == ""


def test_rwp_route_places_only_its_layers_of_an_armed_forward(rwp, monkeypatch):
    placed = []
    monkeypatch.setattr(rwp, "place_", lambda *a: placed.append(a))
    moe, other = object(), object()
    rwp._ROUTED[id(moe)] = 7
    rwp.STATE.rank, rwp.STATE.mode, rwp.STATE.with_census = 3, "mode", True
    rwp.STATE.census = {7: "census 7"}
    packed = torch.zeros(2, 8, dtype=torch.int32)
    original = lambda self, *a, **k: routed(packed)  # noqa: E731
    rwp.STATE.on = False
    assert rwp._route_around(original, moe, "h", "r", use_split2=False) == routed(
        packed
    )
    assert placed == []
    rwp.STATE.on = True
    rwp._route_around(original, other, "h", "r", use_split2=False)
    assert placed == []  # not a layer rwp installed on (layers 0 / 61, another model)
    out = rwp._route_around(original, moe, "h", "r", use_split2=False)
    assert out == routed(packed) and placed == [(packed, 3, "mode", "census 7", True)]
    placed.clear()
    rwp._route_around(
        lambda self, *a, **k: routed(None), moe, "h", "r", use_split2=False
    )
    assert placed == []


def test_rwp_place_runs_the_wrappers_outermost_last(rwp, monkeypatch):
    order = []
    monkeypatch.setattr(rwp, "place_", lambda *a: order.append("inner") or "placed")

    def first(inner, *a):
        order.append("first")
        return inner(*a)

    def second(inner, *a):
        order.append("second")
        return inner(*a)

    rwp.wrap_place(first)
    rwp.wrap_place(second)
    rwp.wrap_place(first)  # again: no second copy
    assert rwp.place("packed", 0, "mode", "census", True) == "placed"
    assert order == ["second", "first", "inner"]


def test_rwp_place_kernel_is_never_wrapped(rwp):
    rwp.wrap_place(lambda inner, *a: None)
    assert rwp.place_kernel.__name__ == "place_kernel"
    assert (
        rwp.place_ is rwp.place_kernel
    )  # m9 may still assign its wrapper to place_, never to place_kernel


def test_rwp_experts_hooks_take_only_their_windows_of_an_armed_forward(
    rwp, monkeypatch
):
    calls = []
    monkeypatch.setattr(
        rwp,
        "_window_input",
        lambda ex, win, *a, **k: calls.append(("input", win, a, k)) or "win in",
    )
    monkeypatch.setattr(
        rwp,
        "_window_forward",
        lambda ex, win, *a, **k: calls.append(("fwd", win, a, k)) or "win out",
    )
    ex, other = object(), object()
    rwp._WINDOWS[id(ex)] = "window"
    original = lambda self, *a, **k: ("stock", a, k)  # noqa: E731
    rwp.STATE.on = True
    assert rwp._prepare_input_around(original, other, "h", "norm") == (
        "stock",
        ("h", "norm"),
        {},
    )
    assert rwp._forward_around(original, other, "h", packed_topk_ids="p") == (
        "stock",
        ("h",),
        {"packed_topk_ids": "p"},
    )
    assert calls == []
    assert rwp._prepare_input_around(original, ex, "h", "norm") == "win in"
    assert rwp._forward_around(original, ex, "h", packed_topk_ids="p") == "win out"
    assert calls == [
        ("input", "window", ("h", "norm"), {}),
        ("fwd", "window", ("h",), {"packed_topk_ids": "p"}),
    ]
    rwp.STATE.on = False
    assert rwp._forward_around(original, ex, "h") == ("stock", ("h",), {})
    assert rwp.window_of(ex) == "window" and rwp.window_of(other) is None


def test_rwp_arm_then_its_listeners(rwp):
    seen = []
    rwp.on_arm(lambda fb, ran, n: seen.append((rwp.STATE.on, ran, n)))
    rwp.STATE.installed, rwp.STATE.lo, rwp.STATE.hi = True, 16, 512
    rwp.arm(batch(), False, 32)
    rwp.arm(batch(), True, 32)  # the kernel ran this forward
    rwp.arm(batch(False), False, 32)
    rwp.arm(batch(), False, 8)
    assert seen == [
        (True, False, 32),
        (False, True, 32),
        (False, False, 32),
        (False, False, 8),
    ]
    rwp.on_install(len)
    rwp.on_install(len)
    assert rwp._INSTALL_LISTENERS == [len]


def test_rwp_relocation_adapters(rwp, monkeypatch):
    import sys

    calls = []
    mod = types.ModuleType("sglang.srt.layers.muse_spark.muse_spark_megamoe")
    mod.rebind_megamoe_shared_weights = lambda layer: calls.append(("rebind", layer))
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    ex = types.SimpleNamespace(
        relocate_local_experts=lambda st: calls.append(("relocate", st))
    )
    rwp.relocate_experts(ex, {"down_proj": "stack"})
    rwp.rebind_megamoe(ex)
    assert calls == [("relocate", {"down_proj": "stack"}), ("rebind", ex)]


# ---- dmoe8 ----
@pytest.fixture
def dmoe8(rwp, monkeypatch):
    mod = importlib.import_module(DMOE8)
    monkeypatch.setattr(mod, "_S", mod._State())
    monkeypatch.setattr(mod, "HOOK_REFUSAL", mod.HOOK_REFUSAL)
    mod._S.rwp = rwp
    return mod


def test_dmoe8_register(dmoe8, rwp, hooks):
    from sglang.srt.plugins.hook_registry import HookType

    dmoe8.register()
    assert hooks == [
        (
            "sglang.srt.models.muse_spark.MuseSpark1xMoE.route",
            dmoe8._route_around,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.muse_spark.muse_spark_bf16_moe.MuseSpark1xBf16Experts.forward",
            dmoe8._bf16_forward_around,
            HookType.AROUND,
        ),
        (dmoe8._EXECUTE_TARGET, dmoe8._execute_around, HookType.AROUND),
    ]
    # its stacks are built and armed with RWP's, through rwp's own entries (no hook on this package's functions)
    assert rwp._INSTALL_LISTENERS == [dmoe8._after_install]
    assert rwp._ARM_LISTENERS == [dmoe8._after_arm]
    assert not any(target.startswith("sgl_nvidia_mega") for target, _, _ in hooks)
    assert dmoe8.HOOK_REFUSAL == ""


def test_dmoe8_arm(dmoe8):
    dmoe8._S.installed = True
    dmoe8._S.placed.add(0)
    dmoe8._after_arm(batch(), False, 16)
    assert dmoe8._S.on and dmoe8._S.placed == {0}
    dmoe8._after_arm(batch(), False, 129)
    assert not dmoe8._S.on and dmoe8._S.placed == set()
    dmoe8._after_arm(batch(False), False, 16)
    assert not dmoe8._S.on


def test_dmoe8_route_places_layers_0_and_61(dmoe8, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    placed = []
    monkeypatch.setattr(
        dmoe8, "_place", lambda packed, mode, census: placed.append((mode, census))
    )
    moe = object()
    dmoe8._S.routed[id(moe)] = 61
    dmoe8._S.census = ["census 0", "census 61"]
    packed = torch.zeros(4, 8, dtype=torch.int32)
    original = lambda self, *a, **k: routed(packed)  # noqa: E731
    dmoe8._route_around(original, moe, "h", "r", use_split2=False)
    assert placed == []  # not armed
    dmoe8._S.on = True
    assert dmoe8._route_around(original, object(), "h", "r") == routed(packed)
    assert placed == []
    assert dmoe8._route_around(original, moe, "h", "r") == routed(packed)
    assert placed == [(1, "census 61")] and dmoe8._S.placed == {61}


def test_dmoe8_experts_run_sglang_with_the_window(dmoe8):
    calls = []
    original = lambda self, *a, **k: calls.append((a, k)) or "out"  # noqa: E731
    ex = object()
    dmoe8._S.experts_of[id(ex)] = 0
    dmoe8._S.window[0] = "window 0"
    args = ("h", "scores", torch.zeros(2, 8), "norm")
    assert (
        dmoe8._bf16_forward_around(original, object(), *args, packed_topk_ids="p")
        == "out"
    )
    assert calls[-1] == (args, {"packed_topk_ids": "p"})
    # the routing hook did not place this call's ids: SGLang's own block
    dmoe8._bf16_forward_around(
        original, ex, *args, packed_topk_ids="p", ar_workspace="ar"
    )
    assert calls[-1] == (args, {"packed_topk_ids": "p", "ar_workspace": "ar"})
    dmoe8._S.placed.add(0)
    dmoe8._bf16_forward_around(
        original, ex, *args, packed_topk_ids="p", ar_workspace="ar"
    )
    assert calls[-1] == (
        args,
        {"packed_topk_ids": "p", "ar_workspace": "ar", "window": "window 0"},
    )
    assert dmoe8._S.placed == set()


def test_dmoe8_place_is_rwps_bare_launch(dmoe8, monkeypatch):
    seen = []
    monkeypatch.setattr(dmoe8._S.rwp, "place_kernel", lambda *a: seen.append(a))
    dmoe8._S.rank, dmoe8._S.mode1, dmoe8._S.mode0 = 5, "one", "zero"
    dmoe8._place("packed", 1, "census")
    dmoe8._place("packed", 0, "census")
    assert seen == [
        ("packed", 5, "one", "census", True),
        ("packed", 5, "zero", "census", True),
    ]


# ---- skew2 ----
@pytest.fixture
def skew2(rwp, monkeypatch):
    mod = importlib.import_module(SKEW2)
    monkeypatch.setattr(mod, "_S", mod._St())
    monkeypatch.setattr(mod, "HOOK_REFUSAL", mod.HOOK_REFUSAL)
    mod._S.rwp = rwp
    return mod


def test_skew2_register_no_build_hook(skew2, hooks):
    """skew2's stacks are built by the flag's build (``install``), not from a hook on SGLang's install_megakernel."""
    from sglang.srt.plugins.hook_registry import HookType

    skew2.register()
    assert hooks == [
        (skew2.FORWARD, skew2._forward_around, HookType.AROUND),
        (skew2.EXECUTE, skew2._execute_around, HookType.AROUND),
    ]
    assert skew2.HOOK_REFUSAL == ""


def test_skew2_install_once(skew2):
    skew2._S.installed = True
    assert skew2.install(None) is None  # nothing to do, no collective


def test_skew2_place_falls_back_to_the_inner_call(skew2):
    seen = []
    packed = torch.zeros(4, 8, dtype=torch.int32)
    out = skew2._place(
        lambda *a: seen.append(a) or "inner", packed, 1, "mode", "census", True
    )
    assert out == "inner" and seen == [(packed, 1, "mode", "census", True)]
    assert skew2._S.n_fallback == 1


def test_skew2_pinned_tile_is_the_stock_32_local_default(skew2, rwp):
    for t in (16, 96, 128, 192, 256):
        assert skew2._pinned_tile(t, 8) == rwp.default_tile(t, 8, 32)


def test_skew2_tile_pin_wraps_m9_allocator_only_for_rwp_default_tactic(skew2, rwp):
    import types

    seen = []
    state = types.SimpleNamespace(last_tactic=-1)
    m9 = types.SimpleNamespace(_S=state, alloc=None)
    inner = lambda layer, kw, topk, rw: seen.append((rw, state.last_tactic))  # noqa: E731
    m9.meta_allocator = lambda: m9.alloc or inner
    m9.set_meta_allocator = lambda fn: setattr(m9, "alloc", fn)
    skew2._pin_tile(m9)
    topk = torch.zeros(96, 8, dtype=torch.int32)
    m9.meta_allocator()("layer", {"top_k": 8}, topk, True)
    m9.meta_allocator()("layer", {"top_k": 8}, topk, False)
    state.last_tactic = [4, 0]
    m9.meta_allocator()("layer", {"top_k": 8}, topk, True)
    assert seen == [
        (True, [rwp.default_tile(96, 8, 32), -1]),
        (False, -1),
        (True, [4, 0]),
    ]
    assert state.last_tactic == [4, 0]
