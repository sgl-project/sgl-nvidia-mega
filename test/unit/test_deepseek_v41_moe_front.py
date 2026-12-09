# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot moe_front on CPU: a default-on bitwise slot a default start takes on Rubin at
the TP4 decode shape (TP4_DECODE_DEFAULT_SLOTS), needing gate_route_early and
gate_route_quant; the target's MoE build asks for it when it is listed; the pair binds
it only for a router with a front build (the target's 384 experts, top-6, at its own
release variable) and only on layers whose check passes; it is built where a target
layer took it, and the MoE slot logs it under its own name. The launch is tested
bitwise in test/kernels/test_deepseek_v41_moe_front.py (target variant)."""

import importlib
from types import SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41 import runtime
from sgl_nvidia_mega.deepseek_v41.moe import routed

SLOT = "moe_front"
NEEDS = {"moe", "gate", "gate_route", "gate_route_early", "gate_route_quant"}


def test_the_slot_is_a_tp4_decode_default_bitwise_target_slot():
    assert SLOT not in runtime.OPT_IN_SLOTS
    assert SLOT in runtime.DEFAULT_ON_SLOTS and SLOT in runtime.SHIPPED_SLOTS
    assert SLOT in runtime.TP4_DECODE_DEFAULT_SLOTS
    # also at attention TP8 with the MoE at TP8, not at attention TP8 alone
    assert SLOT in runtime.TP8_MOE_TP8_DEFAULT_SLOTS
    assert SLOT not in runtime.TP8_DEFAULT_SLOTS
    assert SLOT not in runtime.DRAFT_SLOTS
    assert SLOT not in runtime.NUMERICS_CHANGE_SLOTS


@pytest.mark.parametrize("needs", ["gate_route_early", "gate_route_quant"])
def test_the_slot_needs_its_prerequisites(monkeypatch, needs):
    monkeypatch.setattr(runtime, "SLOTS", frozenset(NEEDS | {SLOT}) - {needs})
    assert any(f"'{SLOT}' needs slot '{needs}'" in r for r in runtime.slot_reasons())
    monkeypatch.setattr(runtime, "SLOTS", frozenset(NEEDS | {SLOT}))
    assert not any(SLOT in r for r in runtime.slot_reasons())


def _bound(front_routers):
    slots = {
        i: SimpleNamespace(
            gemm=SimpleNamespace(
                front_router=r,
                gate_route_kernel=object(),
                gate_route_quant_kernel=object(),
                gemm2_pipe=None,
            ),
            shared=None,
            gate=True,
            router=object(),
        )
        for i, r in enumerate(front_routers)
    }
    return {
        "moe": SimpleNamespace(slots=slots),
        "attention": {},
        "embedding": None,
        "engram": SimpleNamespace(prefetch=None),
        "logits": None,
    }


def test_built_where_a_target_layer_took_it():
    facts = SimpleNamespace(routed=True)
    assert runtime.built_slots({}, _bound([None, object()]), facts)[SLOT]
    assert not runtime.built_slots({}, _bound([None, None]), facts)[SLOT]


# --------------------------------------------------------------- the target's MoE build


class _Model:
    def __init__(self, heads=8):
        attn = SimpleNamespace(n_local_heads=heads)
        self.model = SimpleNamespace(
            start_layer=0, end_layer=1, layers=[SimpleNamespace(self_attn=attn)]
        )


@pytest.mark.parametrize("directory", ["sm103", "sm107"])
@pytest.mark.parametrize("listed", [False, True])
def test_the_target_build_asks_for_the_front_only_when_listed(
    monkeypatch, listed, directory
):
    """Listed, and on Rubin only (runtime.SM107_ONLY_SLOTS): elsewhere it declines."""
    from sgl_nvidia_mega.deepseek_v41 import arch, moe

    monkeypatch.setattr(arch, "directory", lambda: directory)
    monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())
    slots = NEEDS | ({SLOT} if listed else set())
    monkeypatch.setattr(runtime, "SLOTS", frozenset(slots))
    monkeypatch.setenv(runtime.SLOTS_ENV, ",".join(sorted(slots)))
    seen = {}

    def fake_build(model, group, **kw):
        seen.update(kw)
        return routed.Bound()

    monkeypatch.setattr(routed, "build", fake_build)
    moe.build(_Model(), SimpleNamespace(widths=(6,)), None)
    assert seen["front"] == (SLOT if listed and directory == "sm107" else "")


def test_build_layers_names_the_front_slot(monkeypatch):
    """True (the draft's call) binds draft_moe_front; a slot name binds that slot."""
    calls = []
    monkeypatch.setattr(
        routed, "_bind_front", lambda slots, name: calls.append(name) or ""
    )
    monkeypatch.setattr(routed, "_bind_router", lambda slots: "")
    monkeypatch.setattr(runtime, "SLOTS", frozenset(NEEDS))

    class _Group:
        world_size = 1
        cpu_group = None

    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(0, obj),
    )
    pytest.importorskip("sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe")
    monkeypatch.setattr(
        routed.arch,
        "kernel_module",
        lambda name: SimpleNamespace(SERVED_MAX_ROWS=48, RoutedExpertGemm=None),
    )
    for front, name in ((True, "draft_moe_front"), (SLOT, SLOT)):
        bound = routed.build_layers([], _Group(), gate_topk=True, front=front)
        assert calls[-1] == name and bound.front_reason == ""
    count = len(calls)
    for off in (False, ""):
        bound = routed.build_layers([], _Group(), gate_topk=True, front=off)
        assert bound.front_reason == "not requested"
    assert len(calls) == count


# --------------------------------------------------------------- binding


class _BindGemm:
    def __init__(self, bind_why="", check_why=""):
        self.bind_why, self.check_why = bind_why, check_why
        self.front_router = None

    def bind_front(self, router):
        if not self.bind_why:
            self.front_router = router
        return self.bind_why

    def check_front(self, bias, scale):
        return self.check_why


def _slot(gemm, router=True):
    slot = routed.MoeSlot.__new__(routed.MoeSlot)
    slot.gemm, slot.router, slot.gate, slot.fixed = (
        gemm,
        object() if router else None,
        True,
        None,
    )
    slot.bias, slot.scale = torch.zeros(384), 1.5
    return slot


def test_bind_front_names_the_target_slot():
    ok, bad = _BindGemm(), _BindGemm(check_why="differs")
    slots = {3: _slot(ok), 4: _slot(bad), 5: _slot(SimpleNamespace())}
    why = routed._bind_front(slots, SLOT)
    assert ok.front_router is slots[3].router and slots[3].front_slot == SLOT
    assert bad.front_router is None and slots[4].front_slot == "draft_moe_front"
    assert (
        "layer 4: differs" in why and f"layer 5: no {SLOT} on this architecture" in why
    )
    assert "layer 3" not in why


def test_the_engagement_log_names_the_slot(monkeypatch):
    # the module: the moe package's ``step`` attribute is its step function
    step = importlib.import_module("sgl_nvidia_mega.deepseek_v41.moe.step")

    lines = []
    monkeypatch.setattr(step, "_FRONT_SERVED", set())
    monkeypatch.setattr(
        step, "logger", SimpleNamespace(info=lambda msg, *a: lines.append(msg % a))
    )
    step._log_front(6, SLOT)
    step._log_front(6, SLOT)
    step._log_front(6)
    assert len(lines) == 2 and all("serves 6 rows" in line for line in lines)
    assert (
        f"slot {SLOT} serves" in lines[0] and "slot draft_moe_front serves" in lines[1]
    )


# --------------------------------------------------------------- the pair (sm107)


def _sm107():
    pytest.importorskip("cuda.bindings")
    from sgl_nvidia_mega.deepseek_v41.sm107.moe import routed_expert_gemm as reg
    from sgl_nvidia_mega.deepseek_v41.sm107.moe import router_mma

    return reg, router_mma


def test_the_target_router_has_a_front_build_and_its_own_release(monkeypatch):
    _, router_mma = _sm107()
    assert {(384, 6), (128, 3)} <= router_mma.FRONT_VARIANTS
    monkeypatch.delenv(router_mma.TARGET_FRONT_RELEASE_ENV, raising=False)
    monkeypatch.delenv(router_mma.FRONT_RELEASE_ENV, raising=False)
    assert router_mma.front_release(384, 6) == 3 and router_mma.front_release() == 4
    monkeypatch.setenv(router_mma.TARGET_FRONT_RELEASE_ENV, "1")
    assert router_mma.front_release(384, 6) == 1 and router_mma.front_release() == 4
    monkeypatch.setenv(router_mma.FRONT_RELEASE_ENV, "0")
    assert (
        router_mma.front_release(384, 6) == 1 and router_mma.front_release(128, 3) == 0
    )
    monkeypatch.setenv(router_mma.TARGET_FRONT_RELEASE_ENV, "5")
    with pytest.raises(ValueError, match=router_mma.TARGET_FRONT_RELEASE_ENV):
        router_mma.front_release(384, 6)


class _Router:
    def __init__(self, why=""):
        self.why = why
        self.calls = []

    def bind_front(self, reference, top_k, release):
        self.calls.append((reference, top_k, release))
        return self.why


def _gemm(experts, top_k, quant=True, early=True):
    return SimpleNamespace(
        router_experts=experts,
        top_k=top_k,
        gate_route_quant_kernel=object() if quant else None,
        gate_route_early_kernels={True: object()} if early else {},
        front_router=None,
    )


@pytest.mark.parametrize("variant", [(384, 6), (128, 3)])
def test_bind_front_builds_the_router_variant(monkeypatch, variant):
    reg, router_mma = _sm107()
    monkeypatch.setattr(reg, "gate_reference", lambda e, k: 2)
    monkeypatch.setenv(router_mma.TARGET_FRONT_RELEASE_ENV, "1")
    monkeypatch.setenv(router_mma.FRONT_RELEASE_ENV, "3")
    gemm, router = _gemm(*variant), _Router()
    assert reg.RoutedExpertGemm.bind_front(gemm, router) == ""
    assert gemm.front_router is router
    assert router.calls == [(2, variant[1], 1 if variant == (384, 6) else 3)]


def test_bind_front_declines(monkeypatch):
    reg, _ = _sm107()
    monkeypatch.setattr(reg, "gate_reference", lambda e, k: 2)
    router = _Router()
    why = reg.RoutedExpertGemm.bind_front(_gemm(256, 8), router)
    assert "256 experts, top-8" in why and not router.calls
    why = reg.RoutedExpertGemm.bind_front(_gemm(384, 6, quant=False), router)
    assert "gate_route_quant" in why and not router.calls
    why = reg.RoutedExpertGemm.bind_front(_gemm(384, 6, early=False), router)
    assert "gate_route_quant" in why and not router.calls
    gemm = _gemm(384, 6)
    assert reg.RoutedExpertGemm.bind_front(gemm, _Router("no")) == "no"
    assert gemm.front_router is None
