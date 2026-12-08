# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot draft_moe_front on CPU: a bitwise default draft slot a default start takes on
Rubin at the TP4 decode shape (TP4_DECODE_DEFAULT_SLOTS), needing draft_gate,
gate_route_early and gate_route_quant; the MoE slot takes it only where the
early router and the top-k's routed-input quant would, hands the call to the pair's
front_and_gemms, and binds it only on layers whose check passes; the startup summary
states it. The launch itself is tested bitwise in test/kernels/test_deepseek_v41_moe_front.py."""

from types import SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41 import runtime
from sgl_nvidia_mega.deepseek_v41.moe import routed

SLOT = "draft_moe_front"


def test_the_slot_is_a_bitwise_default_draft_slot_at_the_tp4_decode_shape():
    assert SLOT in runtime.DEFAULT_ON_SLOTS and SLOT in runtime.SHIPPED_SLOTS
    assert SLOT in runtime.DRAFT_SLOTS and SLOT in runtime.TP4_DECODE_DEFAULT_SLOTS
    # also at attention TP8 with the MoE at TP8, not at attention TP8 alone
    assert SLOT in runtime.TP8_MOE_TP8_DEFAULT_SLOTS
    assert SLOT not in runtime.TP8_DEFAULT_SLOTS
    assert SLOT not in runtime.OPT_IN_SLOTS
    assert SLOT not in runtime.NUMERICS_CHANGE_SLOTS


@pytest.mark.parametrize(
    "needs", ["draft_gate", "gate_route_early", "gate_route_quant"]
)
def test_the_slot_needs_its_prerequisites(monkeypatch, needs):
    full = {
        SLOT,
        "draft",
        "draft_moe",
        "draft_gate",
        "moe",
        "gate",
        "gate_route",
        "gate_route_early",
        "gate_route_quant",
    }
    monkeypatch.setattr(runtime, "SLOTS", frozenset(full - {needs}))
    assert any(f"'{SLOT}' needs slot '{needs}'" in r for r in runtime.slot_reasons())
    monkeypatch.setattr(runtime, "SLOTS", frozenset(full))
    assert not any(SLOT in r for r in runtime.slot_reasons())


# --------------------------------------------------------------- the MoE slot's dispatch


class _Gemm:
    def __init__(self, serves=True):
        self.serves = serves
        self.calls = []

    def serves_front(self, rows, input_ids=None, x=None):
        self.calls.append(("serves", rows, input_ids))
        return self.serves

    def front_and_gemms(self, x, bias, scale, num_valid, **kw):
        self.calls.append(("front", x, bias, scale, num_valid, kw))
        rows = x.shape[0]
        return (
            torch.zeros(rows * 3 * 8, 4),
            torch.ones(rows, 3),
            torch.arange(rows * 3, dtype=torch.int32).view(rows, 3),
            torch.zeros(rows, 3, dtype=torch.int32),
        )


def _slot(gate=True, router=True, serves=True):
    slot = routed.MoeSlot.__new__(routed.MoeSlot)
    slot.gate = gate
    slot.router = object() if router else None
    slot.gemm = _Gemm(serves)
    slot.gemm.top_k = 3
    slot.bias = torch.zeros(128)
    slot.scale = 2.5
    slot.eps = 1e-20
    slot.ids_out = None
    slot.fixed = None
    slot.mlp = SimpleNamespace(
        gate=SimpleNamespace(e_score_correction_bias_vl=torch.ones(128)),
        config=SimpleNamespace(image_token_id=777),
        experts=SimpleNamespace(),
    )
    return slot


def test_front_serves_follows_the_router_the_gate_and_the_pair():
    x = torch.zeros(5, 5120, dtype=torch.bfloat16)
    ids = torch.zeros(5, dtype=torch.int64)
    assert _slot().front_serves(x, ids, False)
    assert not _slot(router=False).front_serves(x, ids, False)
    assert not _slot(gate=False).front_serves(x, ids, False)
    assert not _slot(serves=False).front_serves(x, ids, False)
    # the token ids reach the kernel only with vision routing
    slot = _slot()
    slot.front_serves(x, ids, False)
    slot.front_serves(x, ids, True)
    assert slot.gemm.calls[0][2] is None and slot.gemm.calls[1][2] is ids
    # an architecture without the slot
    slot = _slot()
    slot.gemm = SimpleNamespace()
    assert not slot.front_serves(x, ids, False)


@pytest.fixture
def deferred_output(monkeypatch):
    import sglang.srt.layers.moe.moe_runner.flashinfer_trtllm as fi

    class Out(SimpleNamespace):
        pass

    monkeypatch.setattr(fi, "FlashInferTrtllmDeferredFinalizeOutput", Out)


@pytest.mark.parametrize("vision", [False, True])
def test_run_hands_the_call_to_the_front(deferred_output, vision):
    slot = _slot()
    x = torch.zeros(5, 5120, dtype=torch.bfloat16)
    ids = torch.full((5,), 777, dtype=torch.int64)
    num_valid = torch.tensor([4], dtype=torch.int32)
    out = slot.select_front(x, ids, num_valid, vision)
    assert isinstance(out, routed._FrontTopK)
    result = slot.run(x, out, None, quant_in_gate=True, early=True)
    (call,) = [c for c in slot.gemm.calls if c[0] == "front"]
    _, cx, cbias, cscale, cvalid, kw = call
    assert cx is x and cbias is slot.bias and cscale == 2.5 and cvalid is num_valid
    if vision:
        alt = kw["alt"]
        assert alt[0] is slot.mlp.gate.e_score_correction_bias_vl and alt[1] is ids
        assert alt[2] == 777 and kw["renormalize_epsilon"] == slot.eps
    else:
        assert kw["alt"] is None and kw["renormalize_epsilon"] == 0.0
    assert result.top_k == 3 and tuple(result.expanded_idx_to_permuted_idx.shape) == (
        15,
    )


def test_run_refuses_a_pre_quantized_input_with_the_front():
    slot = _slot()
    x = torch.zeros(5, 5120, dtype=torch.bfloat16)
    out = slot.select_front(x, None, None, False)
    with pytest.raises(RuntimeError, match="gate_route_quant"):
        slot.run(x, out, (x, x, None), quant_in_gate=True)


# --------------------------------------------------------------- binding


class _BindGemm:
    def __init__(self, bind_why="", check_why=""):
        self.bind_why, self.check_why = bind_why, check_why
        self.front_router = None
        self.checked = []

    def bind_front(self, router):
        if not self.bind_why:
            self.front_router = router
        return self.bind_why

    def check_front(self, bias, scale):
        self.checked.append((bias, scale))
        return self.check_why


def _bind_slot(gemm, router=True, gate=True, fixed=None):
    slot = SimpleNamespace(
        gemm=gemm,
        router=object() if router else None,
        gate=gate,
        fixed=fixed,
        bias=torch.zeros(128),
        scale=2.5,
    )
    return slot


def test_bind_front_takes_the_layers_whose_check_passes():
    ok, bad_check, bad_bind = (
        _BindGemm(),
        _BindGemm(check_why="differs"),
        _BindGemm("no"),
    )
    slots = {
        1: _bind_slot(ok),
        2: _bind_slot(bad_check),
        3: _bind_slot(bad_bind),
        4: _bind_slot(_BindGemm(), router=False),
        5: _bind_slot(_BindGemm(), fixed=object()),
        6: _bind_slot(SimpleNamespace()),
    }
    why = routed._bind_front(slots)
    assert ok.front_router is slots[1].router and ok.checked[0][1] == 2.5
    assert bad_check.front_router is None and bad_bind.front_router is None
    assert "layer 1" not in why
    for i, text in (
        (2, "differs"),
        (3, "no"),
        (4, "no early router"),
        (5, "benchmark fixed routing"),
        (6, "no draft_moe_front on this architecture"),
    ):
        assert f"layer {i}: {text}" in why


# --------------------------------------------------------------- startup summary


def test_the_summary_states_the_slot():
    pytest.importorskip("sglang.srt.models.deepseek_v4_mhc")
    from sgl_nvidia_mega.deepseek_v41 import draft_slots

    def built(slots, front_reason=""):
        return SimpleNamespace(
            draft_sampler=None,
            low_m=False,
            widths=(5,),
            _view=SimpleNamespace(model=SimpleNamespace(layers=[])),
            _bound={"moe": SimpleNamespace(slots=slots, front_reason=front_reason)},
        )

    on = {
        i: SimpleNamespace(gemm=SimpleNamespace(front_router=object()), gate=True)
        for i in (43, 44, 45)
    }
    got = draft_slots.states(built(on), frozenset({"draft", SLOT}))[SLOT]
    assert got[0] == draft_slots.BUILT and "[43, 44, 45]" in got[1]
    off = {43: SimpleNamespace(gemm=SimpleNamespace(front_router=None), gate=True)}
    got = draft_slots.states(built(off, "layer 43: x"), frozenset({"draft", SLOT}))
    assert got[SLOT] == (draft_slots.DECLINED, "layer 43: x")
