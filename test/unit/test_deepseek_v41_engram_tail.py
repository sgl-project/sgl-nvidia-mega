# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot engram_tail on CPU: default-on at attention TP8, needs engram and
engram_publish, reported built only with the prefetch's tail; before_layer leaves an
Engram layer's collect to the tail on the text-only steps it takes; apply hands the
boundary the tail's outputs, or collects and gates as before when the tail declines; the
boundary's input is the one SGLang's combine short-circuits to; the gate's constants
round as Triton rounds them."""

import struct
from types import SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41 import boundary, engram, runtime
from sgl_nvidia_mega.deepseek_v41.engram import tail as et


def test_the_slot_runs_by_default_and_needs_engram_publish(monkeypatch):
    assert "engram_tail" in runtime.DEFAULT_ON_SLOTS
    assert "engram_tail" not in runtime.OPT_IN_SLOTS
    assert "engram_tail" not in runtime.NUMERICS_CHANGE_SLOTS
    # a default start takes it with engram_split_wkv (attention TP8 only)
    assert "engram_split_wkv" in runtime.RUBIN_ATTN_TP8_SLOTS
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"engram", "engram_tail"}))
    assert any("needs slot 'engram_publish'" in r for r in runtime.slot_reasons())
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"engram_publish", "engram_tail"}))
    assert any("needs slot 'engram'" in r for r in runtime.slot_reasons())
    monkeypatch.setattr(
        runtime, "SLOTS", frozenset({"engram", "engram_publish", "engram_tail"})
    )
    assert runtime.slot_reasons() == []


def _built(prefetch):
    bound = {
        "engram": engram.Bound(prefetch, ""),
        "attention": {},
        "embedding": None,
        "moe": SimpleNamespace(),
    }
    return runtime.built_slots({}, bound, SimpleNamespace(routed=False))


def test_built_only_with_the_tail():
    assert _built(None)["engram_tail"] is False
    assert (
        _built(SimpleNamespace(exchange=object(), whole=False))["engram_tail"] is False
    )
    built = _built(SimpleNamespace(exchange=object(), tail=object(), whole=False))
    assert built["engram_tail"] is True and built["engram_publish"] is True


def test_the_summary_names_the_tail(monkeypatch):
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"engram_tail"}))
    tail = SimpleNamespace(layers={14: None, 1: None})
    assert runtime._engram_built(SimpleNamespace(tail=tail)).endswith(
        "; tail at layers [1, 14]"
    )
    note = runtime._engram_built(SimpleNamespace(tail=None, tail_reason="layer 1: x"))
    assert note.endswith("; tail off (layer 1: x)")
    assert runtime._engram_built(SimpleNamespace()) == "built, checked bit for bit"


class _Prefetch:
    def __init__(self, tail):
        self.exchange = object()
        self.tail = tail
        self.gather_at = 1
        self.calls = []

    def at_layer(self, i, collect=True):
        self.calls.append((i, collect))

    def collect(self, i):
        self.calls.append(("collect", i))

    def gate(self, i, x):
        self.calls.append(("gate", i))
        return -x


class _Tail:
    layers = {1: None, 14: None}
    max_rows = et.MAX_ROWS

    def __init__(self, takes=True):
        self.ok = takes
        self.calls = []

    def takes(self, layer_id, streams, pre):
        return self.ok

    def __call__(self, layer_id, streams, pre):
        self.calls.append(layer_id)
        return ("gated", "rows", "values", "scales")


def _st(prefetch, rows=6, mm=False):
    return SimpleNamespace(
        slots=SimpleNamespace(engram_prefetch=True),
        hash_ids=torch.zeros((rows, 2, 3), dtype=torch.int64),
        bound={"engram": engram.Bound(prefetch, "")},
        model=SimpleNamespace(
            config=SimpleNamespace(
                model_type="deepseek_v41", vision_n_layers=1, image_token_id=7
            )
        ),
        fb=SimpleNamespace(contains_mm_inputs=lambda: mm),
        input_ids=torch.tensor([5] * rows),
    )


@pytest.mark.parametrize(
    "rows, mm, tailed",
    [(6, False, True), (8, False, True), (9, False, False), (6, True, False)],
)
def test_before_layer_leaves_the_collect_to_the_tail(rows, mm, tailed):
    prefetch = _Prefetch(_Tail())
    st = _st(prefetch, rows, mm)
    for i in range(16):
        engram.before_layer(i, st)
    assert prefetch.calls == [(i, not (tailed and i in (1, 14))) for i in range(16)]


def test_apply_hands_the_boundary_the_tail_outputs(monkeypatch):
    tail = _Tail()
    prefetch = _Prefetch(tail)
    st = _st(prefetch)
    x = torch.ones(6, 4, 8)
    st.state = SimpleNamespace(residual=x, pre=torch.ones(6, 4))
    st.layer_id = 14
    given, residuals = [], []
    monkeypatch.setattr(boundary, "set_input", lambda s, *a: given.append(a))
    monkeypatch.setattr(boundary, "set_residual", lambda s, out: residuals.append(out))
    engram.apply(SimpleNamespace(engram=SimpleNamespace()), st)
    assert tail.calls == [14]
    assert given == [("gated", "rows", "values", "scales")]
    assert residuals == [] and prefetch.calls == []


def test_apply_collects_and_gates_when_the_tail_declines(monkeypatch):
    tail = _Tail(takes=False)
    prefetch = _Prefetch(tail)
    st = _st(prefetch)
    x = torch.ones(6, 4, 8)
    st.state = SimpleNamespace(residual=x, pre=None)
    st.layer_id = 1
    residuals = []
    monkeypatch.setattr(boundary, "set_residual", lambda s, out: residuals.append(out))
    engram.apply(SimpleNamespace(engram=SimpleNamespace()), st)
    assert tail.calls == []
    assert prefetch.calls == [("collect", 1), ("gate", 1)]
    assert len(residuals) == 1 and torch.equal(residuals[0], -x)


def test_the_boundary_input_is_what_sglangs_combine_takes():
    from sglang.srt.models import deepseek_v4_mhc as mhc

    from sgl_nvidia_mega.deepseek_v41.boundary.boundaries import (
        Boundaries,
        BoundaryState,
    )

    streams, gated = torch.zeros(2, 4, 8), torch.ones(2, 4, 8)
    pre = torch.full((2, 4), 0.25)
    bs = BoundaryState(mhc.HcState(streams, pre))
    rows, values, scales = torch.ones(2, 8), torch.zeros(2, 8), torch.zeros(16)
    Boundaries.__new__(Boundaries).with_input(bs, gated, rows, values, scales)
    assert bs.hc.residual is gated and bs.hc.pre is pre and bs.hc.stats is None
    quantized = []
    assert mhc.combine(None, bs.hc, quantized) is rows
    (pair,) = quantized
    assert pair.data is values and pair.scales is scales


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def test_the_gate_constants_round_as_triton():
    # Triton's constexprs in _engram_gate_kernel's PTX: D ** -0.5 and the eps / clamp
    assert _bits(et.f32(et.HIDDEN**-0.5)) == 0x3C64F92E
    assert _bits(et.f32(1e-6)) == 0x358637BD
    assert et.SCALE_BYTES == 160 * 128


def _norm(dtype=torch.bfloat16, shape=(5120,)):
    return SimpleNamespace(
        weight=torch.ones(shape, dtype=dtype),
        variance_epsilon=1e-6,
        cast_x_before_out_mul=False,
        variance_size_override=None,
    )


def test_the_reason_names_what_the_kernel_does_not_take():
    good = SimpleNamespace(
        q_weight=torch.ones(4, 5120, dtype=torch.bfloat16),
        k_weight=torch.ones(4, 5120, dtype=torch.float32),
    )
    assert et.reason(good, _norm()) == ""
    assert "RMSNorm" in et.reason(good, _norm(torch.float32))
    assert "RMSNorm" in et.reason(good, _norm(shape=(4096,)))
    bad = SimpleNamespace(
        q_weight=torch.ones(4, 4096, dtype=torch.bfloat16),
        k_weight=torch.ones(4, 4096, dtype=torch.bfloat16),
    )
    assert "gate weights" in et.reason(bad, _norm())
