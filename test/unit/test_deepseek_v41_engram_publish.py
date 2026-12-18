# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot engram_publish on CPU: opt-in, needs engram, reported built only with the
prefetch's exchange; the later Engram layers' WKV columns start LATE_LEAD layers
before them (the first layer's right after the reduce); and before_layer hands every
layer to the exchange's schedule, the all-reduce gather only without it."""

from types import SimpleNamespace

from sgl_nvidia_mega.deepseek_v41 import engram, runtime
from sgl_nvidia_mega.deepseek_v41.engram import prefetch as ep


def test_the_slot_runs_by_default_and_needs_engram(monkeypatch):
    for slot in ("engram_publish", "engram_wkv_ll"):
        assert slot in runtime.DEFAULT_ON_SLOTS
        assert slot not in runtime.OPT_IN_SLOTS
        assert slot not in runtime.NUMERICS_CHANGE_SLOTS
        monkeypatch.setattr(runtime, "SLOTS", frozenset({slot}))
        assert any("needs slot 'engram'" in r for r in runtime.slot_reasons())
        monkeypatch.setattr(runtime, "SLOTS", frozenset({"engram", slot}))
        assert runtime.slot_reasons() == []
    assert "engram_gate_fuse" in runtime.DEFAULT_ON_SLOTS
    assert "engram_gate_fuse" in runtime.NUMERICS_CHANGE_SLOTS
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"engram", "engram_gate_fuse"}))
    assert any("needs slot 'engram_publish'" in r for r in runtime.slot_reasons())
    monkeypatch.setattr(
        runtime, "SLOTS", frozenset({"engram", "engram_publish", "engram_gate_fuse"})
    )
    assert runtime.slot_reasons() == []


def _built(prefetch):
    bound = {
        "engram": engram.Bound(prefetch, ""),
        "attention": {},
        "embedding": None,
        "moe": SimpleNamespace(),
    }
    facts = SimpleNamespace(routed=False)
    return runtime.built_slots({}, bound, facts)


def test_built_only_with_the_exchange():
    assert _built(None)["engram_publish"] is False
    assert _built(None)["engram_wkv_ll"] is False
    assert _built(None)["engram_gate_fuse"] is False
    assert (
        _built(SimpleNamespace(exchange=None, wkv_ll=False, fused_gate=False))[
            "engram_publish"
        ]
        is False
    )
    assert (
        _built(SimpleNamespace(exchange=None, wkv_ll=False, fused_gate=False))[
            "engram_wkv_ll"
        ]
        is False
    )
    assert (
        _built(SimpleNamespace(exchange=None, wkv_ll=False, fused_gate=False))[
            "engram_gate_fuse"
        ]
        is False
    )
    built = _built(SimpleNamespace(exchange=object(), wkv_ll=True, fused_gate=True))
    assert (
        built["engram_publish"] is True
        and built["engram_wkv_ll"] is True
        and built["engram_gate_fuse"] is True
        and built["engram"] is True
    )
    # whole: the prefetch multiplies every WKV column (no engram_split_wkv)
    assert _built(SimpleNamespace(exchange=None, whole=True))["engram_publish"] is False
    built = _built(SimpleNamespace(exchange=object(), whole=True))
    assert built["engram_publish"] is True and built["engram"] is True


def test_the_later_layers_start_their_columns_late():
    # DeepSeek-V4.1-Flash: Engram layers 1 and 14
    assert ep.project_points([14, 1], 1) == {1: None, 14: 14 - ep.LATE_LEAD}
    assert ep.LATE_LEAD == 4
    # a layer within LATE_LEAD of the first starts right after the reduce
    assert ep.project_points([2, 5, 6], 2) == {2: None, 5: None, 6: None}
    assert ep.project_points([2, 7], 2) == {2: None, 7: 3}


class _Prefetch:
    def __init__(self, exchange):
        self.exchange = exchange
        self.gather_at = 1
        self.reduce_at = 0
        self.calls = []

    def at_layer(self, i):
        self.calls.append(("at", i))

    def gather(self):
        self.calls.append(("gather",))

    def reduce(self, *, on_side_stream=False):
        self.calls.append(("reduce", on_side_stream))

    def start_late_project(self, i):
        self.calls.append(("late", i))

    def join_published(self, i):
        self.calls.append(("join", i))


def _st(prefetch):
    return SimpleNamespace(
        slots=SimpleNamespace(engram_prefetch=True),
        hash_ids=object(),
        rows=6,
        scratch={},
        bound={"engram": engram.Bound(prefetch, "")},
    )


def test_before_layer_dispatch():
    with_exchange = _Prefetch(object())
    st = _st(with_exchange)
    for i in range(0, 16):
        engram.before_layer(i, st)
    assert with_exchange.calls == [("at", i) for i in range(16)]
    without = _Prefetch(None)
    st = _st(without)
    for i in range(0, 16):
        engram.before_layer(i, st)
    assert without.calls == [("gather",)]


def test_side_stream_reduce_and_deferred_fused_join(monkeypatch):
    from sgl_nvidia_mega.deepseek_v41 import boundary

    monkeypatch.setattr(
        boundary,
        "uses_private_hop",
        lambda layer, kind, rows, st: layer._private[kind],
    )

    def _make_st(pf, *, hop_a=True, routed=True, two_shot=False):
        b = SimpleNamespace(_two_shot_fits=lambda rows, layer, kind: two_shot)
        return SimpleNamespace(
            slots=SimpleNamespace(engram_prefetch=True, hop_a=hop_a, routed=routed),
            hash_ids=object(),
            rows=6,
            scratch={},
            bound={
                "engram": engram.Bound(pf, ""),
                "boundary": b,
                "attention": {0: object()},
                "moe": SimpleNamespace(slots={0: object()}),
            },
        )

    def _layer0(private_attn, private_moe):
        return SimpleNamespace(
            layer_id=0,
            self_attn=SimpleNamespace(layer_id=0),
            _private={"attn": private_attn, "ffn": private_moe},
        )

    # Both attn and moe on private hops: reduce starts on side stream before L00 attn.
    pf = _Prefetch(object())
    pf.rows = 6
    st = _make_st(pf)
    layer0 = _layer0(True, True)
    engram.before_layer(0, st, layer0)
    engram.before_moe(0, st, layer0)
    assert pf.calls == [("reduce", True), ("at", 0)]

    # Only moe on private hop: reduce stays at before_moe(0) on side stream.
    pf = _Prefetch(object())
    pf.rows = 6
    st = _make_st(pf)
    layer0 = _layer0(False, True)
    engram.before_layer(0, st, layer0)
    engram.before_moe(0, st, layer0)
    assert pf.calls == [("at", 0), ("reduce", True)]

    # Neither on private hop: reduce falls back to main stream.
    pf = _Prefetch(object())
    pf.rows = 6
    st = _make_st(pf)
    layer0 = _layer0(False, False)
    engram.before_layer(0, st, layer0)
    engram.before_moe(0, st, layer0)
    assert pf.calls == [("at", 0), ("reduce", False)]

    # Fused gate joins are deferred from before_moe to finish so AttnHop -> router_mma
    # stays on one stream without a per-layer CUDA graph DAG join.
    pf = _Prefetch(object())
    pf.rows = 6
    st = _make_st(pf)
    st.scratch[engram._FUSED_JOINS] = [1, 14]
    engram.before_moe(1, st)
    engram.before_moe(14, st)
    assert pf.calls == []
    engram.finish(st)
    assert pf.calls == [("join", 1), ("join", 14)]
    assert engram._FUSED_JOINS not in st.scratch
