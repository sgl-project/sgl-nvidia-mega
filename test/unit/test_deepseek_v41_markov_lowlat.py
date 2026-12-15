# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot markov_lowlat: opt-in, a draft slot, served with the Markov chain only, and the
chain's row limits with it. The kernel is tested bitwise in
test/kernels/test_deepseek_v41_draft.py and test_deepseek_v41_markov_slots.py, and its
waits in test_deepseek_v41_fail_stop.py."""

from sgl_nvidia_mega.deepseek_v41 import runtime
from sgl_nvidia_mega.deepseek_v41.sm103 import markov


def test_the_slot_is_a_default_draft_slot():
    assert "markov_lowlat" in runtime.DEFAULT_ON_SLOTS
    assert "markov_lowlat" in runtime.DRAFT_SLOTS
    assert "markov_lowlat" in runtime.SHIPPED_SLOTS
    assert "markov_lowlat" not in runtime.OPT_IN_SLOTS


def test_the_slot_needs_the_markov_chain(monkeypatch):
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"markov_lowlat"}))
    assert any(
        "'markov_lowlat' needs slot 'markov'" in r for r in runtime.slot_reasons()
    )
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"markov_lowlat", "markov"}))
    assert not any("markov_lowlat" in r for r in runtime.slot_reasons())


def test_row_limits():
    # the current kernel: one lane per (row, rank) pair; direct at 1 row
    assert [markov.narrow_row_limit(world=w, max_bs=64) for w in (1, 2, 4, 8)] == [
        8,
        8,
        8,
        4,
    ]
    assert {markov.direct_row_limit(world=w, lowlat=False) for w in (1, 2, 4, 8)} == {1}
    # lowlat: two passes, so 8 rows at every world; direct to 4 rows, 2 at world 8
    assert [
        markov.narrow_row_limit(world=w, max_bs=64, lowlat=True) for w in (1, 2, 4, 8)
    ] == [8, 8, 8, 8]
    assert [markov.direct_row_limit(world=w, lowlat=True) for w in (1, 2, 4, 8)] == [
        4,
        4,
        4,
        2,
    ]
    assert markov.narrow_row_limit(world=8, max_bs=3, lowlat=True) == 3


def test_direct_warps_keeps_single_pass_polling():
    # GB300 (152 SMs) TP8 shard (1010 tiles): world=4 -> 12 warps (85 CTAs, 340 <= 384),
    # world=8 -> 16 warps (64 CTAs, 512 <= 512), world=1,2 -> 8 warps (127 CTAs)
    assert markov.direct_warps(tiles=1010, world=1, sms=152) == 8
    assert markov.direct_warps(tiles=1010, world=2, sms=152) == 8
    assert markov.direct_warps(tiles=1010, world=4, sms=152) == 12
    assert markov.direct_warps(tiles=1010, world=8, sms=152) == 16
    # GB300 TP4 full shard (2020 tiles): world=4 -> 16 warps (127 CTAs, 508 <= 512)
    assert markov.direct_warps(tiles=2020, world=4, sms=152) == 16
