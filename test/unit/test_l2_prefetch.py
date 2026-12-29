# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU tests of the L2 weight prefetch range planning (sgl_nvidia_mega.common.l2_prefetch)."""

from __future__ import annotations

from sgl_nvidia_mega.common import l2_prefetch as pf


def test_head_ranges_take_the_first_budget_bytes_in_order():
    spans = [(1 << 20, 10_000), (4 << 20, 1 << 20)]
    ranges = pf.head_ranges(spans, 64 << 10)
    assert [r.base for r in ranges] == [1 << 20, 4 << 20]
    assert ranges[0].nbytes == (10_000 // pf.LINE) * pf.LINE
    assert pf.ranges_bytes(ranges) <= 64 << 10


def test_strided_ranges_cover_a_uniform_fraction_of_every_span():
    spans = [(1 << 20, 8 << 20), (32 << 20, 8 << 20)]
    budget = 4 << 20  # a quarter of the 16 MB total
    ranges = pf.strided_ranges(spans, budget)
    assert len(ranges) == 2
    assert {r.period for r in ranges} == {4096}
    assert {r.seg for r in ranges} == {1024}
    assert abs(pf.ranges_bytes(ranges) - budget) <= pf.LINE * 2 * (16 << 20) // 4096


def test_strided_ranges_fall_back_to_whole_spans_when_the_budget_covers_them():
    spans = [(1 << 20, 1 << 20)]
    assert pf.strided_ranges(spans, 8 << 20) == pf.head_ranges(
        spans, (1 << 20) + pf.LINE
    )
    assert pf.strided_ranges(spans, 0) == []


def test_fast_issuer_modes_are_the_documented_set():
    assert set(pf.FAST_MODES) == {"ld", "ldlast", "pl2", "pl2last", "bulk"}
