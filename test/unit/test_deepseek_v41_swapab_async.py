# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Rubin's swap-AB launch policy on CPU: attention TP4's 16 heads at 1-12 rows in the PDL
chain take the async launch structure (8 warps, the compensated PV in one round, the RoPE
pairs from registers, the KV tile and RoPE table before the PDL wait), and from 4 tiles
the in-kernel async merge (two clusters of 8 heads a row up to 6 rows, the merge pipe on
the 10-tile low-ratio range) with no combine launch; 13+ rows, attention TP8's 8 heads
and launches without PDL keep the current launch, cluster merge included. The window
alone (2 tiles) merges in the kernel at 30-48 rows, in the current launch. The
kernel is tested on GPU (bitwise vs the narrow combine) by the L0 through this
launcher."""

import sys
from types import ModuleType

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.sm107.attention import swapab

GLUON = "sgl_nvidia_mega.deepseek_v41.sm107.attention.swapab_gluon"


class _Kernel:
    """partial_gluon / _combine, faked: each launch's grid and keyword arguments."""

    def __init__(self, calls, name):
        self.calls, self.name = calls, name

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((self.name, grid, kwargs))

        return launch


@pytest.fixture
def launches(monkeypatch):
    calls = []
    fake = ModuleType(GLUON)
    fake.partial_gluon = _Kernel(calls, "partial")
    monkeypatch.setitem(sys.modules, GLUON, fake)
    monkeypatch.setattr(swapab, "_combine", _Kernel(calls, "combine"))

    def cluster(fn, rows, args, kwargs, tiles, exchange):
        calls.append(("cluster", (rows, tiles, exchange), kwargs))

    monkeypatch.setattr(swapab, "_launch_cluster", cluster)
    return calls


def _cache(pages, page):
    return torch.zeros(pages, page, 1, 584, dtype=torch.uint8)


def _call(rows, heads=16, window_only=False, chain=True, topk=512, window=128, **kw):
    q = torch.zeros(rows, 1, heads, 512, dtype=torch.bfloat16)
    tail = [
        _cache(4, 64),
        torch.zeros(rows, 1, window, dtype=torch.int32),
        torch.full((rows,), window, dtype=torch.int32),
        torch.zeros(heads),
    ]
    if not window_only:
        tail += [
            _cache(40, 16),
            torch.zeros(rows, 1, topk, dtype=torch.int32),
            torch.full((rows,), topk, dtype=torch.int32),
        ]
    if chain:
        freqs = torch.zeros(8, 64, dtype=torch.float32)
        positions = torch.zeros(rows, dtype=torch.int64)
        kw = {
            "pdl": True,
            "narrow_combine": True,
            "q_rope": (freqs, positions),
            "kv_before_wait": True,
            "combine_entry_trigger": True,
            **kw,
        }
    return swapab.swapab_attention(q, *tail, max_rows=48, **kw)


ND = dict(NUM_WARPS=8, PV_ONE_ROUND=True, ROPE_SPLIT=True, PREP_BEFORE_WAIT=True)


def test_the_policy_takes_16_heads_at_1_to_12_rows_with_pdl():
    assert all(swapab.async_takes(rows, 16, True) for rows in range(1, 13))
    assert not swapab.async_takes(13, 16, True)
    assert not swapab.async_takes(6, 8, True)
    assert not swapab.async_takes(6, 16, False)


@pytest.mark.parametrize("rows", [1, 2, 5, 6])
def test_up_to_6_rows_a_row_runs_two_8_head_clusters_with_the_merge_pipe(
    launches, rows
):
    _call(rows)
    ((kind, (clusters, tiles, exchange), kw),) = launches
    assert kind == "cluster" and clusters == 2 * rows and tiles == 10
    assert kw["ASYNC_MERGE"] and kw["H"] == kw["HQ"] == 8 and kw["HG"] == 2
    assert kw["MERGE_PIPE"] and kw["SINK_EARLY"] and kw["ST"] == 16
    assert kw["num_warps"] == 8 and all(kw[k] == v for k, v in ND.items())
    # 11 mbarriers (stats + one per tile) in 96 bytes, one head's rows and pairs a tile
    assert exchange == 96 + 10 * (512 + 2) * 4


@pytest.mark.parametrize("rows", [7, 8, 10, 12])
def test_7_to_12_rows_merge_16_heads_a_cluster_two_a_cta(launches, rows):
    _call(rows)
    ((kind, (clusters, tiles, exchange), kw),) = launches
    assert kind == "cluster" and clusters == rows and tiles == 10
    assert kw["ASYNC_MERGE"] and kw["H"] == kw["HQ"] == 16 and kw["HG"] == 1
    assert not kw["MERGE_PIPE"] and not kw["SINK_EARLY"]
    assert exchange == 16 + 10 * 2 * (512 + 2) * 4


@pytest.mark.parametrize("rows", [30, 36, 48])
def test_the_window_alone_merges_in_the_kernel_from_30_rows(launches, rows):
    _call(rows, window_only=True)
    ((kind, (clusters, tiles, exchange), kw),) = launches
    assert kind == "cluster" and clusters == rows and tiles == 2
    assert kw["ASYNC_MERGE"] and kw["H"] == kw["HQ"] == 16 and kw["HG"] == 1
    # each CTA merges 8 of the 16 heads: no merge pipe, the sink at the merge
    assert not kw["MERGE_PIPE"] and not kw["SINK_EARLY"] and kw["ST"] == 2
    assert exchange == 16 + 2 * 8 * (512 + 2) * 4
    # the current launch: 4 warps, the compensated PV
    assert kw["num_warps"] == 4 and kw["COMPENSATE"] is True
    assert not set(ND) & set(kw)


@pytest.mark.parametrize(
    "rows, heads, chain, window",
    [
        (1, 16, True, 128),
        (6, 16, True, 128),
        (12, 16, True, 128),
        (13, 16, True, 128),
        (29, 16, True, 128),
        (6, 8, True, 128),
        (36, 16, False, 128),
        (6, 16, True, 192),
        (36, 16, True, 192),
    ],
)
def test_elsewhere_the_window_alone_keeps_the_combine(
    launches, rows, heads, chain, window
):
    _call(rows, heads=heads, chain=chain, window_only=True, window=window)
    (partial, combine) = launches
    assert partial[0] == "partial" and partial[1] == (rows, window // 64)
    assert "ASYNC_MERGE" not in partial[2] and combine[0] == "combine"


def test_the_window_merge_takes_16_heads_with_pdl_on_2_tiles():
    assert all(swapab.window_merge_takes(r, 16, True, 2) for r in range(30, 49))
    assert not any(swapab.window_merge_takes(r, 16, True, 2) for r in range(1, 30))
    assert not swapab.window_merge_takes(49, 16, True, 2)
    assert not swapab.window_merge_takes(36, 8, True, 2)
    assert not swapab.window_merge_takes(36, 16, False, 2)
    assert not swapab.window_merge_takes(36, 16, True, 3)
    assert not swapab.window_merge_takes(36, 16, True, 10)


@pytest.mark.parametrize("topk", [256, 576])
def test_another_tile_count_keeps_the_combine(launches, topk):
    _call(6, topk=topk)
    (partial, combine) = launches
    assert partial[0] == "partial" and partial[1] == (6, 2 + topk // 64)
    assert all(partial[2][k] == v for k, v in ND.items())
    assert "ASYNC_MERGE" not in partial[2] and combine[0] == "combine"


def test_without_the_narrow_combine_the_combine_kernel_runs(launches):
    _call(6, narrow_combine=False)
    (partial, combine) = launches
    assert partial[0] == "partial" and "ASYNC_MERGE" not in partial[2]
    assert combine[0] == "combine" and combine[2]["BD"] == 64


def test_without_kv_before_the_wait_nothing_is_staged_before_it(launches):
    _call(6, kv_before_wait=False)
    ((_, _, kw),) = launches
    assert kw["ASYNC_MERGE"] and "PREP_BEFORE_WAIT" not in kw


def test_cluster_merge_does_not_apply_where_the_policy_takes_it(launches):
    _call(6, cluster_merge=True)
    ((_, _, kw),) = launches
    assert kw["ASYNC_MERGE"] and "CLUSTER" not in kw


@pytest.mark.parametrize(
    "rows, heads, chain", [(13, 16, True), (24, 16, True), (6, 8, True), (6, 16, False)]
)
def test_elsewhere_the_launch_is_the_current_one(launches, rows, heads, chain):
    _call(rows, heads=heads, chain=chain)
    (partial, combine) = launches
    assert partial[0] == "partial" and partial[1] == (rows, 10)
    assert partial[2]["num_warps"] == 4
    assert not set(ND) & set(partial[2]) and "ASYNC_MERGE" not in partial[2]
    assert combine[0] == "combine"


def test_attention_tp8_keeps_its_cluster_merge(launches):
    _call(6, heads=8, cluster_merge=True)
    ((kind, (clusters, tiles, _), kw),) = launches
    assert kind == "cluster" and clusters == 6 and tiles == 10
    assert kw["CLUSTER"] and kw["HQ"] == 8 and kw["num_warps"] == 4
    assert "ASYNC_MERGE" not in kw and not set(ND) & set(kw)
