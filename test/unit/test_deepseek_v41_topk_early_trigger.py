# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""TOPK_SMALL_EARLY_TRIGGER on CPU: the fused indexer consumer (slot attn_indexer_fused,
sm107/attention/reindex_select) lets its dependents launch right after its PDL wait on
sm107, and the launch maps its trigger flags to the kernel's placement (after the wait,
after the fenced write, or just before the write). Every dependent reads the selection
after its own wait (swap-AB's extra_after_wait on these layers); the kernel and that
pairing are tested on GPU by the L0."""

from types import SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.attention import indexer


@pytest.mark.parametrize("directory, early", [("sm107", True), ("sm103", None)])
def test_the_fused_consumer_releases_its_dependents_at_its_wait_on_sm107(
    monkeypatch, directory, early
):
    calls = []
    monkeypatch.setattr(
        indexer,
        "reindex_select",
        SimpleNamespace(reindex_select=lambda *a, **kw: calls.append((a, kw))),
    )
    monkeypatch.setattr(indexer.arch, "directory", lambda: directory)
    waits = []
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(wait_event=waits.append)
    )
    table = indexer.Table("blocks", "schedule", "phys", "valid", "ready")
    data = indexer.Query("q_fp4", "q_sf", "weights")
    indexer.StepIndexer._consume_fused(data, "k_cache", table, "out")
    ((args, kw),) = calls
    assert waits == ["ready"]
    assert args == ("q_fp4", "q_sf", "weights", "k_cache", "phys", "valid", "out", None)
    assert kw["inputs_before_wait"] is True
    assert kw.get("trigger_after_wait") is early


@pytest.mark.parametrize(
    "flags, mode",
    [
        ({}, 1),  # once written and fenced
        ({"trigger_after_write": False}, 0),  # just before the write
        ({"trigger_after_wait": True}, 2),  # right after the PDL wait
        ({"trigger_after_write": False, "trigger_after_wait": True}, 2),
    ],
)
def test_the_launch_places_the_trigger(monkeypatch, flags, mode):
    from sgl_nvidia_mega.deepseek_v41.sm107.attention import reindex_select as rs

    launches = []
    monkeypatch.setattr(rs, "load_kernel", lambda index: "kernel")
    monkeypatch.setattr(rs, "_k_map", lambda k_cache: "map")
    monkeypatch.setattr(
        rs,
        "_launch",
        lambda kernel, grid, args, stream, cluster: launches.append((grid, args)),
    )
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=0)
    )
    rows = 6
    rs.reindex_select(
        torch.zeros(rows, 1, 32, 64, dtype=torch.int8),
        torch.zeros(rows, 1, 32, dtype=torch.int32),
        torch.zeros(rows, 32),
        torch.zeros(4, 256, 1, 68, dtype=torch.uint8),
        torch.zeros(rows, 2048, dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
        torch.zeros(rows, 512, dtype=torch.int32),
        **flags,
    )
    ((grid, args),) = launches
    assert grid == (rs.CLUSTER, rows, 1)
    assert args[-1].value == mode
