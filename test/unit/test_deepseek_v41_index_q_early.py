# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""INDEX_Q_EARLY_TRIGGER on CPU: the plugin indexer asks SGLang's index-q pack
(``index_q_rope_pack_weights(..., early_trigger=True)``) to release its dependents at
entry only where the pairing holds: the installed SGLang's pack takes
``early_trigger`` (its signature), this arch's fused consumer reads the
query after its PDL wait (``reindex_select.READS_QUERY_AFTER_WAIT``), slot
attn_indexer_fused is on, and the layer's one reader of the query this step is that
consumer (a candidate consumer at the fused kernel's shapes). An older SGLang (or
another arch) keeps the exit trigger and the consumer's read order, and one log line
says which. The kernels and the race of the pairing are tested on GPU by the L0."""

import logging
import sys
import types
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.attention import indexer

ROPE = "sglang.kernels.ops.attention.dsv4.fp4_indexer_rope"
CAPTURE = "sglang.srt.model_executor.runner_utils.capture_mode"
SCORING = "sglang.srt.layers.attention.dsv4.v41_indexer.scoring"


def _plugin(fused=True):
    p = indexer.StepIndexer.__new__(indexer.StepIndexer)
    p.topk_blocks, p.stream, p.check = 2048, None, False
    p._served_rows, p._declined, p.compared, p.differ = set(), {}, 0, 0
    p._meta, p._serves, p._table = None, False, None
    p.fused, p._fused_logged, p._fused_now = fused, set(), False
    p._q_early = None
    return p


def _rope_module(monkeypatch, has, calls=None):
    """SGLang's fp4_indexer_rope as a stub: its pack with or without ``early_trigger``
    (an older SGLang's signature)."""
    m = types.ModuleType(ROPE)

    def run(head_weights, kw):
        if calls is not None:
            calls.append(kw)
        rows, heads = head_weights.shape
        return torch.zeros(rows * heads, 64), torch.zeros(rows * heads), head_weights

    if has:

        def pack(q, freqs, positions, head_weights, scale, *, early_trigger=False):
            return run(head_weights, {"early_trigger": True} if early_trigger else {})

    else:

        def pack(q, freqs, positions, head_weights, scale):
            return run(head_weights, {})

    m.index_q_rope_pack_weights = pack
    monkeypatch.setitem(sys.modules, ROPE, m)
    return m


def _reindex(monkeypatch, reads_after, why=""):
    ns = SimpleNamespace(WIDTH=16384, reason=lambda *a: why, reindex_select=mock.Mock())
    if reads_after:
        ns.READS_QUERY_AFTER_WAIT = True
    monkeypatch.setattr(indexer, "reindex_select", ns)
    return ns


@pytest.mark.parametrize(
    "has, reads_after, fused, want, says",
    [
        (True, True, True, True, "on (the fused consumer reads the query after"),
        (False, True, True, False, "off (installed SGLang predates"),
        (True, False, True, False, "off (this arch's fused consumer reads the query"),
        (True, True, False, False, "off (slot attn_indexer_fused is off)"),
    ],
)
def test_the_pairing_needs_sglangs_capability_and_the_consumers_contract(
    monkeypatch, caplog, has, reads_after, fused, want, says
):
    _rope_module(monkeypatch, has)
    _reindex(monkeypatch, reads_after)
    p = _plugin(fused)
    with caplog.at_level(logging.INFO, logger=indexer.logger.name):
        assert p.index_q_early() is want
        assert p.index_q_early() is want  # decided once
    lines = [r.getMessage() for r in caplog.records]
    lines = [line for line in lines if "INDEX_Q early" in line]
    assert len(lines) == 1 and says in lines[0]


@pytest.mark.parametrize("early", [False, True])
def test_the_pack_asks_for_the_early_trigger_only_when_paired(monkeypatch, early):
    calls = []
    _rope_module(monkeypatch, True, calls)
    attn = SimpleNamespace(
        freqs_cis=torch.zeros(8, 32, dtype=torch.complex64),
        indexer=SimpleNamespace(
            n_local_heads=32, index_head_dim=128, head_weight_scale=0.5
        ),
    )
    data = _plugin().pack(
        attn, torch.zeros(6, 32 * 128), torch.zeros(6, 32), torch.zeros(6), None, early
    )
    # without the pairing the call is the one an older SGLang takes
    assert calls == ([{"early_trigger": True}] if early else [{}])
    assert data.early is early


def _view(rows):
    out = torch.zeros(rows, 512, dtype=torch.int32)
    paged = SimpleNamespace(compressed_page_size=256)
    meta = SimpleNamespace(
        c1_indexer_metadata=paged,
        c2_indexer_metadata=paged,
        core_metadata=SimpleNamespace(sparse_page_indices=lambda r: out),
    )
    return SimpleNamespace(metadata=meta, kv_pool=SimpleNamespace(pool=None))


def _attn(source=False, consumer=True):
    return SimpleNamespace(
        compress_ratio=1,
        layer_id=9,
        indexer=SimpleNamespace(
            n_local_heads=32, is_candidate_source=source, uses_candidates=consumer
        ),
    )


@pytest.mark.parametrize(
    "attn, why, skip_layer, skip_filter, want",
    [
        (_attn(), "", False, False, True),  # a consumer at the fused kernel's shapes
        (_attn(), "more than 8 rows", False, False, False),  # the stock consumer
        (_attn(source=True, consumer=False), "", False, False, False),  # a source
        (_attn(consumer=False), "", False, False, False),  # a full top-k layer
        (_attn(), "", True, False, False),  # the layer's indexer is skipped
        (_attn(), "", False, True, False),  # no candidate filtering this capture
    ],
)
def test_only_the_fused_consumer_reads_an_early_query(
    monkeypatch, attn, why, skip_layer, skip_filter, want
):
    _rope_module(monkeypatch, True)
    rs = _reindex(monkeypatch, True, why)
    calls = []
    rs.reason = lambda *a: calls.append(a) or why
    scoring = types.ModuleType(SCORING)
    scoring.get_index_k_cache = lambda **kw: torch.zeros(4, 256, 1, 68)
    capture = types.ModuleType(CAPTURE)
    capture.skip_low_ratio_indexer = lambda ratio: skip_layer
    capture.skip_candidate_filtering = lambda: skip_filter
    with mock.patch.dict(sys.modules, {SCORING: scoring, CAPTURE: capture}):
        assert _plugin().query_early(attn, _view(6), 6) is want
    if calls:  # the consumer's own shapes: rows, width, k, page, heads
        assert calls == [(6, 2048 * 8, 512, 256, 32)]


@pytest.mark.parametrize("early", [False, True])
def test_the_fused_consumer_reads_an_early_query_after_its_wait(monkeypatch, early):
    rs = _reindex(monkeypatch, True)
    monkeypatch.setattr(indexer.arch, "directory", lambda: "sm107")
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(wait_event=lambda e: 0)
    )
    table = indexer.Table("blocks", "schedule", "phys", "valid", "ready")
    data = indexer.Query("q_fp4", "q_sf", "weights", None, early)
    indexer.StepIndexer._consume_fused(data, "k_cache", table, "out")
    kw = rs.reindex_select.call_args.kwargs
    assert kw["inputs_before_wait"] is True
    assert kw.get("query_after_wait", False) is early


def test_an_early_query_without_its_reader_is_refused(monkeypatch):
    """``topk`` and ``query_early`` decide from the same shapes; a divergence would
    leave an early-released query to a reader that may read it before its wait."""
    _reindex(monkeypatch, True, "more than 8 rows")
    p = _plugin()
    p._table = indexer.Table(torch.zeros(12, 2048), "s", "pb", "vl", "ready")
    data = indexer.Query(
        torch.zeros(12, 1, 32, 64),
        torch.zeros(12, 1, 32),
        torch.zeros(12, 32),
        None,
        True,
    )
    scoring = types.ModuleType(SCORING)
    scoring.get_index_k_cache = lambda **kw: torch.zeros(4, 256, 1, 68)
    capture = types.ModuleType(CAPTURE)
    capture.skip_low_ratio_indexer = lambda ratio: False
    capture.skip_candidate_filtering = lambda: False
    with (
        mock.patch.dict(sys.modules, {SCORING: scoring, CAPTURE: capture}),
        pytest.raises(AssertionError, match="INDEX_Q early without its reader"),
    ):
        p.topk(_attn(), data, None, _view(12))


@pytest.mark.parametrize(
    "flags, build, inputs",
    [
        ({}, False, 0),  # every input after the wait
        ({"inputs_before_wait": True}, False, 1),  # every input but the keys before it
        ({"inputs_before_wait": True, "query_after_wait": True}, True, 1),
        ({"query_after_wait": True}, False, 0),  # every input after it anyway
    ],
)
def test_the_launch_takes_the_query_after_wait_build(monkeypatch, flags, build, inputs):
    from sgl_nvidia_mega.deepseek_v41.sm107.attention import reindex_select as rs

    assert rs.READS_QUERY_AFTER_WAIT
    builds, launches = [], []
    monkeypatch.setattr(
        rs, "load_kernel", lambda index, *qaw: builds.append(qaw) or "kernel"
    )
    monkeypatch.setattr(rs, "_k_map", lambda k_cache: "map")
    monkeypatch.setattr(
        rs,
        "_launch",
        lambda kernel, grid, args, stream, cluster: launches.append(args),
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
    # the default build is loaded as before (``load_kernel(index)``)
    assert builds == [(True,) if build else ()]
    (args,) = launches
    assert args[-2].value == inputs


def test_an_older_sglang_keeps_the_exit_trigger_and_the_default_build(
    monkeypatch, caplog
):
    """The cross-repo fallback, end to end on CPU: SGLang's pack without
    ``early_trigger`` (an older SGLang). The plugin logs "off" once, the pack is
    called as before (no new keyword), and the fused consumer launches sm107's
    default build with the query read before its wait, as before."""
    from sgl_nvidia_mega.deepseek_v41.sm107.attention import reindex_select as rs

    calls = []
    _rope_module(monkeypatch, False, calls)
    monkeypatch.setattr(indexer, "reindex_select", rs)
    monkeypatch.setattr(indexer.arch, "directory", lambda: "sm107")
    builds, launches = [], []
    monkeypatch.setattr(
        rs, "load_kernel", lambda index, *qaw: builds.append(qaw) or "kernel"
    )
    monkeypatch.setattr(rs, "_k_map", lambda k_cache: "map")
    monkeypatch.setattr(
        rs,
        "_launch",
        lambda kernel, grid, args, stream, cluster: launches.append(args),
    )
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda: SimpleNamespace(cuda_stream=0, wait_event=lambda e: None),
    )
    rows = 6
    k_cache = torch.zeros(4, 256, 1, 68, dtype=torch.uint8)
    scoring = types.ModuleType(SCORING)
    scoring.get_index_k_cache = lambda **kw: k_cache
    capture = types.ModuleType(CAPTURE)
    capture.skip_low_ratio_indexer = lambda ratio: False
    capture.skip_candidate_filtering = lambda: False
    p = _plugin()
    with (
        caplog.at_level(logging.INFO, logger=indexer.logger.name),
        mock.patch.dict(sys.modules, {SCORING: scoring, CAPTURE: capture}),
    ):
        # a candidate consumer at the fused kernel's shapes: paired, it would be early
        early = p.query_early(_attn(), _view(rows), rows)
    lines = [r.getMessage() for r in caplog.records]
    lines = [line for line in lines if "INDEX_Q early" in line]
    assert early is False
    assert len(lines) == 1
    assert "off (installed SGLang predates the index-q early trigger)" in lines[0]

    attn = SimpleNamespace(
        freqs_cis=torch.zeros(8, 32, dtype=torch.complex64),
        indexer=SimpleNamespace(
            n_local_heads=32, index_head_dim=128, head_weight_scale=0.5
        ),
    )
    data = p.pack(
        attn,
        torch.zeros(rows, 32 * 128),
        torch.zeros(rows, 32),
        torch.zeros(rows),
        None,
        early,
    )
    assert calls == [{}] and data.early is False
    table = indexer.Table(
        "blocks",
        "schedule",
        torch.zeros(rows, 2048, dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
        "ready",
    )
    out = torch.zeros(rows, 512, dtype=torch.int32)
    indexer.StepIndexer._consume_fused(data, k_cache, table, out)
    # sm107's default build (``load_kernel(index)``), the query before the wait
    assert builds == [()]
    (args,) = launches
    assert args[-2].value == 1
