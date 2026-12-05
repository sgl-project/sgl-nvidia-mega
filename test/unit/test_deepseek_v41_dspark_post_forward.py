# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import unittest
from types import SimpleNamespace

import torch

from sgl_nvidia_mega.deepseek_v41.dspark import verify as dspark_verify


def _commit_reference(history, tokens, slots, commit, live_rows, gate):
    """Anchor + accepted drafts into each live row's history (gate open)."""
    if int(gate[0]) == 0:
        return
    n = history.shape[1]
    for r in range(slots.numel()):
        if int(live_rows[r]) == 0:
            continue
        s = int(slots[r])
        window = torch.cat([history[s], tokens[r].to(history.dtype)])
        c = int(commit[r])
        history[s] = window[c : c + n]


def _epilogue_for_accept(*, fused, bs, stride, history):
    epi = dspark_verify.VerifyEpilogue.__new__(dspark_verify.VerifyEpilogue)
    epi._draft_folds_static_commit_cache = False
    epi._folds_static_commit_cache = None
    z = lambda *shape, dtype: torch.zeros(*shape, dtype=dtype)
    epi.stride, epi.gamma, epi.max_bs = stride, stride - 1, bs
    epi.verify_lens_buf = torch.full((bs,), stride, dtype=torch.int64)
    epi.verify_lens_buf[-1] = 0  # a padded capture row
    epi.inject_gate_buf = torch.ones(1, dtype=torch.int32)
    epi.num_correct_drafts_buf = z(bs, dtype=torch.int64)
    epi.bonus_buf = z(bs, dtype=torch.int64)
    epi.cap_trim_lens_buf = z(bs, dtype=torch.int32)
    epi.accept_lens_buf = z(bs, dtype=torch.int32)
    epi.new_seq_lens_buf = z(bs, dtype=torch.int64)
    epi.out_tokens_buf = z(bs, stride, dtype=torch.int64)
    epi.gated_commit_lens_buf = z(bs, dtype=torch.int32)
    epi.block_accept_lens_buf = torch.full((bs,), -1, dtype=torch.int32)
    epi.simulated_num_correct_drafts = None
    epi.simulate_fold = False
    epi._fused_accept_tail = fused
    epi._accept_tail_logged = set()
    epi._tp_sync = SimpleNamespace(sync=lambda site, t: None, enabled=lambda s: False)
    epi.folds_engram_commit = False
    epi.static_io = {}
    epi._post_fold = False
    # No fused-norm pool: the epilogue returns right after the engram commit.
    epi.commit_ctx = SimpleNamespace(
        resolve_engram_hasher=lambda: SimpleNamespace(history=history),
        resolve_pool=lambda: object(),
    )
    return epi


def test_engram_history_fused_accept_tail_matches_unfused(monkeypatch):
    """fused accept tail returns only gated lengths; the in-graph engram
    commit must still see the ungated ones, so both accepts leave the same history."""
    monkeypatch.setattr(dspark_verify, "engram_commit_history", _commit_reference)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    bs, stride, vocab = 5, 6, 64
    g = torch.Generator().manual_seed(7)
    target = torch.randint(0, vocab, (bs, stride), generator=g)
    logits = torch.randn(bs * stride, vocab, generator=g)
    logits[torch.arange(bs * stride), target.reshape(-1)] += 100.0
    candidates = torch.empty(bs, stride, dtype=torch.int64)
    candidates[:, 0] = torch.randint(0, vocab, (bs,), generator=g)
    candidates[:, 1:] = target[:, :-1]
    for b, stop in enumerate([0, 2, 5, 3, 1]):  # first mismatch column per row
        if stop < stride - 1:
            candidates[b, 1 + stop] = (target[b, stop] + 1) % vocab
    fb = SimpleNamespace(
        batch_size=bs,
        input_ids=candidates.reshape(-1),
        seq_lens=torch.randint(10, 100, (bs,), generator=g),
        req_pool_indices=torch.tensor([4, 0, 6, 2, 1]),
        out_cache_loc=torch.zeros(bs * stride, dtype=torch.int64),
        positions=torch.zeros(bs * stride, dtype=torch.int64),
    )
    out = SimpleNamespace(next_token_logits=logits, hidden_states=None)
    base = torch.randint(0, vocab, (8, 3), generator=g, dtype=torch.int64)
    results = {}
    for fused in (False, True):
        history = base.clone()
        epi = _epilogue_for_accept(fused=fused, bs=bs, stride=stride, history=history)
        epi._static_epilogue(out, fb)
        results[fused] = (history, epi.block_accept_lens_buf.clone())
    assert torch.equal(results[True][0], results[False][0])
    assert not torch.equal(results[False][0], base)
    assert torch.equal(results[True][1], results[False][1])
    assert bool((results[True][1] > 0).all())


class TestInGraphBlockAcceptLens(unittest.TestCase):
    """The in-graph accept's block_accept_lens equals the worker's eager
    commit_lens + cap_trim_lens."""

    def test_matches_eager_sum(self):
        from sglang.srt.sampling.verify_accept import BlockAccept
        from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

        from sgl_nvidia_mega.deepseek_v41.dspark.verify import (
            build_block_accept,
        )

        bs, gamma = 4, 5
        tp_sync = type("S", (), {"sync": lambda self, site, t: None})()
        kw = dict(
            correct_len=torch.tensor([0, 2, 5, 3]),
            bonus=torch.tensor([7, 8, 9, 10]),
            cap_trim_lens=torch.tensor([0, 1, 0, 2], dtype=torch.int32),
            prefix_lens=torch.tensor([10, 20, 30, 40]),
            draft_tokens=torch.arange(bs * gamma).view(bs, gamma),
            gamma=gamma,
            verify_num_draft_tokens=gamma + 1,
            tp_sync=tp_sync,
            sync_site=list(SpecTpSyncSite)[0],
        )
        eager = build_block_accept(**kw)
        out = BlockAccept(
            num_correct_drafts=torch.zeros(bs, dtype=torch.int64),
            bonus_tokens=torch.zeros(bs, dtype=torch.int64),
            cap_trim_lens=torch.zeros(bs, dtype=torch.int32),
            accept_lens=torch.zeros(bs, dtype=torch.int32),
            new_seq_lens=torch.zeros(bs, dtype=torch.int64),
            tokens=torch.zeros(bs, gamma + 1, dtype=torch.int64),
        )
        block = torch.full((bs,), -1, dtype=torch.int32)
        build_block_accept(**kw, out=out, block_accept_lens_out=block)
        expected = eager.accept_lens + eager.cap_trim_lens
        self.assertTrue(torch.equal(block, expected.to(torch.int32)))
