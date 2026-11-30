# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 DFlash MK aux with a corrector: the aux graph computes the corrector window's ring
slots itself (``CorrectorContext.verify_locs`` captured inside the graph). Replayed over new inputs,
the window it writes equals the eager ``verify_locs`` + ``write`` reference, for committed lengths
0, 1 and the whole block, positions that cross the ring's span, a window shorter than the block, and
both ring layouts (plain and paged). The megakernel's draft aux is a stand-in that returns the
target hidden rows. Needs a CUDA GPU."""

import unittest
from types import SimpleNamespace

import torch

BLOCK = 8
BS = 3
BLOCKS, WIDTH = (
    2,
    4,
)  # the corrector's (blocks, kv width): one window row is BLOCKS x WIDTH


def cuda():
    return torch.cuda.is_available()


class _DraftAux:
    """The megakernel aux stand-in: the context is the target hidden rows."""

    def draft_aux(self, *, target_hidden, **_):
        return target_hidden


class _Corrector:
    def project_context(self, ctx):
        return (ctx * 2).view(ctx.shape[0], BLOCKS, WIDTH)


def _context(rows_per_req, page_size, req_rows, dev):
    from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
    from sglang.srt.speculative.domino_corrector import CorrectorContext

    ctx = CorrectorContext.__new__(CorrectorContext)
    ctx.ring = DFlashDraftKVRing(
        rows_per_req=rows_per_req,
        dcp_size=1,
        req_to_token_rows=req_rows,
        device=dev,
        window_left=rows_per_req - 1,
        dcp_rank=0,
        pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
        page_size=page_size,
    )
    ctx.kv = torch.zeros(
        (ctx.ring.sink_rows + req_rows * rows_per_req, BLOCKS, WIDTH), device=dev
    )
    return ctx


def _rounds(rows_per_req, dev):
    """(req_pool_indices, block start positions, committed lengths) per replayed round."""
    r = rows_per_req
    starts = [
        (
            r - 3,
            2 * r - 1,
            5,
        ),  # each block crosses a multiple of the span (the ring wraps)
        (3 * r - 4, 0, r + 2),
        (7, 5 * r - 8, 4 * r - 2),
        (2 * r, 2 * r + 3, 6 * r - 5),
    ]
    commits = [(0, 1, BLOCK), (BLOCK, 0, 1), (1, BLOCK, 0), (BLOCK, BLOCK, BLOCK)]
    # Paged floors: request 2 at 3, request 5 at 2; every position is at or above its floor.
    reqs = [(1, 5, 2), (5, 1, 2), (1, 2, 5), (2, 1, 5)]
    for s, c, q in zip(starts, commits, reqs):
        yield (
            torch.tensor(q, dtype=torch.int64, device=dev),
            torch.tensor(s, dtype=torch.int64, device=dev)[:, None]
            + torch.arange(BLOCK, device=dev),
            torch.tensor(c, dtype=torch.int32, device=dev),
        )


@unittest.skipUnless(cuda(), "needs a CUDA GPU")
class AuxCorrectorLocs(unittest.TestCase):
    def _check(self, rows_per_req, page_size):
        from sgl_nvidia_mega.kimi_k31.dflash.aux_graphs import AuxGraphs

        dev = torch.device("cuda", torch.cuda.current_device())
        req_rows = 6
        graph_ctx = _context(rows_per_req, page_size, req_rows, dev)
        eager_ctx = _context(rows_per_req, page_size, req_rows, dev)
        if page_size is not None:
            floors = torch.tensor([0, 0, 3, 0, 0, 2], dtype=torch.int32, device=dev)
            graph_ctx.ring.min_pos.copy_(floors)
            eager_ctx.ring.min_pos.copy_(floors)
        aux = AuxGraphs(
            megakernel_aux=_DraftAux(), draft_model=None, draft_kv_pool=None
        )
        aux._megakernel_aux_caches = []
        corrector = _Corrector()
        hidden = torch.empty(BS * BLOCK, BLOCKS * WIDTH, device=dev)
        cache_loc_2d = torch.zeros(BS, BLOCK, dtype=torch.int64, device=dev)
        g = torch.Generator(device=dev).manual_seed(0)
        for step, (req, positions, commit) in enumerate(_rounds(rows_per_req, dev)):
            hidden.copy_(torch.randn(hidden.shape, device=dev, generator=g))
            aux._append_target_hidden_megakernel(
                target_hidden=hidden,
                positions=positions.reshape(-1),
                cache_loc=cache_loc_2d.reshape(-1),
                cache_loc_2d=cache_loc_2d,
                commit_lens=commit,
                corrector=corrector,
                corrector_context=graph_ctx,
                req_pool_indices=req,
            )
            locs = eager_ctx.verify_locs(req, positions, commit)
            eager_ctx.write(locs, corrector.project_context(hidden))
            torch.cuda.synchronize()
            # Row 0 takes every row outside the window (verify_locs maps them to 0).
            self.assertTrue(
                torch.equal(graph_ctx.kv[1:], eager_ctx.kv[1:]),
                f"rows_per_req={rows_per_req} page={page_size} round {step}",
            )
        self.assertEqual(len(aux._megakernel_aux_graphs), 1)

    def test_plain_ring(self):
        self._check(16, None)

    def test_plain_ring_window_shorter_than_block(self):
        self._check(4, None)

    def test_paged_ring(self):
        self._check(16, 4)

    def test_paged_ring_window_shorter_than_block(self):
        self._check(4, 4)


if __name__ == "__main__":
    unittest.main()
