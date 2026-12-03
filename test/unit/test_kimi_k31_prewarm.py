# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The K3.1 DFlash runtime's start-up pre-warm on CPU, over the v2-draft round fakes of
test_kimi_k31_round_levers (SGLang binds the split aux): a sampled round of each batch
size past the verify, largest first, in the round's order, that commits nothing."""

import os
import sys
import types
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_kimi_k31_round_levers import K31DFlashRoundLevers  # noqa: E402

# One sampled round past the verify (R5-B early store: right after the accept).
ROUND = [
    "ranks_in_step",
    "aux_project",
    "is_deferred_shard",
    "gather",
    # A pre-warm round has no batch, so its rehearsal skips the verify-logit adjust.
    "sglang_sampled_accept",
    "rank0_broadcast",
    "simulate",
    "aux_store",
    "kda_prewarm",
]


class K31DFlashPrewarm(K31DFlashRoundLevers):
    vars().update(
        {name: None for name in dir(K31DFlashRoundLevers) if name.startswith("test_")}
    )

    def setUp(self):
        super().setUp()
        log = self.calls.append
        self.kda_launches = []

        def kda_commit(**kw):
            log("kda_prewarm")
            self.kda_launches.append(kw)
            return True

        self.target.kda_commit = kda_commit
        from sgl_nvidia_mega.kimi_k31.dflash import commit

        self.dcp = False
        for target, name, value in (
            (commit.KdaCommit, "_kda_state_tensors", staticmethod(lambda s: {})),
            (commit, "mamba_track_grid", lambda page: 4 * page),
            (self.rt, "get_schedule", lambda: types.SimpleNamespace(page_size=64)),
            (
                self.rt,
                "get_parallel",
                lambda: types.SimpleNamespace(tp_rank=0, dcp_enabled=self.dcp),
            ),
        ):
            mocked = patch.object(target, name, value)
            mocked.start()
            self.addCleanup(mocked.stop)
        self.infos = []
        step = patch.object(
            self.rt, "_ranks_in_step", lambda device: log("ranks_in_step")
        )
        step.start()
        self.addCleanup(step.stop)

    def _sampling_info(self, bs):
        self.infos.append(bs)
        return self._batch(need_top_p_sampling=True, temperatures=torch.ones(bs, 1))
        # (the batch's sampling_info is what a round reads)

    def _prewarm(self, runtime, max_bs=8):
        hidden = []

        def target_hidden(rows):
            hidden.append(rows)
            return torch.zeros(rows, 4)

        out = runtime.prewarm(
            max_bs=max_bs,
            sampling_info=lambda bs: self._sampling_info(bs).sampling_info,
            target_hidden=target_hidden,
            draft_input="idle draft input",
        )
        return out, hidden

    def test_a_sampled_round_per_size_largest_first_in_the_rounds_order(self):
        runtime = self._runtime()
        del self.calls[:]
        out, hidden = self._prewarm(runtime)
        self.assertEqual(self.calls, ROUND * 8)
        self.assertEqual(self.infos, list(range(8, 0, -1)))
        self.assertEqual(hidden, [bs * self.BLOCK for bs in range(8, 0, -1)])
        self.assertEqual([kw["bs"] for kw in self.projected], list(range(8, 0, -1)))
        self.assertIn("sampled rounds at bs 1..8", out)
        self.assertIn("split aux at 8 sizes", out)
        self.assertIn("kda_commit=mk", out)

    def test_it_commits_nothing(self):
        """Every store and KDA launch has commit length 0; the KDA slots are padded."""
        runtime = self._runtime()
        self._prewarm(runtime)
        for store in self.stored:
            bs = store["commit_lens"].shape[0]
            self.assertEqual(store["commit_lens"].tolist(), [0] * bs)
            self.assertEqual(store["commit_lens"].dtype, torch.int32)
            # the corrector's window rows of request slot 0, as a round's int64 indices
            self.assertEqual(store["corrector_req_pool_indices"].tolist(), [0] * bs)
            self.assertEqual(store["corrector_req_pool_indices"].dtype, torch.int64)
            self.assertEqual(tuple(store["cache_loc_2d"].shape), (bs, self.BLOCK))
        self.assertEqual(len(self.kda_launches), 8)
        for kw in self.kda_launches:
            bs = kw["slots"].shape[0]
            self.assertEqual(kw["slots"].tolist(), [-1] * bs)
            self.assertEqual(kw["track_slots"].tolist(), [-1] * bs)
            self.assertEqual(kw["commit_lens"].tolist(), [0] * bs)
            self.assertEqual(kw["prefix_lens"].tolist(), [0] * bs)
            self.assertEqual(kw["track_interval"], 256)

    def test_the_accept_reads_the_correctors_q_layout(self):
        runtime = self._runtime()
        self._prewarm(runtime, max_bs=2)
        self.assertEqual(len(self.sampled), 2)
        for kw, bs in zip(self.sampled, (2, 1)):
            self.assertEqual(tuple(kw["candidate_ids"].shape), (bs, 7, 2048))
            self.assertEqual(kw["candidate_ids"].dtype, torch.int64)
            self.assertEqual(float(kw["q_rows"].min()), 1.0)
            self.assertEqual(kw["draft_input"], "idle draft input")
            self.assertTrue(kw["sampling_info"].need_top_p_sampling)

    def test_max_bs_bounds_the_sizes(self):
        runtime = self._runtime()
        self._prewarm(runtime, max_bs=3)
        self.assertEqual(self.infos, [3, 2, 1])

    def test_the_late_store_follows_the_commit_without_r5b_early(self):
        os.environ["SGLANG_NVIDIA_MEGAKERNEL_R5B"] = "store"
        self.addCleanup(os.environ.pop, "SGLANG_NVIDIA_MEGAKERNEL_R5B", None)
        runtime = self._runtime()
        del self.calls[:]
        self._prewarm(runtime, max_bs=1)
        self.assertEqual(
            self.calls[-2:], ["kda_prewarm", "aux_store"], msg=str(self.calls)
        )

    def test_without_the_split_the_round_has_no_aux_to_warm(self):
        """R4C off: SGLang's one-piece aux, which its own pre-warm captures."""
        self._levers(R4C=False)
        runtime = self._runtime()
        out, hidden = self._prewarm(runtime, max_bs=2)
        self.assertEqual(self.stored, [])
        self.assertEqual(self.projected, [])
        self.assertIn("split aux at 0 sizes", out)

    def test_a_kda_commit_on_sglang_launches_no_megakernel_commit(self):
        self.target.kda_commit_serves = lambda state: False
        runtime = self._runtime()
        out, _ = self._prewarm(runtime, max_bs=2)
        self.assertEqual(self.kda_launches, [])
        self.assertIn("kda_commit=-", out)

    def test_nothing_runs_where_no_round_runs_here(self):
        runtime = self._runtime()
        runtime._decline_all("a test reason")
        del self.calls[:]
        out, hidden = self._prewarm(runtime)
        self.assertIsNone(out)
        self.assertEqual(self.calls, [])
        self.assertEqual(hidden, [])

    def test_a_draft_without_q_runs_no_sampled_round(self):
        self.bindings["draft_sampler"].sampling_enabled = False
        runtime = self._runtime()
        del self.calls[:]
        out, _ = self._prewarm(runtime)
        self.assertIsNone(out)
        self.assertEqual(self.calls, [])

    def test_the_top_p_kernels_philox_offset_is_restored(self):
        runtime = self._runtime()
        counters = torch.tensor([0, 7, 0], dtype=torch.int32)
        from sgl_nvidia_mega.kimi_k31.dflash.topp_accept import TopPAcceptPhase

        phase = TopPAcceptPhase(
            types.SimpleNamespace(counters=counters),
            vocab=32,
            block_size=self.BLOCK,
            block_verification=True,
            tp_rank=0,
        )
        phase.serves = lambda *a, **kw: True

        def run(**kw):
            counters[1] += 3
            self.calls.append("topp")
            bs, block = kw["candidates"].shape
            # the rank-invariant phase also returns the committed block and its length
            return (
                torch.zeros(bs, dtype=torch.int32),
                torch.zeros(bs, dtype=torch.int64),
                torch.zeros((bs, block), dtype=torch.int64),
                torch.ones(bs, dtype=torch.int32),
            )

        phase.run = run
        runtime._topp_accept = phase
        del self.calls[:]
        out, _ = self._prewarm(runtime, max_bs=2)
        self.assertEqual(self.calls.count("topp"), 2)
        self.assertNotIn("sglang_sampled_accept", self.calls)
        self.assertEqual(counters.tolist(), [0, 7, 0])
        self.assertIn("accept=topp", out)

    def test_a_window_ring_store_gets_the_rings_own_locations(self):
        """The ring's block_locs give the store's ring locations (their dtype keys
        SGLang's static store inputs, so they must be the round's)."""
        runtime = self._runtime()
        asked = []

        def block_locs(req_pool_indices, positions, block):
            asked.append((req_pool_indices.tolist(), positions.shape[0], block))
            return torch.zeros(positions.shape[0], dtype=torch.int32)

        runtime._window_ring = types.SimpleNamespace(block_locs=block_locs)
        self._prewarm(runtime, max_bs=2)
        self.assertEqual(
            asked, [([0, 0], 2 * self.BLOCK, self.BLOCK), ([0], self.BLOCK, self.BLOCK)]
        )
        for store in self.stored:
            self.assertEqual(store["ring_cache_loc"].dtype, torch.int32)

    def test_the_ranks_meet_before_each_rounds_broadcast(self):
        """No verify runs here: each round's rank sync precedes its rank-0 broadcast, so
        rank 0 cannot publish a round another rank has not reached."""
        runtime = self._runtime()
        del self.calls[:]
        self._prewarm(runtime, max_bs=3)
        steps = [i for i, c in enumerate(self.calls) if c == "ranks_in_step"]
        bcasts = [i for i, c in enumerate(self.calls) if c == "rank0_broadcast"]
        self.assertEqual(len(steps), 3)
        self.assertEqual(len(bcasts), 3)
        for k in range(3):
            self.assertLess(steps[k], bcasts[k])
            if k:
                self.assertLess(bcasts[k - 1], steps[k])

    def test_under_dcp_the_commit_compiles_for_the_allocators_page(self):
        """The radix tree pages at the KV allocator's DCP-widened page (built after the
        pre-warm); the KDA commit's track interval, which keys its compile, follows it."""
        self.dcp = True
        self.bindings[
            "target_worker"
        ].model_runner.token_to_kv_pool_allocator = types.SimpleNamespace(page_size=512)
        runtime = self._runtime()
        self._prewarm(runtime, max_bs=1)
        (kw,) = self.kda_launches
        self.assertEqual(kw["track_interval"], 4 * 512)


class RanksInStep(K31DFlashRoundLevers):
    """_ranks_in_step: one TP all-reduce on the group's device group; none at TP 1."""

    vars().update(
        {name: None for name in dir(K31DFlashRoundLevers) if name.startswith("test_")}
    )

    def test_an_all_reduce_on_the_tp_device_group(self):
        done = []
        for size in (1, 8):
            group = types.SimpleNamespace(world_size=size, device_group=f"tp{size}")
            with (
                patch.object(
                    self.rt,
                    "get_parallel",
                    lambda: types.SimpleNamespace(tp_group=group),
                ),
                patch.object(
                    torch.distributed,
                    "all_reduce",
                    lambda t, group=None: done.append((tuple(t.shape), group)),
                ),
            ):
                self.rt._ranks_in_step("cpu")
        self.assertEqual(done, [((1,), "tp8")])
