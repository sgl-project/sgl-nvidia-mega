# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The K3.1 DFlash round's round-4 levers on CPU, over the v2-draft round fakes of
test_kimi_k31_split_merge: SGLang's aux split around the accept (R4-C), the forward
metadata planned on a plan stream (R4-D). Each is switched by
SGLANG_NVIDIA_MEGAKERNEL_<lever> (default on) where SGLang binds it."""

import contextlib
import os
import sys
import types
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_kimi_k31_split_merge import K31DFlashRuntimeCorrectorDraft  # noqa: E402

# The corrector draft's sampled round, levers off (test_kimi_k31_split_merge).
STOCK_ORDER = [
    "prepare_block",
    "embed",
    "compact_lens",
    "compact_bound",
    "compact_rebuild",
    "forward_batch",
    "bind",
    "stage_sglang_sampler",
    "draft_forward",
    "prepare_verify",
    "verify",
    "is_deferred_shard",
    "gather",
    "adjust",
    "sglang_sampled_accept",
    "rank0_broadcast",
    "simulate",
    "kda_commit",
    "publish",
    "window_locs",
    "sglang_aux",
]


class K31DFlashRoundLevers(K31DFlashRuntimeCorrectorDraft):
    """An SGLang that binds the split aux, its aux on the side stream (the v9mk decode
    setup)."""

    EXTRA = K31DFlashRuntimeCorrectorDraft.EXTRA | {
        "aux_project",
        "aux_store",
    }
    vars().update(
        {
            name: None
            for name in dir(K31DFlashRuntimeCorrectorDraft)
            if name.startswith("test_")
        }
    )

    def setUp(self):
        super().setUp()
        log = self.calls.append
        self.bindings["aux_overlap"] = True
        self.projected, self.stored = [], []
        self.project_serves = True
        self.bindings["aux_project"] = lambda **kw: (
            log("aux_project") or self.projected.append(kw) or self.project_serves
        )
        self.bindings["aux_store"] = lambda **kw: (
            log("aux_store") or self.stored.append(kw)
        )
        env = patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)

    def _levers(self, **on):
        for name, value in on.items():
            os.environ[f"SGLANG_NVIDIA_MEGAKERNEL_{name}"] = "1" if value else "0"

    def test_the_levers_default_on_and_are_logged(self):
        with self.assertLogs(self.rt.logger, "INFO") as logs:
            runtime = self._runtime()
        self.assertEqual(runtime._levers, {"R4C": True, "R4D": True, "L4": True})
        self.assertIsNotNone(runtime._aux_project)
        # no plan stream on a CPU device
        self.assertIsNone(runtime._plan_stream)
        (line,) = [m for m in logs.output if "round levers" in m]
        self.assertIn("R4C aux split around the accept=True", line)

    def test_a_sampled_round_projects_beside_the_accept_and_stores_after_it(self):
        """R4-C: the projection right after the verify (L4 off), SGLang's sampled accept
        (which reads the gathered, adjusted logits), the broadcast and the commit, then
        the store of the committed rows with the corrector's window computed in SGLang's
        graph. (R5-B off: v11mk's order.)"""
        os.environ["SGLANG_NVIDIA_MEGAKERNEL_R5B"] = "0"
        self.addCleanup(os.environ.pop, "SGLANG_NVIDIA_MEGAKERNEL_R5B", None)
        self._levers(L4=False)
        runtime = self._runtime()
        del self.calls[:]
        batch = self._batch(need_top_p_sampling=True)
        draft_input = batch.spec_info
        out, published = self._round(runtime, batch)
        self.assertEqual(
            self.calls,
            [
                "prepare_block",
                "embed",
                "compact_lens",
                "compact_bound",
                "compact_rebuild",
                "forward_batch",
                "bind",
                "stage_sglang_sampler",
                "draft_forward",
                "prepare_verify",
                "verify",
                "aux_project",
                "is_deferred_shard",
                "gather",
                "adjust",
                "sglang_sampled_accept",
                "rank0_broadcast",
                "simulate",
                "kda_commit",
                "publish",
                "aux_store",
            ],
        )
        (proj,) = self.projected
        self.assertEqual(proj["bs"], 1)
        self.assertEqual(tuple(proj["positions"].shape), (self.BLOCK,))
        self.assertEqual(tuple(proj["target_hidden"].shape), (self.BLOCK, 4))
        (store,) = self.stored
        self.assertEqual(store["commit_lens"].tolist(), [3])
        self.assertEqual(store["corrector_req_pool_indices"].tolist(), [0])
        self.assertEqual(tuple(store["cache_loc_2d"].shape), (1, self.BLOCK))
        self.assertEqual(self.verify_locs, [])  # computed inside SGLang's store graph
        del draft_input
        self.assertEqual(out["side_stream_done"], "aux event")
        self.assertEqual([t.tolist() for t in published], [[11]])

    def test_l4_projects_once_the_sampling_kernel_is_queued(self):
        """L4 (default): the same projection, launched after SGLang's sampled accept
        and before the broadcast; nothing else in the round moves."""
        os.environ["SGLANG_NVIDIA_MEGAKERNEL_R5B"] = "0"
        self.addCleanup(os.environ.pop, "SGLANG_NVIDIA_MEGAKERNEL_R5B", None)
        runtime = self._runtime()
        del self.calls[:]
        out, published = self._round(runtime, self._batch(need_top_p_sampling=True))
        order = [c for c in self.calls if isinstance(c, str)]
        i = order.index("aux_project")
        self.assertEqual(
            order[i - 1 : i + 2],
            ["sglang_sampled_accept", "aux_project", "rank0_broadcast"],
        )
        self.assertEqual(order.count("aux_project"), 1)
        self.assertLess(order.index("aux_project"), order.index("aux_store"))
        (proj,) = self.projected
        self.assertEqual(tuple(proj["target_hidden"].shape), (self.BLOCK, 4))
        self.assertEqual(out["side_stream_done"], "aux event")

    def test_switched_off_each_lever_leaves_the_v5mk_round(self):
        self._levers(R4C=False, R4D=False, L4=False)
        runtime = self._runtime()
        self.assertIsNone(runtime._aux_project)
        del self.calls[:]
        self._round(runtime, self._batch(need_top_p_sampling=True))
        self.assertEqual(self.calls, STOCK_ORDER)

    def test_one_lever_off(self):
        self._levers(R4C=False)
        runtime = self._runtime()
        del self.calls[:]
        self._round(runtime, self._batch(need_top_p_sampling=True))
        self.assertNotIn("aux_project", self.calls)
        self.assertEqual(self.calls[-1], "sglang_aux")

    def test_a_projection_sglang_declines_appends_in_one_piece(self):
        self.project_serves = False
        runtime = self._runtime()
        del self.calls[:]
        self._round(runtime, self._batch(need_top_p_sampling=True))
        self.assertEqual(self.calls[-3:], ["publish", "window_locs", "sglang_aux"])
        self.assertNotIn("aux_store", self.calls)

    def test_without_the_side_stream_there_is_no_split(self):
        self.bindings["aux_overlap"] = False
        runtime = self._runtime()
        self.assertIsNone(runtime._aux_project)

    def test_a_greedy_round_projects_and_stores_too(self):
        os.environ["SGLANG_NVIDIA_MEGAKERNEL_R5B"] = "0"
        self.addCleanup(os.environ.pop, "SGLANG_NVIDIA_MEGAKERNEL_R5B", None)
        runtime = self._runtime()
        del self.calls[:]
        self._round(runtime, self._batch(is_all_greedy=True))
        self.assertIn("aux_project", self.calls)
        self.assertEqual(self.calls[-1], "aux_store")

    def test_r5b_stores_right_after_the_accept_beside_the_commit(self):
        """R5-B (default): the same store, launched right after the accept (it needs
        only the commit lengths), before the KDA commit and the publish."""
        runtime = self._runtime()
        self.assertEqual(runtime._r5b, frozenset({"store", "early"}))
        for batch in (
            self._batch(need_top_p_sampling=True),
            self._batch(is_all_greedy=True),
        ):
            del self.calls[:]
            out, _ = self._round(runtime, batch)
            calls = self.calls
            self.assertIn("aux_project", calls)
            self.assertEqual(calls.count("aux_store"), 1)
            self.assertLess(calls.index("aux_project"), calls.index("aux_store"))
            self.assertLess(calls.index("aux_store"), calls.index("kda_commit"))
            self.assertLess(calls.index("kda_commit"), calls.index("publish"))
            self.assertEqual(calls[-1], "publish")
            self.assertEqual(out["side_stream_done"], "aux event")

    def test_r5b_store_part_alone_keeps_the_store_after_the_commit(self):
        os.environ["SGLANG_NVIDIA_MEGAKERNEL_R5B"] = "store"
        self.addCleanup(os.environ.pop, "SGLANG_NVIDIA_MEGAKERNEL_R5B", None)
        runtime = self._runtime()
        del self.calls[:]
        self._round(runtime, self._batch(need_top_p_sampling=True))
        self.assertEqual(self.calls[-2:], ["publish", "aux_store"])


class _FakeStream:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def wait_stream(self, other):
        self.log(("wait_stream", self.name, other.name))

    def wait_event(self, event):
        self.log(("wait_event", self.name, event.name))


class _FakeEvent:
    count = 0

    def __init__(self):
        _FakeEvent.count += 1
        self.name = f"event{_FakeEvent.count}"

    def record(self, stream):
        pass


class K31DFlashRoundPlanStream(K31DFlashRoundLevers):
    """R4-D over fake CUDA streams: the draft's and the verify's metadata are planned
    on the plan stream behind the block's preparation; the draft replay waits for
    the draft's, the verify replay for the whole plan."""

    vars().update(
        {name: None for name in dir(K31DFlashRoundLevers) if name.startswith("test_")}
    )

    def test_the_round_plans_the_draft_and_the_verify_on_the_plan_stream(self):
        log = self.calls.append
        runtime = self._runtime()
        main = _FakeStream(log, "main")
        plan = runtime._plan_stream = _FakeStream(log, "plan")
        current = [main]

        @contextlib.contextmanager
        def on(stream):
            log(("on", stream.name))
            current.append(stream)
            try:
                yield
            finally:
                current.pop()
                log(("off", stream.name))

        graph_runner = types.SimpleNamespace(
            can_run_graph=lambda fb: True,
            load_batch=lambda fb: log("draft_load_batch"),
        )
        self.bindings["draft_model_runner"].decode_cuda_graph_runner = graph_runner
        # SGLang kept the draft runner's graph inputs private (plans_verify_beside_draft)
        self.assertTrue(runtime.plans_verify_beside_draft)
        self.bindings["draft_model_runner"].private_graph_inputs = True
        marked = []
        patches = [
            patch.object(torch.cuda, "current_stream", lambda device=None: current[-1]),
            patch.object(torch.cuda, "stream", on),
            patch.object(torch.cuda, "Event", _FakeEvent),
            patch.object(
                self.rt,
                "ForwardBatch",
                lambda **kw: (
                    log("forward_batch")
                    or types.SimpleNamespace(
                        mark_forward_metadata_ready=lambda: marked.append(1), **kw
                    )
                ),
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        _FakeEvent.count = 0
        del self.calls[:]
        self._round(runtime, self._batch(need_top_p_sampling=True))
        self.assertEqual(marked, [1])
        calls = self.calls
        start = calls.index(("wait_stream", "plan", "main"))
        self.assertEqual(
            calls[start : calls.index("verify") + 1],
            [
                ("wait_stream", "plan", "main"),
                ("on", "plan"),
                "draft_load_batch",
                "prepare_verify",
                ("off", "plan"),
                "stage_sglang_sampler",
                ("wait_event", "main", "event1"),
                "draft_forward",
                ("wait_stream", "main", "plan"),
                "verify",
            ],
        )
        self.assertIsNotNone(runtime._planned_prev)


class K31DFlashRoundPlanStreamSharedInputs(K31DFlashRoundPlanStream):
    """An SGLang that does not keep the draft runner's inputs private: the verify
    stays where it was (after the draft graph), only the draft is planned."""

    vars().update(
        {
            name: None
            for name in dir(K31DFlashRoundPlanStream)
            if name.startswith("test_")
        }
    )

    def test_only_the_draft_is_planned(self):
        log = self.calls.append
        runtime = self._runtime()
        main = _FakeStream(log, "main")
        runtime._plan_stream = _FakeStream(log, "plan")
        current = [main]

        @contextlib.contextmanager
        def on(stream):
            log(("on", stream.name))
            current.append(stream)
            try:
                yield
            finally:
                current.pop()
                log(("off", stream.name))

        self.bindings[
            "draft_model_runner"
        ].decode_cuda_graph_runner = types.SimpleNamespace(
            can_run_graph=lambda fb: True, load_batch=lambda fb: log("draft_load_batch")
        )
        patches = [
            patch.object(torch.cuda, "current_stream", lambda device=None: current[-1]),
            patch.object(torch.cuda, "stream", on),
            patch.object(torch.cuda, "Event", _FakeEvent),
            patch.object(
                self.rt,
                "ForwardBatch",
                lambda **kw: (
                    log("forward_batch")
                    or types.SimpleNamespace(
                        mark_forward_metadata_ready=lambda: None, **kw
                    )
                ),
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        _FakeEvent.count = 0
        del self.calls[:]
        self._round(runtime, self._batch(need_top_p_sampling=True))
        calls = self.calls
        start = calls.index(("wait_stream", "plan", "main"))
        self.assertEqual(
            calls[start : calls.index("verify") + 1],
            [
                ("wait_stream", "plan", "main"),
                ("on", "plan"),
                "draft_load_batch",
                ("off", "plan"),
                "stage_sglang_sampler",
                ("wait_event", "main", "event1"),
                "draft_forward",
                "prepare_verify",
                "verify",
            ],
        )
