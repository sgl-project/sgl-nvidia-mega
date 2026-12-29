# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The step graph's replay prelude, seq-lens publish and output ring.

* STEP_GRAPH_FUSED_PRELUDE: one draw of the simulated length per replay, whichever
  launch writes it; a deferred track-slot gather is either made by the prelude launch
  (into the static input and the live tensor) or run before anything else.
* STEP_GRAPH_PUBLISH_IN_GRAPH: a step publishes into the FutureMap only when the
  scheduler's publish is the plain seq-lens publish at the batch's indices.
* STEP_GRAPH_RING_COMMIT_ONE_LAUNCH: the ring commit writes what index_copy_ and the
  slot update write (GPU only).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import sglang.kernels.ops.memory.small_copy as small_copy
import sglang.srt.managers.overlap_utils as overlap_utils
import torch

from sgl_nvidia_mega.spec_step import runner as runner_mod
from sgl_nvidia_mega.spec_step.runner import EagleStepCudaGraphRunner


def _runner(pending=None):
    runner = EagleStepCudaGraphRunner.__new__(EagleStepCudaGraphRunner)
    runner._small_copy = lambda dsts, srcs: True
    runner._pending_track_gather = pending
    return runner


class _Pending(SimpleNamespace):
    def run(self):
        self.calls.append("gather")


def _step(n):
    return SimpleNamespace(
        static_inputs=[torch.zeros(2, dtype=torch.int64) for _ in range(n)],
        sim_accept_len=torch.zeros(1, dtype=torch.int32),
        sim_draw_args=(3.5, "match-expected", 6, None),
    )


@pytest.fixture
def draws(monkeypatch):
    calls = []

    def draw(step):
        calls.append("draw")
        return 4

    monkeypatch.setattr(
        EagleStepCudaGraphRunner, "_draw_simulated_accept_len", staticmethod(draw)
    )
    return calls


def test_prelude_makes_the_deferred_gather(monkeypatch, draws):
    step = _step(3)
    live = [torch.ones(2, dtype=torch.int64) for _ in range(3)]
    pending = _Pending(
        out=live[1], mapping="m", req_pool_indices="r", positions=[1, 2], calls=draws
    )
    seen = []

    def fused(dsts, srcs, int_dsts, int_values, gather=None):
        seen.append((dsts, srcs, int_values, gather))
        return True

    monkeypatch.setattr(small_copy, "try_small_copy_with_host_ints", fused)
    runner = _runner(pending)
    assert runner._fused_prelude(step, live) == "prelude_track_gather"
    assert runner._pending_track_gather is None
    assert draws == ["draw"]
    (dsts, srcs, values, gather) = seen[0]
    assert dsts == [step.static_inputs[0], step.static_inputs[2]]
    assert srcs == [live[0], live[2]]
    assert values == ((4,),)
    assert gather[:3] == ("m", "r", [1, 2])
    assert gather[3][0] is step.static_inputs[1] and gather[3][1] is live[1]


def test_refused_prelude_runs_the_gather_first(monkeypatch, draws):
    step = _step(2)
    live = [torch.ones(2, dtype=torch.int64) for _ in range(2)]
    pending = _Pending(
        out=live[0], mapping="m", req_pool_indices="r", positions=[0], calls=draws
    )

    def fused(dsts, srcs, int_dsts, int_values, gather=None):
        draws.append("fused with gather" if gather else "fused")
        return gather is None

    monkeypatch.setattr(small_copy, "try_small_copy_with_host_ints", fused)
    runner = _runner(pending)
    assert runner._fused_prelude(step, live) == "prelude"
    # One draw; the gather runs before the launch that copies its output.
    assert draws == ["draw", "fused with gather", "gather", "fused"]
    assert runner._pending_track_gather is None


def test_unfused_prelude_copies_then_writes_the_length(monkeypatch, draws):
    step = _step(2)
    live = [torch.ones(2, dtype=torch.int64) for _ in range(2)]
    monkeypatch.setattr(
        small_copy, "try_small_copy_with_host_ints", lambda *a, **k: False
    )
    monkeypatch.setattr(
        runner_mod,
        "_copy_step_inputs",
        lambda static_inputs, lives, copy: draws.append("copy") or "fused",
    )
    monkeypatch.setattr(
        small_copy, "write_host_ints", lambda dsts, values: draws.append(values)
    )
    assert _runner()._fused_prelude(step, live) == "fused"
    assert draws == ["draw", "copy", ((4,),)]


def test_publish_target(monkeypatch):
    fm, other = object(), object()
    batch = SimpleNamespace(req_pool_indices=torch.zeros(1))
    targets = {
        "plain": (fm, batch.req_pool_indices),
        "other indices": (fm, torch.zeros(1)),
        "relay": None,
    }
    monkeypatch.setattr(overlap_utils, "seq_lens_only_publish", targets.get)
    runner = _runner()
    assert runner._seq_lens_publish_map("plain", batch) is fm
    assert runner._seq_lens_publish_map("other indices", batch) is None
    assert runner._seq_lens_publish_map("relay", batch) is None
    assert runner._publishes_into(fm, "plain", batch)
    assert not runner._publishes_into(other, "plain", batch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_ring_commit_matches_index_copy():
    from sgl_nvidia_mega.spec_step.ops import commit_output_ring

    size = runner_mod._OUTPUT_RING_SIZE
    rings = [
        torch.full((size, 6), -1, dtype=torch.int32, device="cuda"),
        torch.full((size, 1), -1, dtype=torch.int32, device="cuda"),
    ]
    ref = [r.clone() for r in rings]
    slot = torch.zeros(1, dtype=torch.int64, device="cuda")
    ref_slot = slot.clone()
    graph = torch.cuda.CUDAGraph()
    tokens = torch.zeros(6, dtype=torch.int32, device="cuda")
    accept = torch.zeros(1, dtype=torch.int32, device="cuda")
    with torch.cuda.graph(graph):
        assert commit_output_ring(rings[0], rings[1], slot, tokens, accept)
    for step in range(2 * size + 1):
        tokens.copy_(torch.arange(6, device="cuda") + 10 * step)
        accept.fill_(step)
        graph.replay()
        ref[0].index_copy_(0, ref_slot, tokens[None])
        ref[1].index_copy_(0, ref_slot, accept[None])
        ref_slot.add_(1).remainder_(size)
        assert torch.equal(rings[0], ref[0]) and torch.equal(rings[1], ref[1])
        assert torch.equal(slot, ref_slot)
