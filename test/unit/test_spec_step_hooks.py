# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The speculative step graph's hooks around SGLang's EAGLE v2 worker, on CPU.

* The verify's mamba checkpoint slots are built on the host before the step; the batch
  flag that tells SGLang's in-step ``prepare_mamba_track_for_verify`` to skip them lives
  for that one step only.
* STEP_GRAPH_CHAIN_VERIFY: with simulated acceptance and the post-verify graphs off, the
  verify gets a device-length provider, so it keeps the fused chain acceptance.
* With the post-verify graphs off, the forced lengths still come from SGLang's dedicated,
  server-seeded generator.
* The capture copy of the batch carries the static mamba track indices through
  ``state_track_metadata``: ``ScheduleBatch.mamba_track_indices`` is a read-only view.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import sglang.srt.speculative.spec_utils as spec_utils
import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.kv.track_slots import StateTrackMetadata

from sgl_nvidia_mega.spec_step import hooks, runner, switches
from sgl_nvidia_mega.spec_step.runner import MAMBA_TRACK_PREPARED_ATTR


class _Batch(SimpleNamespace):
    pass


def _decode_batch():
    return _Batch(
        forward_mode=SimpleNamespace(is_extend=lambda: False),
        is_extend_in_batch=False,
        seq_lens=SimpleNamespace(shape=(1,)),
    )


def _worker(replay_result):
    calls = []

    class _Runner:
        def try_replay(self, batch, on_publish, barrier, pp_proxy_tensors):
            setattr(batch, MAMBA_TRACK_PREPARED_ATTR, True)
            calls.append("replay")
            return replay_result

    worker = SimpleNamespace(
        step_cuda_graph_runner=_Runner(),
        activate_step_by_batch=lambda bs: calls.append(("activate", bs)),
        target_worker=SimpleNamespace(sampling_barrier=None),
    )
    return worker, calls


@pytest.mark.parametrize("replayed", [False, True])
def test_prepared_mamba_track_flag_lasts_one_step(replayed):
    worker, calls = _worker("graph" if replayed else None)
    batch = _decode_batch()

    def original(self, batch, on_publish, pp_proxy_tensors):
        assert getattr(
            batch, MAMBA_TRACK_PREPARED_ATTR, False
        )  # the regular step sees it
        calls.append("regular")
        return "regular"

    out = hooks.around_forward_batch_generation(original, worker, batch)
    assert out == ("graph" if replayed else "regular")
    assert calls == [("activate", 1), "replay"] + ([] if replayed else ["regular"])
    assert not hasattr(batch, MAMBA_TRACK_PREPARED_ATTR)


def test_prepare_mamba_track_hook_skips_only_prepared_batches():
    seen = []

    def original(batch):
        seen.append(batch)

    plain, prepared = _Batch(), _Batch(**{MAMBA_TRACK_PREPARED_ATTR: True})
    hooks.around_prepare_mamba_track_for_verify(original, plain)
    hooks.around_prepare_mamba_track_for_verify(original, prepared)
    assert seen == [plain]


def test_chain_verify_gets_a_device_length_provider(monkeypatch):
    monkeypatch.setattr(spec_utils, "SIMULATE_ACC_LEN", 3.6)
    hooks._DEVICE_SIM_LEN.clear()
    got = []

    def original(*args, **kwargs):
        got.append(kwargs)

    rng = object()
    hooks.around_accept_draft_tree(
        original, post_verify_graphs=None, simulated_acc_len_rng=rng
    )
    hooks.around_accept_draft_tree(
        original, post_verify_graphs=None, simulated_acc_len_rng=rng
    )
    first, second = (k["post_verify_graphs"] for k in got)
    assert (
        isinstance(first, hooks._DeviceSimLen) and first is second
    )  # one provider per generator

    graphs = object()
    hooks.around_accept_draft_tree(
        original, post_verify_graphs=graphs, simulated_acc_len_rng=rng
    )
    assert got[-1]["post_verify_graphs"] is graphs


def test_chain_verify_leaves_real_acceptance_alone(monkeypatch):
    monkeypatch.setattr(spec_utils, "SIMULATE_ACC_LEN", -1.0)
    got = []
    hooks.around_accept_draft_tree(lambda **kw: got.append(kw), post_verify_graphs=None)
    assert got[-1]["post_verify_graphs"] is None


def test_forced_lengths_use_the_server_seeded_generator(monkeypatch):
    monkeypatch.setattr(spec_utils, "SIMULATE_ACC_LEN", 3.6)
    monkeypatch.setattr(
        spec_utils, "simulated_acc_len_generator", lambda seed: ("gen", seed)
    )
    worker = SimpleNamespace(
        _simulated_acc_len_rng=None, target_worker=SimpleNamespace(random_seed=7)
    )
    hooks._ensure_simulated_acc_len_rng(worker)
    assert worker._simulated_acc_len_rng == ("gen", 7)
    kept = SimpleNamespace(
        _simulated_acc_len_rng="own", target_worker=SimpleNamespace(random_seed=7)
    )
    hooks._ensure_simulated_acc_len_rng(kept)
    assert kept._simulated_acc_len_rng == "own"


def test_switch_int_value(monkeypatch):
    name = switches.STEP_GRAPH_STATS_INTERVAL
    monkeypatch.delenv(name, raising=False)
    assert switches.int_value(name) == 0
    monkeypatch.setenv(name, "1000")
    assert switches.int_value(name) == 1000
    monkeypatch.setenv(name, "often")
    with pytest.raises(ValueError, match=name):
        switches.int_value(name)


class _TrackedBatch(SimpleNamespace):
    # ScheduleBatch's read-only view (asserted below).
    mamba_track_indices = property(lambda self: self.state_track_metadata.indices)


def test_capture_copy_carries_track_indices_through_the_record():
    view = ScheduleBatch.mamba_track_indices
    assert isinstance(view, property) and view.fset is None

    indices, mask = torch.tensor([3, 5]), torch.tensor([True, False])
    record = StateTrackMetadata(indices=indices, mask=mask)
    seq_lens = torch.tensor([17, 9])
    batch = _TrackedBatch(
        state_track_metadata=record,
        seq_lens=seq_lens,
        input_ids=torch.tensor([1]),
        out_cache_loc=torch.tensor([2]),
        spec_info=SimpleNamespace(),
        sampling_info=SimpleNamespace(),
    )
    step_tensors = [
        ("batch", "seq_lens", seq_lens),
        ("batch", "mamba_track_indices", indices),
    ]

    capture, names, static_copies = runner.EagleStepCudaGraphRunner._capture_batch(
        None, batch, step_tensors
    )

    assert names == [("batch", "seq_lens"), ("batch", "mamba_track_indices")]
    assert capture.seq_lens is static_copies[0]
    assert capture.mamba_track_indices is static_copies[1]
    assert torch.equal(static_copies[1], indices) and static_copies[1] is not indices
    assert capture.state_track_metadata.mask is mask  # the other fields are kept
    # The live batch and its record are untouched.
    assert batch.state_track_metadata is record and record.indices is indices
    assert capture.input_ids is None and capture.out_cache_loc is None
