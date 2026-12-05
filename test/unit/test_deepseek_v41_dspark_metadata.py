# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU coverage of captured snapshots, phase order, joins and relay ownership."""

import gc
import weakref
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

host = pytest.importorskip("sglang.srt.kernel_plugins.nvidia.dspark_runtime_binding")
if not hasattr(host, "GraphMetadataView"):
    pytest.skip("SGLang has no DSpark metadata phase view", allow_module_level=True)

from sgl_nvidia_mega.deepseek_v41.dspark import metadata
from sgl_nvidia_mega.deepseek_v41.dspark.runtime import DSparkRuntime
from sgl_nvidia_mega.deepseek_v41.dspark.sampling_accept_graph import (
    DsparkSamplingAcceptGraph,
)
from sgl_nvidia_mega.deepseek_v41.dspark.verify import VerifyEpilogue


class Snapshot:
    def __init__(self):
        self.core_attn_metadata = NS(swa_out_cache_loc=None)
        self.indexer_metadata = self.c1_indexer_metadata = self.c2_indexer_metadata = (
            None
        )

    def copy_(self, other):
        self.core_attn_metadata = other.core_attn_metadata


def _phase(monkeypatch):
    monkeypatch.setattr(
        metadata, "read_ragged_verify_mode", lambda: metadata.RaggedVerifyMode.STATIC
    )
    monkeypatch.setattr(metadata, "get_parallel", lambda: NS(attn_cp_size=1))
    backend = NS(
        max_kv_len=8192,
        is_draft_runner=False,
        needs_cpu_seq_lens=False,
        trtllm_attn=False,
        online_c128_mtp=NS(enabled=lambda: False, state_slot_offset=lambda: 0),
        token_to_kv_pool=NS(
            request_window=None,
            swa_req_ring_size=None,
            translate_loc_from_full_to_swa=lambda x: x + 100,
        ),
        init_forward_metadata_target_verify=lambda **kw: kw,
        make_forward_metadata_from_raw_verify=lambda **kw: Snapshot(),
        forward_metadata=None,
        tail_forward_metadata=object(),
    )
    fb = NS(
        seq_lens=torch.tensor([3, 5]),
        req_pool_indices=torch.tensor([1, 2]),
        out_cache_loc=torch.arange(6),
        positions=torch.arange(6),
        seq_lens_cpu=None,
    )
    state = NS(
        device="cpu", host_metadata=False, targets={}, target_buckets={}, early=None
    )
    adapter = metadata.TargetMetadataAdapter(state)

    def install(snapshot, *, tail_metadata=None):
        backend.forward_metadata = snapshot
        backend.tail_forward_metadata = tail_metadata

    view = NS(
        attention_variant="candidate_filtered",
        padded_bs=2,
        raw_bs=2,
        captured_req_width=3,
        buffers=NS(out_cache_loc=torch.arange(12) + 20),
        record_metadata_done=Mock(),
        build_replay_view=lambda: NS(**vars(fb)),
    )
    phase = host.GraphMetadataPhase(
        host.GraphKey(1, "target", ("size", 2)), backend, fb, install, view
    )
    return state, adapter, phase


def test_capture_uses_its_actual_backend_and_restores_full_after_warmup(monkeypatch):
    state, adapter, phase = _phase(monkeypatch)
    stock = Mock(side_effect=AssertionError("early capture repeated stock prep"))
    adapter.capture(phase, stock)
    captured = phase.backend.forward_metadata
    assert captured is adapter._captured
    assert phase.backend.tail_forward_metadata is None

    def warmup():
        phase.backend.forward_metadata = "raw restored by stock"

    adapter.post_warmup(phase, warmup)
    assert phase.backend.forward_metadata is captured
    adapter.record(phase, stock)
    phase.runner.record_metadata_done.assert_called_once()
    stock.assert_not_called()


def test_refresh_preserves_the_captured_swa_tensor_address(monkeypatch):
    _, adapter, phase = _phase(monkeypatch)
    adapter.capture(phase, Mock())
    captured = adapter._captured
    swa = captured.core_attn_metadata.swa_out_cache_loc
    address = swa.data_ptr()
    adapter._install_early_verify_metadata({}, torch.arange(6) + 17)
    assert adapter._captured is captured
    assert captured.core_attn_metadata.swa_out_cache_loc is swa
    assert swa.data_ptr() == address
    assert torch.equal(swa, torch.arange(6, dtype=torch.int32) + 117)


def test_replay_defers_metadata_until_after_input_fill(monkeypatch):
    _, adapter, phase = _phase(monkeypatch)
    adapter.capture(phase, Mock())
    reads = []

    def run(builder, fb, key):
        reads.append(fb.seq_lens.clone())
        builder.forward_metadata = adapter._captured

    adapter.glue = NS(is_captured=lambda key: False, run=run)
    result = adapter.replay_prepare(phase, Mock(side_effect=AssertionError("stock")))
    assert reads == []
    phase.forward_batch.seq_lens.add_(9)
    result.prepare_metadata()
    assert torch.equal(reads[0], torch.tensor([12, 14]))


@pytest.mark.parametrize("early_variant", [False, True])
def test_uncaptured_glue_uses_registry_cache_location_storage(
    monkeypatch, early_variant
):
    _, adapter, phase = _phase(monkeypatch)
    phase.runner.attention_variant = (
        "candidate_filtered" if early_variant else "default"
    )
    phase.runner.raw_bs = 1
    adapter.capture(phase, lambda: phase.install_metadata(Snapshot()))
    live = phase.forward_batch.out_cache_loc
    num_tokens = phase.runner.padded_bs * phase.runner.captured_req_width
    static = phase.runner.buffers.out_cache_loc[:num_tokens]
    addresses = {}

    def record_storage(stage, out_cache_loc):
        addresses[stage] = (out_cache_loc.data_ptr(), out_cache_loc.shape)

    def run(builder, fb, key):
        record_storage("glue", fb.out_cache_loc)
        builder.init_forward_metadata_out_graph(fb)

    if early_variant:

        def prepare_verify(**kwargs):
            record_storage("builder", kwargs["out_cache_loc"])
            return {}

        install = adapter._install_early_verify_metadata

        def install_verify(raw_metadata, out_cache_loc):
            record_storage("install", out_cache_loc)
            install(raw_metadata, out_cache_loc)

        phase.backend.init_forward_metadata_target_verify = prepare_verify
        monkeypatch.setattr(adapter, "_install_early_verify_metadata", install_verify)
    else:

        def prepare_metadata(fb):
            record_storage("builder", fb.out_cache_loc)
            phase.backend.forward_metadata = Snapshot()

        phase.backend.init_forward_metadata_out_graph = prepare_metadata

    adapter.glue = NS(is_captured=lambda key: False, run=run)
    adapter.replay_prepare(
        phase, Mock(side_effect=AssertionError("stock"))
    ).prepare_metadata()

    stages = ("glue", "builder", "install") if early_variant else ("glue", "builder")
    assert addresses == {stage: (static.data_ptr(), static.shape) for stage in stages}
    assert static.data_ptr() != live.data_ptr()
    assert phase.forward_batch.out_cache_loc is live
    if early_variant:
        assert torch.equal(
            adapter._captured.core_attn_metadata.swa_out_cache_loc,
            (static + 100).to(torch.int32),
        )


def test_taken_early_stage_skips_only_its_four_slots(monkeypatch):
    state, adapter, phase = _phase(monkeypatch)
    adapter.capture(phase, Mock())
    state.early = NS(take=Mock(return_value=True), discard=Mock())
    adapter.glue = NS(is_captured=lambda key: True, reinstall=Mock())
    result = adapter.replay_prepare(phase, Mock())
    assert result.metadata_ready and result.early_staged
    assert result.skip_slots == metadata.STAGED_SLOTS
    assert result.prepare_metadata is None
    state.early.take.assert_called_once_with(
        key=phase.key, forward_batch=phase.forward_batch
    )
    state.early.discard.assert_not_called()


def test_mismatched_early_stage_is_discarded_before_refill(monkeypatch):
    state, adapter, phase = _phase(monkeypatch)
    adapter.capture(phase, Mock())
    state.early = NS(take=Mock(), discard=Mock())
    adapter.glue = NS(is_captured=lambda key: False)
    result = adapter.replay_prepare(phase, Mock())
    assert not result.metadata_ready
    assert not result.skip_slots
    assert result.prepare_metadata is not None
    state.early.discard.assert_called_once()


def test_post_fold_scatter_uses_the_explicit_lease():
    epi = VerifyEpilogue.__new__(VerifyEpilogue)
    relay = NS(new_seq_lens=torch.full((5,), -1), output_tokens=torch.full((5,), -1))
    epi.future_relay = relay
    epi.new_seq_lens_buf = torch.tensor([8, 12])
    epi.bonus_buf = torch.tensor([21, 22])
    epi._scatter_future_relay(torch.tensor([3, 1]), 2)
    assert relay.new_seq_lens.tolist() == [-1, 12, -1, 8, -1]
    assert relay.output_tokens.tolist() == [-1, 22, -1, 21, -1]


def test_a_draft_without_the_join_offer_keeps_its_own_forward(monkeypatch):
    monkeypatch.setattr(
        metadata, "create_dsv41_candidate_graph_variants", lambda *a: None
    )
    draft = object()
    state = metadata.MetadataState(
        device="cpu",
        target_runner=object(),
        draft_built=draft,
        captured_req_width=3,
        unified_kv=False,
        host_metadata=False,
    )
    assert state.draft_built is draft
    assert state.draft_fork is None
    assert state.inputs_ready is None


def test_recapture_releases_old_runner_buffers_and_keeps_live_graphs(monkeypatch):
    from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
        release_decode_cuda_graph,
    )
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )

    class CpuGraph:
        def __init__(self, source, output):
            self.source, self.output = source, output

        def replay(self):
            self.output.copy_(self.source)

    _, _, template = _phase(monkeypatch)
    state = object.__new__(metadata.MetadataState)
    state.device, state.host_metadata, state.early = "cpu", False, None
    state.targets, state.target_buckets = {}, {}
    obj = object.__new__(DSparkRuntime)
    obj._metadata = state
    obj.graph_owners = owners = host.GraphOwnerRegistry()
    epi = object.__new__(VerifyEpilogue)
    epi.stride, epi.static_io, epi.future_relay = 3, {}, object()
    epi.inject_gate_buf = torch.ones(1, dtype=torch.int32)
    epi.run_static = lambda *a, **kw: False
    obj._verify_epilogue = epi
    region = obj._sampling_accept_graph = DsparkSamplingAcceptGraph(
        epilogue=epi,
        resolve_draft_sampler=lambda: None,
        tp_sync=None,
        block_verification=False,
        device="cpu",
    )
    owners.set_owner_factory("target", obj._target_owner)

    def capture(bs, value):
        runner = object.__new__(DecodeCudaGraphRunner)
        runner.model_runner = NS(is_draft_worker=False)
        runner._dspark_graph_owners = owners
        runner.captured_req_width = 3
        runner.buffers = NS(out_cache_loc=torch.full((bs * 3 + 6,), value))
        runner.buffer_registry = object()
        backend = runner.backend = object.__new__(FullCudaGraphBackend)
        backend._cuda_graph_runner = runner
        backend._graphs, backend._outputs, backend._capture_inputs = {}, {}, {}
        backend._output_buffer = backend._pool = None
        key = runner._dspark_graph_key(bs)
        fb = NS(
            batch_size=bs,
            input_ids=torch.zeros(bs * 3, dtype=torch.int64),
            seq_lens=torch.ones(bs, dtype=torch.int64),
            req_pool_indices=torch.arange(bs),
            out_cache_loc=runner.buffers.out_cache_loc[: bs * 3],
            positions=torch.arange(bs * 3),
            seq_lens_cpu=None,
        )
        view = runner._graph_metadata_view(
            fb,
            raw_bs=bs,
            bs=bs,
            num_tokens=bs * 3,
            attention_variant="candidate_filtered",
            in_capture=True,
        )
        phase = runner._graph_metadata_phase(key, template.backend, fb, view)
        adapter = owners.select(key).metadata
        adapter.capture(phase, lambda: None)
        output = NS(
            next_token_logits=torch.zeros(bs * 3, 4),
            hidden_states=torch.full((bs * 3, 4), float(value)),
        )
        with monkeypatch.context() as capturing:
            capturing.setattr(torch.cuda, "is_available", lambda: True)
            capturing.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            epi._static_epilogue(output, fb)
        owners.captured(key, output.hidden_states)
        backend._outputs[key] = output
        backend._capture_inputs[key] = fb
        seen = torch.zeros_like(fb.out_cache_loc)
        adapter.glue._states[key] = {
            "graph": CpuGraph(fb.out_cache_loc, seen),
            "meta": [(adapter._builder, adapter._captured)],
        }
        region_key = (
            bs,
            output.next_token_logits.data_ptr(),
            output.hidden_states.data_ptr(),
            0,
            0,
        )
        region._warmed_up.add(region_key)
        region._graphs[region_key] = CpuGraph(fb.out_cache_loc, seen)
        refs = (
            weakref.ref(runner),
            weakref.ref(runner.buffers.out_cache_loc),
            weakref.ref(output.hidden_states),
        )
        return runner, key, refs, seen

    other, other_key, other_refs, other_seen = capture(4, 19)
    old, old_key, old_refs, _ = capture(2, 1)
    retired = []
    for value in (2, 3, 4):
        new, key, refs, seen = capture(2, value)
        assert len(state.target_buckets[(2, "candidate_filtered")]) == 2
        release_decode_cuda_graph(decode_runner=old, eager_runner=object())
        retired.append(old_refs)
        del old
        gc.collect()
        assert all(ref() is None for generation in retired for ref in generation), (
            "retired runner, private inputs or hidden output is still retained"
        )
        assert old_key not in state.targets
        assert not owners.can_replay(old_key, owner="plugin")
        assert len(state.target_buckets[(2, "candidate_filtered")]) == 1

        owners.reset()  # Flushing requests must keep both runners' live graphs.
        assert owners.can_replay(key, owner="plugin")
        assert owners.can_replay(other_key, owner="plugin")
        state.targets[key].glue.replay(key)
        state.targets[other_key].glue.replay(other_key)
        assert seen.tolist() == [value] * 6
        assert other_seen.tolist() == [19] * 12
        seen.zero_()
        other_seen.zero_()
        for graph in region._graphs.values():
            graph.replay()
        del graph
        assert seen.tolist() == [value] * 6
        assert other_seen.tolist() == [19] * 12
        assert all(ref() is not None for ref in other_refs)
        assert len(epi.static_io) == len(region._graphs) == len(region._warmed_up) == 2
        old, old_key, old_refs = new, key, refs
        del new

    release_decode_cuda_graph(decode_runner=old, eager_runner=object())
    release_decode_cuda_graph(decode_runner=other, eager_runner=object())
    del old, other
    gc.collect()
    assert all(ref() is None for ref in (*old_refs, *other_refs))
    assert not state.targets and not state.target_buckets
    assert not epi.static_io and not region._graphs and not region._warmed_up
