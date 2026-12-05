# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Target metadata glue/early staging and the draft's metadata fork."""

from __future__ import annotations

import logging
from contextlib import contextmanager

import torch
from sglang.srt.kernel_plugins.nvidia.dspark_runtime_binding import (
    GraphMetadataPhaseAdapter,
    GraphReplayPreparation,
)
from sglang.srt.layers.attention.graph_variants import (
    create_dsv41_candidate_graph_variants,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.srt.model_executor.runner_utils.capture_mode import (
    _set_capture_attention_variant,
    get_capture_attention_variant,
)
from sglang.srt.runtime_context import get_exec, get_flags, get_parallel
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyMode,
    read_ragged_verify_mode,
)

from sgl_nvidia_mega.deepseek_v41.dspark.early_verify_metadata import (
    STAGED_SLOTS,
    EarlyVerifyMetadata,
)
from sgl_nvidia_mega.deepseek_v41.dspark.forked_metadata_prep import MetadataPrepFork

logger = logging.getLogger(__name__)
EARLY_VARIANTS = frozenset({"candidate_unfiltered", "candidate_filtered"})


@contextmanager
def _attention_variant_during_prep(attention_variant):
    before = get_capture_attention_variant()
    _set_capture_attention_variant(attention_variant)
    try:
        yield
    finally:
        _set_capture_attention_variant(before)


def target_metadata_refusal(backend) -> str:
    if not hasattr(backend, "init_forward_metadata_target_verify"):
        return "the backend offers no static verify metadata builder"
    for bad, why in (
        (backend.is_draft_runner, "a draft runner"),
        (backend.needs_cpu_seq_lens, "host sequence lengths"),
        (backend.trtllm_attn, "trtllm-gen attention"),
        (backend.online_c128_mtp.enabled(), "online c128 MTP"),
        (read_ragged_verify_mode() is not RaggedVerifyMode.STATIC, "ragged verify"),
        (backend.token_to_kv_pool.request_window is not None, "a request window"),
        (get_parallel().attn_cp_size != 1, "context parallelism"),
    ):
        if bad:
            return why
    return ""


def _replan_topk_in_graph(metadata) -> None:
    from sglang.kernels.ops.attention.dsv4 import plan_topk_v2

    for indexer in (
        metadata.indexer_metadata,
        metadata.c1_indexer_metadata,
        metadata.c2_indexer_metadata,
    ):
        if indexer is not None and indexer.use_topk_v2:
            plan_topk_v2(indexer.compressed_seq_lens, out=indexer.topk_metadata)


class _MetadataBuilder:
    """MetadataGlueGraph snapshots this plugin-owned builder's result."""

    attn_backend_list = None
    requires_eager_metadata = False

    def __init__(self, adapter):
        self.adapter = adapter
        self.forward_metadata = None

    def init_forward_metadata_out_graph(self, fb):
        adapter = self.adapter
        phase = adapter._phase
        with _attention_variant_during_prep(phase.runner.attention_variant):
            if adapter.early_variant:
                raw = phase.backend.init_forward_metadata_target_verify(
                    max_seq_len=phase.backend.max_kv_len,
                    req_pool_indices=fb.req_pool_indices,
                    seq_lens=fb.seq_lens,
                    seq_lens_cpu=fb.seq_lens_cpu,
                    out_cache_loc=fb.out_cache_loc,
                    use_prefill_cuda_graph=True,
                )
                adapter._install_early_verify_metadata(raw, fb.out_cache_loc)
            else:
                phase.backend.init_forward_metadata_out_graph(fb)
        self.forward_metadata = phase.backend.forward_metadata


class TargetMetadataAdapter(GraphMetadataPhaseAdapter):
    def __init__(self, state, *, release_graph=None):
        self.state = state
        self._release_graph = release_graph
        self.enabled = False
        self.early_variant = False
        self._phase = None
        self._captured = None
        self._builder = _MetadataBuilder(self)
        self.glue = MetadataGlueGraph(state.device, strict=True)

    def capture(self, phase, stock):
        self._phase = phase
        refusal = target_metadata_refusal(phase.backend)
        self.enabled = not refusal and not self.state.host_metadata
        self.early_variant = (
            self.enabled and phase.runner.attention_variant in EARLY_VARIANTS
        )
        if not self.enabled:
            logger.info(
                "DSpark target metadata stays stock: %s", refusal or "host metadata"
            )
            return stock()
        if self.early_variant:
            self._builder.init_forward_metadata_out_graph(phase.forward_batch)
        else:
            stock()
        self.state.targets[phase.key] = self
        self.state.target_buckets.setdefault(
            (phase.runner.padded_bs, phase.runner.attention_variant), []
        ).append(self)

    def record(self, phase, stock):
        if not self.early_variant:
            return stock()
        _replan_topk_in_graph(self._captured)
        phase.runner.record_metadata_done()

    def post_warmup(self, phase, stock):
        result = stock()
        if self.early_variant:
            phase.install_metadata(self._captured, tail_metadata=None)
        return result

    def _install_early_verify_metadata(self, raw_metadata, out_cache_loc):
        phase = self._phase
        backend = phase.backend
        metadata = backend.make_forward_metadata_from_raw_verify(
            raw_metadata=raw_metadata,
            online_c128_state_slot_offset=backend.online_c128_mtp.state_slot_offset(),
            graph_backed=True,
        )
        pool = backend.token_to_kv_pool
        swa_out_cache_loc = (
            pool.translate_loc_from_full_to_swa(out_cache_loc).to(torch.int32)
            if pool.request_window is None and pool.swa_req_ring_size is None
            else None
        )
        captured = self._captured
        if captured is None:
            metadata.core_attn_metadata.swa_out_cache_loc = swa_out_cache_loc
            self._captured = metadata
        else:
            captured_swa = captured.core_attn_metadata.swa_out_cache_loc
            captured.copy_(metadata)
            if captured_swa is not None:
                captured_swa.copy_(swa_out_cache_loc)
            captured.core_attn_metadata.swa_out_cache_loc = captured_swa
        phase.install_metadata(self._captured, tail_metadata=None)

    def replay_prepare(self, phase, stock):
        if not self.enabled:
            return stock()
        self._phase = phase
        view = phase.runner
        staged = False
        if self.state.early is not None:
            if view.raw_bs == view.padded_bs and self.glue.is_captured(phase.key):
                staged = self.state.early.take(
                    key=phase.key, forward_batch=phase.forward_batch
                )
            else:
                self.state.early.discard()
        if staged:
            self.glue.reinstall(phase.key)
            phase.install_metadata(self._builder.forward_metadata, tail_metadata=None)
            return GraphReplayPreparation(
                skip_slots=STAGED_SLOTS, metadata_ready=True, early_staged=True
            )
        return GraphReplayPreparation(prepare_metadata=self._prepare_replay)

    def _prepare_replay(self):
        phase = self._phase
        if self.glue.is_captured(phase.key):
            self.glue.replay(phase.key)
        else:
            view = phase.runner
            fb_view = view.build_replay_view()
            if fb_view.out_cache_loc is not None:
                # Glue captures input addresses; replay updates the registry slot.
                num_tokens = view.padded_bs * view.captured_req_width
                fb_view.out_cache_loc = view.buffers.out_cache_loc[:num_tokens]
            self.glue.run(self._builder, fb_view, phase.key)
        phase.install_metadata(self._builder.forward_metadata, tail_metadata=None)

    def reset(self):
        if self.state.early is not None:
            self.state.early.discard()

    def release(self, key):
        phase = self._phase
        if phase is None:
            return
        self.reset()
        self.state.targets.pop(key, None)
        bucket = (phase.runner.padded_bs, phase.runner.attention_variant)
        matches = self.state.target_buckets.get(bucket)
        if matches is not None and self in matches:
            matches.remove(self)
            if not matches:
                del self.state.target_buckets[bucket]
        if self._release_graph is not None:
            self._release_graph(phase)
        self.glue.reset()
        self.glue = None
        self._phase = self._captured = self._builder = None
        self.enabled = self.early_variant = False


class DraftMetadataAdapter(GraphMetadataPhaseAdapter):
    def __init__(self, state):
        self.state = state
        self.fork = None

    def capture(self, phase, stock):
        state = self.state
        backend = phase.backend
        self.owns_forward = (
            state.draft_built is not None
            and getattr(state.draft_built, "can_join_before_kv_write", False)
            and phase.forward_batch.input_ids.numel() in state.draft_built.widths
        )
        if (
            self.owns_forward
            and hasattr(backend, "is_dspark_draft")
            and backend.is_dspark_draft
            and not state.unified_kv
            and not get_exec().graph.debug_cuda_graph
            and not get_flags().capture.enable_torch_compile
            and not get_exec().overlap.enable_two_batch_overlap
            and not state.host_metadata
        ):
            self.fork = MetadataPrepFork(device=state.device)
        return stock()

    def record(self, phase, stock):
        state = self.state
        if self.owns_forward and state.deferred is not None:
            state.deferred.capture_head_hook(None, phase.forward_batch)
        if self.fork is None:
            return stock()
        state.draft_fork = self.fork
        self.fork.fork(stock)

    def reset(self):
        if self.fork is not None:
            self.fork.join()

    def release(self, key):
        self.reset()
        if self.state.draft_fork is self.fork:
            self.state.draft_fork = None
        self.fork = None


class MetadataState:
    def __init__(
        self,
        *,
        device,
        target_runner,
        draft_built,
        captured_req_width,
        unified_kv,
        host_metadata,
    ):
        self.device = device
        self.draft_built = draft_built
        self.unified_kv = unified_kv
        self.host_metadata = host_metadata
        self.targets = {}
        self.target_buckets = {}
        self.deferred = None
        self.draft_fork = None
        self.variants = create_dsv41_candidate_graph_variants(
            target_runner, ForwardMode.TARGET_VERIFY, captured_req_width
        )
        self.early = (
            EarlyVerifyMetadata(device=device, log_every=4096)
            if self.variants is not None
            else None
        )
        self.inputs_ready = torch.cuda.Event() if self.early is not None else None
        if draft_built is not None and getattr(
            draft_built, "can_join_before_kv_write", False
        ):
            draft_built.dspark_metadata_join = self.join_draft

    def join_draft(self):
        if self.draft_fork is not None:
            self.draft_fork.join()

    def stage_verify_metadata_early(self, *, sources, max_seq_len, after):
        if self.early is None:
            return False
        variant = self.variants.select_for_max_seq_len(max_seq_len)
        bs = sources.seq_lens.shape[0]
        matches = self.target_buckets.get((bs, variant), ())
        if (
            len(matches) != 1
            or not matches[0].early_variant
            or not matches[0].glue.is_captured(matches[0]._phase.key)
        ):
            self.early.discard()
            return False
        adapter = matches[0]
        phase = adapter._phase
        self.early.stage(
            glue=adapter.glue,
            key=phase.key,
            registry=phase.runner.buffer_registry,
            sources=sources,
            after=after,
        )
        return True

    def finish(self):
        self.join_draft()
        if self.early is not None:
            self.early.discard()
        if self.deferred is not None:
            self.deferred.join_projection()
            self.deferred.join()

    def reset(self):
        self.finish()
        if self.deferred is not None:
            self.deferred.disarm()


SGLANG_MOVED = {
    "srt/layers/attention/deepseek_v4_backend.py:DeepseekV4AttnBackend.glue_target_verify_metadata": "1a7ad3e7d3cd6b28",
    "srt/layers/attention/deepseek_v4_backend.py:DeepseekV4AttnBackend._uses_early_verify_metadata": "5eabf9f22c662b2c",
    "srt/layers/attention/deepseek_v4_backend.py:DeepseekV4AttnBackend._install_early_verify_metadata": "2de1a44a4720eef8",
    "srt/layers/attention/deepseek_v4_backend.py:_replan_topk_in_graph": "6ffdb9daf30fe802",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:_attention_variant_during_prep": "2b579dc75f017211",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:DecodeCudaGraphRunner._forks_draft_metadata_prep": "fd506a39ecb4caec",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:DecodeCudaGraphRunner._run_in_graph_metadata_prep": (
        "ebb374e31f87f35e",
        "564ce9a4b892656c",
    ),
    "srt/model_executor/runner/decode_cuda_graph_runner.py:DecodeCudaGraphRunner._wants_early_verify_metadata": "7387a915cb1a2fb2",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:DecodeCudaGraphRunner.stage_verify_metadata_early": "87184a309462096c",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:DecodeCudaGraphRunner._take_early_verify_metadata": "97ff64fc06025ea3",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:DecodeCudaGraphRunner._glues_target_verify_metadata": "572920faf37b7815",
}
SGLANG_MOVED_TO = {
    "srt/layers/attention/deepseek_v4_backend.py:DeepseekV4AttnBackend.glue_target_verify_metadata": "target_metadata_refusal",
    "srt/layers/attention/deepseek_v4_backend.py:DeepseekV4AttnBackend._uses_early_verify_metadata": "TargetMetadataAdapter.capture",
    "srt/layers/attention/deepseek_v4_backend.py:DeepseekV4AttnBackend._install_early_verify_metadata": "TargetMetadataAdapter._install_early_verify_metadata",
    "srt/layers/attention/deepseek_v4_backend.py:_replan_topk_in_graph": "_replan_topk_in_graph",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:_attention_variant_during_prep": "_attention_variant_during_prep",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:DecodeCudaGraphRunner._forks_draft_metadata_prep": "DraftMetadataAdapter.capture",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:DecodeCudaGraphRunner._run_in_graph_metadata_prep": "DraftMetadataAdapter.record",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:DecodeCudaGraphRunner._wants_early_verify_metadata": "MetadataState.__init__",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:DecodeCudaGraphRunner.stage_verify_metadata_early": "MetadataState.stage_verify_metadata_early",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:DecodeCudaGraphRunner._take_early_verify_metadata": "TargetMetadataAdapter.replay_prepare",
    "srt/model_executor/runner/decode_cuda_graph_runner.py:DecodeCudaGraphRunner._glues_target_verify_metadata": "TargetMetadataAdapter.capture",
}

SGLANG_READS = {
    "kernels/ops/attention/dsv4/__init__.py": ("plan_topk_v2",),
    "srt/arg_groups/fields/*.py": (
        "attn_cp_size",
        "debug_cuda_graph",
        "enable_two_batch_overlap",
    ),
    "srt/kernel_plugins/nvidia/binding.py": ("request_window",),
    "srt/layers/attention/base_attn_backend.py": (
        "attn_backend_list",
        "requires_eager_metadata",
    ),
    "srt/layers/attention/deepseek_v4_backend.py": (
        "c1_indexer_metadata",
        "c2_indexer_metadata",
        "copy_",
        "core_attn_metadata",
        "forward_metadata",
        "indexer_metadata",
        "init_forward_metadata_out_graph",
        "init_forward_metadata_target_verify",
        "is_draft_runner",
        "is_dspark_draft",
        "make_forward_metadata_from_raw_verify",
        "max_kv_len",
        "needs_cpu_seq_lens",
        "online_c128_mtp",
        "swa_out_cache_loc",
        "token_to_kv_pool",
        "trtllm_attn",
    ),
    "srt/layers/attention/dsv4/metadata.py": (
        "compressed_seq_lens",
        "topk_metadata",
        "use_topk_v2",
    ),
    "srt/layers/attention/dsv4/online_c128_mtp.py": ("enabled", "state_slot_offset"),
    "srt/layers/attention/graph_variants.py": (
        "create_dsv41_candidate_graph_variants",
        "select_for_max_seq_len",
    ),
    "srt/mem_cache/base_swa_memory_pool.py": (
        "swa_req_ring_size",
        "translate_loc_from_full_to_swa",
    ),
    "srt/model_executor/forward_mode.py": ("ForwardMode", "TARGET_VERIFY"),
    "srt/model_executor/runner/metadata_glue_graph.py": (
        "MetadataGlueGraph",
        "forward_metadata",
        "is_captured",
        "reinstall",
        "replay",
        "reset",
        "run",
    ),
    "srt/model_executor/runner_utils/capture_mode.py": (
        "_set_capture_attention_variant",
        "get_capture_attention_variant",
    ),
    "srt/runtime_context.py": (
        "enable_torch_compile",
        "get_exec",
        "get_flags",
        "get_parallel",
    ),
    "srt/speculative/ragged_verify.py": (
        "RaggedVerifyMode",
        "read_ragged_verify_mode",
        "STATIC",
    ),
    "srt/model_executor/forward_batch_info.py": (
        "input_ids",
        "out_cache_loc",
        "req_pool_indices",
        "seq_lens",
        "seq_lens_cpu",
    ),
}
SGLANG_OPTIONAL_READS = {
    "srt/kernel_plugins/nvidia/dspark_runtime_binding.py": (
        "GraphMetadataPhaseAdapter",
        "GraphMetadataView",
        "GraphReplayPreparation",
        "attention_variant",
        "backend",
        "buffer_registry",
        "buffers",
        "build_replay_view",
        "captured_req_width",
        "early_staged",
        "forward_batch",
        "install_metadata",
        "key",
        "metadata_ready",
        "padded_bs",
        "prepare_metadata",
        "raw_bs",
        "record_metadata_done",
        "runner",
        "skip_slots",
    ),
    "srt/model_executor/runner/decode_cuda_graph_runner.py": (
        "install_metadata(tail_metadata)",
    ),
}
