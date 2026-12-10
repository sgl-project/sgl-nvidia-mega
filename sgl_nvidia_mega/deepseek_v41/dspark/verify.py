# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Static verify accept, Engram commit and draft KV commit owned by the round."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import msgspec
import torch
from sglang.kernels.ops.embeddings.engram_hash import engram_commit_history
from sglang.kernels.ops.sampling import argmax
from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    AcceptGreedy,
    FinalizeAcceptLens,
)
from sglang.kernels.ops.speculative.dspark.dspark_verify_window import BuildOutTokens
from sglang.kernels.ops.speculative.dspark.simulated_bonus import (
    simulated_bonus_partials_graph,
    simulated_bonus_partials_width,
)
from sglang.srt.configs.model_execution import draft_model_scope
from sglang.srt.managers.overlap_utils import (
    FutureRelayBuffers,
    offer_future_relay_buffers,
)
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
    _simulated_rows,
    sample_simulated_bonus,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite

from sgl_nvidia_mega.deepseek_v41.dspark.kernels.blockwise_rejection import (
    RejectionNoise,
    blockwise_rejection_before_insert,
)
from sgl_nvidia_mega.deepseek_v41.dspark.kernels.static_accept_tail import (
    TailFold,
    static_accept_tail,
)

logger = logging.getLogger(__name__)


@dataclass
class CommitContext:
    draft_model: object
    block_pos_offsets: torch.Tensor
    resolve_pool: object
    resolve_req_to_token: object
    kv_injector: object
    resolve_engram_hasher: object = None


class StaticVerifyIO(msgspec.Struct, frozen=True):
    """A static verify graph's input and output tensors for one captured batch size."""

    candidates: torch.Tensor
    logits: torch.Tensor
    hidden: torch.Tensor
    seq_lens: torch.Tensor
    req_pool_indices: torch.Tensor
    out_cache_loc: torch.Tensor
    positions: torch.Tensor


class VerifyEpilogue(DsparkVerifyEpilogue):
    def __init__(
        self,
        *,
        max_bs,
        verify_num_draft_tokens,
        device,
        tp_sync,
        commit_ctx=None,
        simulated_num_correct_drafts=None,
        simulate_fold=False,
        fused_accept_tail=True,
        deferred_draft_kv=None,
        vocab_size=None,
    ):
        super().__init__(
            max_bs=max_bs,
            verify_num_draft_tokens=verify_num_draft_tokens,
            device=device,
            tp_sync=tp_sync,
            commit_ctx=commit_ctx,
            simulated_num_correct_drafts=simulated_num_correct_drafts,
            simulate_fold=simulate_fold,
        )
        self._fused_accept_tail = bool(fused_accept_tail) and not tp_sync.enabled(
            SpecTpSyncSite.DSPARK_ACCEPT_GRAPH
        )
        self._accept_tail_logged: set[tuple[int, bool]] = set()
        self.deferred_draft_kv = deferred_draft_kv
        # Built at the first warmup and offered to the FutureMap, which adopts it.
        self.future_relay: Optional[FutureRelayBuffers] = None
        self.gated_commit_lens_buf = torch.zeros(
            (max_bs,), dtype=torch.int32, device=device
        )
        self.block_accept_lens_buf = torch.zeros(
            (max_bs,), dtype=torch.int32, device=device
        )
        # One batch size can have several verify graphs with distinct hidden outputs.
        self.static_io: dict[tuple[int, int], StaticVerifyIO] = {}
        self.folds_engram_commit = False
        # run_static -> the fused accept tail: the bookkeeping the tail may write
        # (_tail_plan) and what it did write (_tail_done), for the current epilogue.
        self._tail_plan: Optional[TailFold] = None
        self._tail_done: Optional[TailFold] = None
        # The host temperatures the simulated bonus temperatures were staged for
        # (begin_sim_bonus's key), or None.
        self._sim_temperatures_key: Optional[tuple] = None
        # Simulated acceptance: the fused sampled accept's simulated-row bonus
        # partials run on this stream, into these buffers, beside the rejection's
        # kernels; built here, with the epilogue (``vocab_size``: the logits' width).
        self._sim_parts_stream: Optional[torch.cuda.Stream] = None
        self._sim_parts_ready: Optional[torch.cuda.Event] = None
        self._sim_parts: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        if simulated_num_correct_drafts is not None and vocab_size is not None:
            width = simulated_bonus_partials_width(vocab_size)
            self._sim_parts_stream = torch.cuda.Stream(device=device)
            self._sim_parts_ready = torch.cuda.Event()
            self._sim_parts = (
                torch.empty((max_bs, width), dtype=torch.float32, device=device),
                torch.empty((max_bs, width), dtype=torch.int32, device=device),
            )

    def begin_sim_bonus(
        self, bs: int, temperatures: Optional[torch.Tensor], key=None
    ) -> None:
        """SGLang's staging of the step's bonus temperatures, skipped while ``key``
        (the requests' host temperatures, in row order) repeats: the device copy is a
        launch between the draft and the verify, or between the verify graph and the
        sampling-accept region's."""
        if temperatures is not None and key is not None:
            if key == self._sim_temperatures_key:
                return
        super().begin_sim_bonus(bs, temperatures)
        self._sim_temperatures_key = None if temperatures is None else key

    def _static_epilogue(self, out, forward_batch) -> None:
        bs = forward_batch.batch_size
        io = StaticVerifyIO(
            candidates=forward_batch.input_ids.view(bs, self.stride),
            logits=out.next_token_logits,
            hidden=out.hidden_states,
            seq_lens=forward_batch.seq_lens,
            req_pool_indices=forward_batch.req_pool_indices,
            out_cache_loc=forward_batch.out_cache_loc,
            positions=forward_batch.positions,
        )
        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if capturing:
            self.static_io[(bs, io.hidden.data_ptr())] = io
        committed_engram = self.run_static(
            io, accept=self._accept_static_greedy, gate=self.inject_gate_buf
        )
        if committed_engram and capturing:
            self.folds_engram_commit = True

    def run_static(
        self, io: StaticVerifyIO, *, accept, gate: torch.Tensor, kv_projected=False
    ) -> bool:
        """Run ``accept`` into the accept buffers, then the commits gated by ``gate``;
        returns whether the engram history was committed."""
        bs = io.candidates.shape[0]
        verify_lens = self.verify_lens_buf[:bs]
        folds = self.folds_static_commit
        # The relay exists before the tail is planned: the tail may scatter into it.
        self._ensure_future_relay(io.req_pool_indices)
        # The fused accept tail (if it serves this accept) also writes what the plan
        # names; the separate ops below run for whatever it did not write.
        self._tail_plan = (
            self._plan_tail_fold(io, bs, folds, kv_projected)
            if accept == self._accept_static_greedy
            or getattr(accept, "func", None) == self._accept_static_sampled
            else None
        )
        self._tail_done = None
        try:
            gated_commit_lens = accept(
                io, verify_lens=verify_lens, gate=gate, gated=folds
            )
            done = self._tail_done
        finally:
            self._tail_plan = self._tail_done = None
        # Both accept branches leave the ungated commit lengths in accept_lens_buf.
        if done is not None and done.history is not None:
            committed_engram = True
        else:
            committed_engram = self._commit_engram_history(
                io.candidates,
                io.req_pool_indices,
                self.accept_lens_buf[:bs],
                verify_lens,
                gate,
            )
        # the tail scattered into the relay itself where it served the accept
        if not (done is not None and done.relay):
            self._scatter_future_relay(io.req_pool_indices, bs)
        if not folds:
            return committed_engram
        if self._draft_folds_static_commit:
            with draft_model_scope():
                self.commit_ctx.draft_model.store_verify_commit(
                    req_pool_indices=io.req_pool_indices,
                    verify_hidden=io.hidden,
                    commit_lens=self.accept_lens_buf[:bs],
                    stride=self.stride,
                    valid=gated_commit_lens > 0,
                )
        cache_loc = io.out_cache_loc
        deferred_draft_kv = self.deferred_draft_kv
        staged_in_tail = done is not None and done.stage
        state_slot = None
        if self.commit_ctx.kv_injector.swa_ring_size is not None and not (
            staged_in_tail and deferred_draft_kv is not None
        ):
            state_slot = (
                io.req_pool_indices.view(-1, 1)
                .expand(bs, self.stride)
                .reshape(-1)
                .contiguous()
            )
        if deferred_draft_kv is not None and (
            kv_projected or deferred_draft_kv.join_projection()
        ):
            if staged_in_tail:
                # The tail wrote the staging; the projection join above still orders
                # the graph's end after the forked projection.
                deferred_draft_kv.note_staged_in_tail(
                    with_state_slot=done.stage_slot is not None
                )
                return committed_engram
            deferred_draft_kv.stage(
                cache_loc=cache_loc,
                positions=io.positions,
                commit_lens=gated_commit_lens,
                state_slot=state_slot,
            )
            return committed_engram
        assert not staged_in_tail, "the tail staged a deferred store no join took"
        self.commit_ctx.kv_injector.inject_target_hidden(
            target_hidden=io.hidden,
            cache_loc=cache_loc,
            cache_loc_2d=cache_loc.view(bs, self.stride),
            positions=io.positions,
            commit_lens=gated_commit_lens,
            state_slot=state_slot,
        )
        return committed_engram

    def _accept_static_greedy(
        self, io: StaticVerifyIO, *, verify_lens, gate, gated: bool
    ) -> Optional[torch.Tensor]:
        bs = io.candidates.shape[0]
        if self._fused_accept_tail:
            gated_commit_lens = self._static_accept_tail(
                candidates=io.candidates,
                logits=io.logits,
                seq_lens=io.seq_lens,
                verify_lens=verify_lens,
                gated=gated,
            )
            done = self._tail_done
            block = self.read_block_accept_lens(bs)
            if block is not None and not (
                done is not None and done.block_accept_lens_out is not None
            ):
                # The static tail never cap-trims (it writes cap_trim_lens 0).
                block.copy_(self.accept_lens_buf[:bs])
            return gated_commit_lens
        commit_lens = self._accept(
            candidates=io.candidates,
            logits=io.logits,
            draft_tokens=io.candidates[:, 1:].contiguous(),
            seq_lens=io.seq_lens,
        )
        # Same staged locations as target verify; padded and fallback rows skip KV.
        return (
            torch.minimum(commit_lens, verify_lens.to(torch.int32)) * gate
            if gated
            else None
        )

    def serves_sampled_tail(self, bs: int) -> bool:
        """Whether _accept_static_sampled serves a ``bs``-row sampled static step."""
        return self._fused_accept_tail

    def _accept_static_sampled(
        self,
        io: StaticVerifyIO,
        *,
        verify_lens,
        gate,
        gated: bool,
        draft_sampler,
        rejection_noise: RejectionNoise,
    ) -> Optional[torch.Tensor]:
        """A sampled static step's accept (block-wise rejection) in the fused accept tail:
        the rejection's stats / rejection / resample kernels, then one launch for its
        insert, the simulated length and bonus (drawn at the simulated row, as the
        region's separate accept does), the accept buffers and the folded bookkeeping;
        bit for bit the sampling accept region's separate ops (no DSPARK_ACCEPT_SAMPLE
        sync). ``draft_sampler``: the draft's static sampler buffers, as the region
        reads them. The simulated row's bonus partials read only the verify's logits
        and the staged temperatures, seed and length, so they run on a side stream
        beside the rejection's kernels, joined before the tail. They depend only on
        what came before the stats kernel, but they wait for it: their fork point is
        recorded right after the stats kernel's launch. Forked from before it, they
        are an independent branch of the sampling-accept graph that starts ahead of
        it and takes the SMs while it runs."""
        bs = io.candidates.shape[0]
        params = draft_sampler.params
        # params.temperatures is the batch's, clamped at 1e-5 (resolve_draft_params).
        temperatures = params.temperatures[:bs]
        forked = []
        side = (
            self.simulated_num_correct_drafts is not None
            and self._sim_parts is not None
        )

        def fork_sim_bonus_partials() -> None:
            # Right after the stats kernel's launch: the fork point follows it on this
            # stream, so the partials cannot start before it, in a graph replay too.
            self._sim_parts_ready.record()
            forked.extend(self._fork_sim_bonus_partials(io.logits, bs))

        state = blockwise_rejection_before_insert(
            candidates=io.candidates,
            target_logits=io.logits,
            draft_logits=(
                None if draft_sampler.greedy_draft else draft_sampler.step_logits[:bs]
            ),
            target_temperatures=temperatures,
            draft_temperatures=temperatures,
            noise=rejection_noise,
            after_stats=fork_sim_bonus_partials if side else None,
        )
        bonus_parts = None
        if forked:
            bonus_parts = (*forked, io.logits.shape[1])
            torch.cuda.current_stream().wait_stream(self._sim_parts_stream)
        elif self.simulated_num_correct_drafts is not None:
            # no side stream (no CUDA device at build): in line, as SGLang's region
            bonus_parts = (
                *simulated_bonus_partials_graph(**self._sim_bonus_args(io.logits, bs)),
                io.logits.shape[1],
            )
        self._log_accept_tail(bs, sampled=True)
        fold = self._tail_plan
        if fold is not None and fold.stage and not gated:
            fold = msgspec.structs.replace(
                fold,
                cache_loc=None,
                positions=None,
                stage_loc=None,
                stage_pos=None,
                stage_slot=None,
                stage_lens=None,
            )
        self._tail_done = fold
        static_accept_tail(
            candidates=io.candidates,
            target_predict=io.candidates,  # unread with ``sampled``
            seq_lens=io.seq_lens,
            verify_lens=verify_lens,
            gate=gate,
            num_correct_drafts_out=self.num_correct_drafts_buf,
            bonus_out=self.bonus_buf,
            cap_trim_lens_out=self.cap_trim_lens_buf,
            accept_lens_out=self.accept_lens_buf,
            new_seq_lens_out=self.new_seq_lens_buf,
            out_tokens_out=self.out_tokens_buf,
            simulated_num_correct_drafts=self.simulated_num_correct_drafts,
            bonus_parts=bonus_parts,
            gated_commit_lens_out=self.gated_commit_lens_buf if gated else None,
            fold=fold,
            sampled=state,
        )
        block = self.read_block_accept_lens(bs)
        if block is not None and not (
            fold is not None and fold.block_accept_lens_out is not None
        ):
            block.copy_(self.accept_lens_buf[:bs] + self.cap_trim_lens_buf[:bs])
        return self.gated_commit_lens_buf[:bs] if gated else None

    def _fork_sim_bonus_partials(
        self, logits: torch.Tensor, bs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The simulated-row bonus partials on the side stream, after the fork point
        (``_sim_parts_ready``, recorded after the stats kernel), into the buffers built
        with the epilogue; the caller joins it. The buffers are reused only after the
        next fork point, which follows the tail that read them."""
        width = simulated_bonus_partials_width(logits.shape[1])
        assert width == self._sim_parts[0].shape[1], (
            "the logits' width is not the vocab size the partials were built for"
        )
        side = self._sim_parts_stream
        side.wait_event(self._sim_parts_ready)
        with torch.cuda.stream(side):
            return simulated_bonus_partials_graph(
                **self._sim_bonus_args(logits, bs), out=self._sim_parts
            )

    def engram_history(self) -> Optional[torch.Tensor]:
        """The engram history the static epilogue commits into, or None."""
        if self.commit_ctx is None or self.commit_ctx.resolve_engram_hasher is None:
            return None
        hasher = self.commit_ctx.resolve_engram_hasher()
        return None if hasher is None else hasher.history

    def _static_accept_tail(
        self, *, candidates, logits, seq_lens, verify_lens, gated: bool
    ) -> Optional[torch.Tensor]:
        """The greedy ``_accept`` and gated commit lengths in one launch; under
        simulate_fold the bonus select runs in the tail."""
        bs = candidates.shape[0]
        # Under simulate_fold the tail does not read the argmax; it still runs as served.
        target_predict = argmax(logits).view(-1)
        bonus_parts = None
        if self.simulate_fold:
            bonus_parts = (
                *simulated_bonus_partials_graph(**self._sim_bonus_args(logits, bs)),
                logits.shape[1],
            )
        self._log_accept_tail(bs)
        fold = self._tail_plan
        if fold is not None and fold.stage and not gated:
            fold = msgspec.structs.replace(
                fold,
                cache_loc=None,
                positions=None,
                stage_loc=None,
                stage_pos=None,
                stage_slot=None,
                stage_lens=None,
            )
        self._tail_done = fold
        static_accept_tail(
            candidates=candidates,
            target_predict=target_predict,
            seq_lens=seq_lens,
            verify_lens=verify_lens,
            gate=self.inject_gate_buf,
            num_correct_drafts_out=self.num_correct_drafts_buf,
            bonus_out=self.bonus_buf,
            cap_trim_lens_out=self.cap_trim_lens_buf,
            accept_lens_out=self.accept_lens_buf,
            new_seq_lens_out=self.new_seq_lens_buf,
            out_tokens_out=self.out_tokens_buf,
            simulated_num_correct_drafts=self.simulated_num_correct_drafts,
            bonus_parts=bonus_parts,
            gated_commit_lens_out=self.gated_commit_lens_buf if gated else None,
            fold=fold,
        )
        return self.gated_commit_lens_buf[:bs] if gated else None

    def _log_accept_tail(self, bs: int, sampled: bool = False) -> None:
        """Once per captured batch size and accept, from the branch that launches the
        kernel."""
        key = (bs, sampled)
        if (
            key in self._accept_tail_logged
            or not torch.cuda.is_available()
            or not torch.cuda.is_current_stream_capturing()
        ):
            return
        self._accept_tail_logged.add(key)
        if sampled:
            bonus = (
                "sim-parts"
                if self.simulated_num_correct_drafts is not None
                else "rejection"
            )
        else:
            bonus = "sim-fold" if self.simulate_fold else "argmax"
        logger.info(
            "DSpark %s graph bs=%d: fused accept tail (bonus=%s)",
            "sampling accept" if sampled else "verify",
            bs,
            bonus,
        )

    def _commit_engram_history(
        self, candidates, req_pool_indices, commit_lens, verify_lens, gate
    ) -> bool:
        """The post-verify engram history commit, gated per row: padded rows
        (verify_lens 0) and steps the graph does not commit (gate 0) are skipped."""
        history = self.engram_history()
        if history is None:
            return False
        engram_commit_history(
            history,
            candidates,
            req_pool_indices,
            commit_lens,
            live_rows=verify_lens,
            gate=gate,
        )
        return True

    def _plan_tail_fold(
        self, io: StaticVerifyIO, bs: int, folds: bool, kv_projected: bool
    ) -> Optional[TailFold]:
        """The epilogue bookkeeping the fused accept tail can write for this batch
        (each part bit for bit the separate op run_static would launch), or None."""
        if not self._fused_accept_tail:
            return None
        # The FutureMap relay (None: no relay to scatter into).
        relay = self.future_relay
        stage = {}
        deferred = self.deferred_draft_kv
        if (
            folds
            and not self._draft_folds_static_commit
            and deferred is not None
            and (kv_projected or deferred.projection_pending)
            and io.out_cache_loc is not None
            and io.positions is not None
        ):
            ring = self.commit_ctx.kv_injector.swa_ring_size is not None
            stage = dict(
                cache_loc=io.out_cache_loc,
                positions=io.positions,
                stage_loc=deferred.cache_loc,
                stage_pos=deferred.positions,
                stage_slot=deferred.state_slot if ring else None,
                stage_lens=deferred.commit_lens,
            )
        return TailFold(
            req_pool_indices=io.req_pool_indices,
            relay_new_seq_lens=relay.new_seq_lens if relay is not None else None,
            relay_output_tokens=relay.output_tokens if relay is not None else None,
            block_accept_lens_out=self.read_block_accept_lens(bs),
            history=self.engram_history(),
            **stage,
        )

    def _ensure_future_relay(self, req_pool_indices: torch.Tensor) -> None:
        """Build the FutureMap relay at the first warmup and offer it (no-op after)."""
        if self.commit_ctx is None or self.future_relay is not None:
            return
        assert not (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        ), "the future relay is built at a warmup, before capture"
        self.future_relay = FutureRelayBuffers(
            req_pool_size=self.commit_ctx.resolve_req_to_token().shape[0],
            device=req_pool_indices.device,
        )
        offer_future_relay_buffers(self.future_relay)

    def _scatter_future_relay(self, req_pool_indices: torch.Tensor, bs: int) -> None:
        """Unconditional: a step that takes another accept publishes and stashes on
        the host afterwards. Padded rows index slot 0, every pool's dummy row."""
        if self.commit_ctx is None:
            return
        self._ensure_future_relay(req_pool_indices)
        rows = req_pool_indices[:bs].to(torch.int64)
        self.future_relay.new_seq_lens[rows] = self.new_seq_lens_buf[:bs]
        self.future_relay.output_tokens[rows] = self.bonus_buf[:bs]

    def read_block_accept_lens(self, bs: int) -> Optional[torch.Tensor]:
        """commit_lens + cap_trim_lens from the in-graph accept, or None."""
        if self.block_accept_lens_buf is None:
            return None
        return self.block_accept_lens_buf[:bs]

    def _accept(
        self, *, candidates, logits, draft_tokens, seq_lens, cutoff_verify_lens=None
    ) -> torch.Tensor:
        bs = candidates.shape[0]
        correct_len, bonus, cap_trim_lens = AcceptGreedy.execute(
            candidates=candidates,
            target_logits=logits,
            verify_num_draft_tokens=self.stride,
            cutoff_verify_lens=cutoff_verify_lens,
        )
        if self.simulate_fold:
            # Before the TP broadcast in build_block_accept: every rank commits rank 0's draw.
            bonus = self.sim_bonus(logits, bs).to(bonus.dtype).view_as(bonus)
        accept = build_block_accept(
            correct_len=correct_len,
            bonus=bonus,
            cap_trim_lens=cap_trim_lens,
            prefix_lens=seq_lens[:bs],
            draft_tokens=draft_tokens,
            gamma=self.gamma,
            verify_num_draft_tokens=self.stride,
            tp_sync=self._tp_sync,
            sync_site=SpecTpSyncSite.DSPARK_ACCEPT_GRAPH,
            simulated_num_correct_drafts=self.simulated_num_correct_drafts,
            target_logits=None if self.simulate_fold else logits,
            out=self.read_accept(bs),
            block_accept_lens_out=self.read_block_accept_lens(bs),
        )
        return accept.accept_lens


def build_block_accept(
    *,
    correct_len: torch.Tensor,
    bonus: torch.Tensor,
    cap_trim_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    draft_tokens: torch.Tensor,
    gamma: int,
    verify_num_draft_tokens: int,
    tp_sync: SpecTpSync,
    sync_site: SpecTpSyncSite,
    simulated_num_correct_drafts: Optional[torch.Tensor] = None,
    target_logits: Optional[torch.Tensor] = None,
    simulate_bonus_sampling_info=None,
    simulated_bonus_seed: Optional[int] = None,
    out: Optional[BlockAccept] = None,
    block_accept_lens_out: Optional[torch.Tensor] = None,
) -> BlockAccept:
    """``out``: static buffers (the in-graph accept's) to copy the results into;
    ``block_accept_lens_out`` (with ``out``) gets accept_lens + cap_trim_lens.
    ``simulated_bonus_seed`` (with ``simulate_bonus_sampling_info``) seeds the bonus."""
    bs = correct_len.shape[0]
    if simulated_num_correct_drafts is not None:
        # The accept runs as served; only its length is replaced.
        correct_len = simulated_num_correct_drafts.repeat(bs).to(correct_len.dtype)
        if simulate_bonus_sampling_info is not None:
            assert target_logits is not None and simulated_bonus_seed is not None
            bonus = sample_simulated_bonus(
                target_logits=target_logits,
                correct_len=correct_len,
                greedy_bonus=bonus,
                sampling_info=simulate_bonus_sampling_info,
                bs=bs,
                verify_num_draft_tokens=verify_num_draft_tokens,
                seed=simulated_bonus_seed,
            )
        elif target_logits is not None:
            # The accept's bonus is the real-length row's; take the simulated row's argmax.
            bonus = (
                target_logits.index_select(
                    0, _simulated_rows(correct_len, verify_num_draft_tokens)
                )
                .argmax(dim=-1)
                .to(bonus.dtype)
                .view_as(bonus)
            )
    tp_sync.sync(sync_site, correct_len)
    tp_sync.sync(sync_site, bonus)
    tp_sync.sync(sync_site, cap_trim_lens)

    finalized = FinalizeAcceptLens.execute(
        correct_len=correct_len,
        cap_trim_lens=cap_trim_lens,
        prefix_lens=prefix_lens,
    )
    out_tokens = BuildOutTokens.execute(
        draft_tokens=draft_tokens,
        correct_len=correct_len,
        bonus=bonus,
        verify_num_draft_tokens=verify_num_draft_tokens,
        gamma=gamma,
    )
    accept = BlockAccept(
        num_correct_drafts=correct_len,
        bonus_tokens=bonus,
        cap_trim_lens=finalized.cap_trim_lens,
        accept_lens=finalized.commit_lens,
        new_seq_lens=finalized.new_seq_lens,
        tokens=out_tokens,
    )
    if out is not None:
        out.num_correct_drafts.copy_(accept.num_correct_drafts)
        out.bonus_tokens.copy_(accept.bonus_tokens)
        out.cap_trim_lens.copy_(accept.cap_trim_lens)
        out.accept_lens.copy_(accept.accept_lens)
        out.new_seq_lens.copy_(accept.new_seq_lens)
        out.tokens.copy_(accept.tokens)
        if block_accept_lens_out is not None:
            torch.add(
                accept.accept_lens, accept.cap_trim_lens, out=block_accept_lens_out
            )
        return out
    return accept


SGLANG_READS = {
    "srt/configs/model_execution.py": ("draft_model_scope",),
    "kernels/ops/embeddings/engram_hash.py": ("engram_commit_history",),
    "kernels/ops/sampling/__init__.py": ("argmax",),
    "kernels/ops/speculative/dspark/dspark_accept.py": (
        "AcceptGreedy",
        "FinalizeAcceptLens",
        "execute",
    ),
    "kernels/ops/speculative/dspark/dspark_verify_window.py": (
        "BuildOutTokens",
        "execute",
    ),
    "kernels/ops/speculative/dspark/simulated_bonus.py": (
        "simulated_bonus_partials_graph",
        # the side-stream launch writes the partials into the buffers built here
        "simulated_bonus_partials_graph(out)",
        "simulated_bonus_partials_width",
    ),
    "srt/managers/overlap_utils.py": (
        "FutureRelayBuffers",
        "new_seq_lens",
        "offer_future_relay_buffers",
        "output_tokens",
    ),
    "srt/sampling/verify_accept.py": (
        "BlockAccept",
        "num_correct_drafts",
        "bonus_tokens",
        "cap_trim_lens",
        "accept_lens",
        "new_seq_lens",
        "tokens",
    ),
    "srt/speculative/dspark_components/dspark_kv_inject.py": (
        "inject_target_hidden",
        "swa_ring_size",
    ),
    "srt/speculative/dspark_components/dspark_verify.py": (
        "DsparkVerifyEpilogue",
        # Overridden here; SGLang's capture_hook and __call__ call them by name.
        "_accept",
        "_static_epilogue",
        "capture_hook",
        "_draft_folds_static_commit",
        "_sim_bonus_args",
        "_simulated_rows",
        "_tp_sync",
        "bonus_buf",
        "cap_trim_lens_buf",
        "commit_ctx",
        "accept_lens_buf",
        "num_correct_drafts_buf",
        "folds_static_commit",
        "gamma",
        "inject_gate_buf",
        "max_bs",
        "new_seq_lens_buf",
        "out_tokens_buf",
        "read_accept",
        "sample_simulated_bonus",
        "sim_bonus",
        "sim_seed_buf",
        "sim_temperatures_buf",
        "simulate_fold",
        "simulated_num_correct_drafts",
        "stride",
        "verify_lens_buf",
    ),
    "srt/speculative/spec_tp_sync.py": (
        "DSPARK_ACCEPT_GRAPH",
        "DSPARK_ACCEPT_SAMPLE",
        "SpecTpSync",
        "SpecTpSyncSite",
        "enabled",
        "sync",
    ),
    "srt/layers/engram.py": ("history",),
    "srt/layers/logits_processor.py": ("hidden_states", "next_token_logits"),
    "srt/model_executor/forward_batch_info.py": (
        "input_ids",
        "out_cache_loc",
        "positions",
        "req_pool_indices",
        "seq_lens",
        "seq_lens_cpu",
        "batch_size",
    ),
    "srt/models/inkling2_mtp.py": ("store_verify_commit",),
}

SGLANG_REQUIRES = {
    "kernels/ops/speculative/dspark/simulated_bonus.py:simulated_bonus_partials_graph(out)": "sglang#TBD-BDSpark",
    "kernels/ops/speculative/dspark/simulated_bonus.py:simulated_bonus_partials_width": "sglang#TBD-BDSpark",
}
