# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The vocab-parallel DFlash verify tail of the mintail3 and dtail1 slots: a ``DFlashVerifyTail`` that
``DFlashWorkerV2.make_verify_tail`` returns (SGLang asks it per sampled verify step).

Per eligible verify, every TP rank, one CUDA graph per shape runs, instead of the fp32 logits all-gather + full-vocab
top-k + dense [M, V] target probs + dense q scatter + 4096-tile chain sampler:
  local softcap + top-64 + argmax partials on the rank's shard -> all-gather of [M, 65] int64 per rank -> exact merge
  (vts.py below FlashInfer's FilteredTopK rows, vtl.py from there up to the large-M row cap)
  -> stock /T + softmax on [M, 64] (bitwise p) -> the stock two torch.rand draws -> one sparse chain kernel.
Declared numerics: accept_len bitwise; the bonus sums the residual mass in another order (vts.py).
With ``direct_shard``, a verify whose forward replayed a CUDA graph (rank-uniform) runs the graph on the verify graph's
own logits shard, keyed on its pointer (at most VD_PTRS per bs), instead of a staged copy.

Handed back to SGLang before any launch (``eligible`` False, reason logged once on TP rank 0): greedy, grammar or
logprobs, edited logits, no top-k or a top-p / min-p (the sparse probs skip their renormalisation), seeded, block
verification, max_top_k != 64, a selector sample that is not [bs, rows, 2^k], a shard layout the merge order does not
cover, FLASHINFER_TOPK_ALGO / SGLANG_SANITIZE_NAN_LOGITS set, and (``gather_check``) a TP group whose push all-gather
does not serve the exchange. A shard that is not an fp32 2-D contiguous [M, S] at ``support`` runs SGLang's gather
and selector accept (collective; rank-uniform), counted as "late".
"""

from __future__ import annotations

import logging
import os
import time
from typing import Callable, Optional

import msgspec

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/memory/small_copy.py": ("try_small_copy",),
    "kernels/ops/sampling/topk.py": ("radix_topk",),
    "srt/distributed/parallel_state.py": ("uses_push_all_gather",),
    "srt/runtime_context.py": ("get_parallel",),
    "srt/kernel_plugins/nvidia/dflash_binding.py": (
        "pull",
        "finish_deferred_gather",
        '"block_size"',
        '"block_verification"',
        '"selector_sample"',
        '"selector_sampling_accept"',
        '"target_logits_processor"',
    ),
    "srt/speculative/dflash_sparse_verify.py": (
        "DFlashVerifyTail",
        "eligible(verify)",
        "eligible(draft_input)",
        "eligible(shard_width)",
        "support(logits_shard)",
        "accept(candidate_ids)",
        "accept(q_rows)",
        "prewarm(selector_top_k)",
        "target_argmax(support)",
        "verify_ct",
    ),
    "srt/speculative/dflash_utils.py": ("chain_verify_buffers",),
    "srt/speculative/dflash_worker_v2.py": (
        "_selector_sampling_accept(draft_input)",
        "_selector_sampling_accept(cutoff_verify_lens)",
    ),
}

logger = logging.getLogger(__name__)

LOG_S = 60.0  # stats log period (seconds)
KSEL = 64  # the merged support width: the max_top_k the tail serves
WARM_CALLS = 2  # eager calls per graph key before it is captured
VD_PTRS = 4  # verify-graph shard pointers per bs (one per captured verify graph that can serve the bs)
LARGE_MIN_ROWS = 16  # FilteredTopK runs the local top-k only from 16 rows (flashinfer ShouldUseFilteredTopK)
# The DFlashBinding names the tail pulls
BINDING_NAMES = frozenset(
    {
        "block_size",
        "block_verification",
        "selector_sample",
        "selector_sampling_accept",
        "target_logits_processor",
    }
)


class _Round(msgspec.Struct):
    """What ``eligible`` saw of this verify, for ``support`` and ``accept``."""

    draft_input: object
    large: bool
    rows: int
    utk: Optional[int]


class _Late(msgspec.Struct):
    """``support`` gathered the full-vocabulary logits: ``accept`` runs SGLang's selector accept on them."""

    full: object


class _Graph:
    __slots__ = ("g", "outs", "static", "calls", "failed")

    def __init__(self):
        self.g, self.outs, self.static, self.calls, self.failed = (
            None,
            None,
            None,
            0,
            False,
        )


def _env_on(name: str) -> bool:
    return os.environ.get(name, "0").strip() not in ("", "0", "false", "False")


def _copy(dsts, srcs):
    from sglang.kernels.ops.memory.small_copy import try_small_copy

    if not try_small_copy(dsts, srcs):
        for d, s in zip(dsts, srcs):
            d.copy_(s)


def _pow2(n: int) -> bool:
    return n > 0 and not n & (n - 1)


class VerifyTail:
    """One per DFlash worker. ``large``: also serve M from FilteredTopK's rows up to ``max_rows_large()`` (vtl.py).
    ``gather_check``: require the TP group's push all-gather for the exchange. ``direct_shard``: run on the verify
    graph's own shard when ``verify_graph`` is set (dtail1 sets it per verify). ``after_tail``: called after each
    fused tail (dtail1's AP3 issues its side all-reduce there)."""

    def __init__(
        self,
        binding,
        *,
        name: str,
        slot_on: Callable[[], bool],
        large: bool,
        max_rows_large: Callable[[], int],
        gather_check: bool,
        direct_shard: bool,
    ):
        self._b = binding
        self._name = name
        self._slot_on = slot_on
        self._serve_large = large
        self._max_rows_large = max_rows_large
        self._gather_check = gather_check
        self._direct = direct_shard
        self.verify_ct = 0
        self.verify_graph = False
        self.after_tail: Optional[Callable[[], None]] = None
        self._bufs = {}  # large -> VtsBuffers, sized at prewarm
        self._softcap = None
        self._graphs = {}
        self._vd_ptrs = {}
        self._stream = self._pool = None
        self._round: Optional[_Round] = None
        self._why = {}
        self._late = self._vd = 0
        self._logged = set()
        self._t_log = 0.0

    # ---- DFlashVerifyTail
    def eligible(self, *, verify, draft_input, shard_width: int) -> bool:
        why = self._unserved(verify, draft_input, shard_width)
        self._count(why)
        return why is None

    def support(self, *, tp_group, logits_shard, max_top_k: int):
        import torch

        x = logits_shard
        if (
            x.dtype != torch.float32
            or x.dim() != 2
            or not x.is_contiguous()
            or x.shape[0] != self._round.rows
        ):
            self._late += 1
            self._log_once(
                ("late", str(x.dtype), x.dim()),
                "%s: late fallback (shard %s %s)",
                self._name,
                x.dtype,
                tuple(x.shape),
            )
            return _Late(full=self._b.finish_deferred_gather(x))
        return x  # the fused graph runs at the accept

    def accept(
        self,
        *,
        candidates,
        support,
        candidate_ids,
        q_rows,
        sampling_info,
        max_top_k: int,
    ):
        import torch

        rnd, self._round = self._round, None
        if isinstance(support, _Late):
            accept = self._b.pull("selector_sampling_accept")
            num_correct, bonus, _ = accept(
                candidates=candidates,
                next_token_logits=support.full,
                candidate_ids=candidate_ids,
                q_rows=q_rows,
                sampling_info=sampling_info,
                draft_input=rnd.draft_input,
                cutoff_verify_lens=None,
            )
            return num_correct, bonus
        atn, bo = self._fused(
            rnd, support, candidates, candidate_ids, q_rows, sampling_info
        )
        self.verify_ct += 1
        if self.after_tail is not None:
            self.after_tail()
        return atn.to(torch.int32), bo.to(torch.int64)

    def target_argmax(self, support):
        """The merged argmax rows the fused tail writes at ``accept`` (its merge output; the simulated acceptance
        reads them after the accept), instead of a second argmax over the shard. None on a late fallback: the
        worker takes the shard's."""
        rnd = self._round
        if rnd is None or isinstance(support, _Late):
            return None
        return self._bufs[rnd.large].outs(support.shape[0], KSEL)[2]

    def prewarm(
        self, *, device, block_size: int, selector_top_k: int, tp_group
    ) -> None:
        """Size the exchange and merge buffers for every covered row count and compile the kernels at one and two
        requests per path (no collective: the gathered payload is this rank's, repeated). The graphs themselves are
        captured at the first eligible steps: they hold the verify graph's shard and the in-graph all-gather."""
        import torch

        from ._vtail_v03 import filtered_topk_min_rows
        from .vts import VtsBuffers, multicta_chunk

        if not self._slot_on():
            return
        lp = self._b.pull("target_logits_processor")
        if lp is None:
            return
        V, W, r = int(lp.vocab_size), tp_group.world_size, tp_group.rank_in_group
        S = V // W
        if W * S != V or not _pow2(W) or S < 64 or W * 64 > 2048:
            return
        self._softcap = lp.final_logit_softcapping
        min_rows = filtered_topk_min_rows(V)
        if multicta_chunk(V) % S == 0:
            self._bufs[False] = VtsBuffers(
                device, S, r, W, min_rows - 1, multicta_chunk(V)
            )
        cap = self._max_rows_large()
        if self._serve_large and S > 16384 and cap >= max(min_rows, LARGE_MIN_ROWS):
            self._bufs[True] = VtsBuffers(device, S, r, W, cap, V)
        if not self._bufs:
            return
        for large, bufs in self._bufs.items():
            lo = max(min_rows, LARGE_MIN_ROWS) if large else 1
            for m in range(block_size, bufs.max_rows + 1, block_size):
                if m >= lo:
                    bufs.views(m)
                    bufs.outs(m, KSEL)
            logger.info(
                "%s: %s buffers rank %d/%d S %d C %d off %d rows <= %d",
                self._name,
                "vtl" if large else "vts",
                r,
                W,
                S,
                bufs.C,
                bufs.off,
                bufs.max_rows,
            )
        max_bs = max(b.max_rows for b in self._bufs.values()) // block_size
        if max_bs:
            from sglang.srt.speculative.dflash_utils import chain_verify_buffers

            chain_verify_buffers(bs=max_bs, draft_token_num=block_size, device=device)
        state = torch.cuda.get_rng_state(device)
        try:
            for large, bufs in self._bufs.items():
                lo = max(min_rows, LARGE_MIN_ROWS) if large else 1
                first = -(-lo // block_size)
                for bs in (first, first + 1):
                    if bs * block_size <= bufs.max_rows:
                        self._rehearse(
                            large, bufs, bs, block_size, selector_top_k, device, V, W
                        )
        finally:
            torch.cuda.set_rng_state(state, device)
        torch.cuda.synchronize(device)

    # ---- eligibility
    def _unserved(self, verify, draft_input, shard_width) -> Optional[str]:
        from sglang.srt.runtime_context import get_parallel

        from ._vtail_v03 import filtered_topk_min_rows
        from .vts import multicta_chunk

        if not self._slot_on():
            return "slot_off"
        batch = verify.batch
        info = batch.sampling_info
        facts = info.facts
        if facts.all_greedy:
            return "greedy"
        if batch.has_grammar or batch.return_logprob:
            return "grammar_logprob"
        if facts.edits_logits or info.sampling_mask_batch_indices is not None:
            return "adjusted"
        # top-p / min-p renormalise in the dense verify; the sparse probs here do not.
        if not facts.need_top_k or facts.need_top_p or facts.need_min_p:
            return "topk_topp_minp"
        if info.sampling_seeds is not None:
            return "seeded"
        if self._b.pull("block_verification"):
            return "block_verif"
        sample = self._b.pull("selector_sample")
        if sample is None:
            return "no_selector"
        cid = sample[0]
        if cid.dim() != 3 or not _pow2(int(cid.shape[-1])):
            return "selector_shape"
        # the draft input (not batch.spec_info, which holds the verify input by now) carries the round's top-k caps
        max_top_k = draft_input.max_top_k
        if not isinstance(max_top_k, int) or max_top_k != KSEL:
            return "max_top_k"
        utk = draft_input.uniform_top_k_value
        if utk is not None and not isinstance(utk, int):
            return "utk"
        V = int(self._b.pull("target_logits_processor").vocab_size)
        group = get_parallel().tp_group
        W, S = group.world_size, shard_width
        if W * S != V or not _pow2(W) or S < 64 or W * 64 > 2048:
            return "shape"
        M = len(batch.reqs) * int(self._b.pull("block_size"))
        large = M >= filtered_topk_min_rows(V)
        if large:
            # the local top-k on the padded shard must run FilteredTopK too
            if not self._serve_large:
                return "large_rows"
            if S <= 16384 or M < LARGE_MIN_ROWS:
                return "large_shape"
        elif multicta_chunk(V) % S:
            return "chunk"
        if os.environ.get("FLASHINFER_TOPK_ALGO") or _env_on(
            "SGLANG_SANITIZE_NAN_LOGITS"
        ):
            return "env"
        bufs = self._bufs.get(large)
        if bufs is None or bufs.S != S:
            return "no_prewarm"
        if M > bufs.max_rows:
            return "rows"
        if self._gather_check:
            # the exchange is a collective inside a CUDA graph; same buffer shapes on every rank: rank-uniform
            gath_in, gath_out = bufs.views(M)[3:5]
            if not group.uses_push_all_gather(gath_out, gath_in):
                return "no_push_ag"
        self._round = _Round(draft_input=draft_input, large=large, rows=M, utk=utk)
        return None

    # ---- the fused tail
    def _run(
        self,
        x,
        cand,
        cid,
        q,
        temps,
        topks,
        bonus,
        chain,
        *,
        bufs,
        large,
        M,
        W,
        V,
        utk,
        group,
    ):
        from sglang.kernels.ops.sampling.topk import radix_topk

        from .vtl import merge_stage_L
        from .vts import local_stage, merge_stage, sparse_accept, target_probs_sparse

        pay = local_stage(x, self._softcap, bufs, radix_topk)
        gath = bufs.views(M)[4]
        group.all_gather_into_tensor(gath, pay)
        out = bufs.outs(M, KSEL)
        if large:
            vals, ids, _ = merge_stage_L(gath, M, W, KSEL, out)
        else:
            vals, ids, _ = merge_stage(gath, M, W, KSEL, bufs.C, out)
        NS = cand.shape[1]
        probs = target_probs_sparse(vals, temps, topks, NS, V, KSEL, utk)
        return sparse_accept(cand, cid, q, probs, ids, V, chain, bonus, NS - 1)

    def _fused(self, rnd: _Round, shard, cand, cid, q, si):
        """Host per step: stage the shard (none on the verify graph's own shard) and the small inputs (one
        small_copy), replay, copy the bonus out. Collective inside: calls and captures are rank-uniform (same step
        count and shapes on every TP rank)."""
        import torch
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.speculative.dflash_utils import chain_verify_buffers

        M, S = shard.shape
        bs, block = cand.shape
        dev = cand.device
        group = get_parallel().tp_group
        W = group.world_size
        V = W * S
        bufs = self._bufs[rnd.large]
        ch = chain_verify_buffers(bs=bs, draft_token_num=block, device=dev)
        chain = (ch[0][:bs], ch[3], ch[4][:bs], ch[5][:bs])
        kw = dict(bufs=bufs, large=rnd.large, M=M, W=W, V=V, utk=rnd.utk, group=group)
        vd = 0
        if self._direct and self.verify_graph:
            ptrs = self._vd_ptrs.setdefault(bs, set())
            if shard.data_ptr() in ptrs or len(ptrs) < VD_PTRS:
                ptrs.add(shard.data_ptr())
                vd = shard.data_ptr()
            else:
                self._why["vd_ptr_cap"] = (
                    self._why.get("vd_ptr_cap", 0) + 1
                )  # served on a staged copy
        key = (
            vd,
            rnd.large,
            bs,
            block,
            M,
            S,
            tuple(cid.shape),
            cid.dtype,
            q.dtype,
            cand.dtype,
            si.temperatures.dtype,
            tuple(si.temperatures.shape),
            si.top_ks.dtype,
            rnd.utk,
            ch[5].data_ptr(),
        )
        ent = self._graphs.get(key)
        if ent is None:
            ent = self._graphs[key] = _Graph()
        ent.calls += 1
        if ent.g is None and (ent.failed or ent.calls <= WARM_CALLS):
            bonus = torch.empty(bs, dtype=torch.int64, device=dev)
            return self._run(
                shard, cand, cid, q, si.temperatures, si.top_ks, bonus, chain, **kw
            )
        srcs = [
            cand,
            cid.reshape(-1, cid.shape[-1]),
            q.reshape(-1, q.shape[-1]),
            si.temperatures.reshape(-1),
            si.top_ks.reshape(-1),
        ]
        if ent.g is None:
            st = {
                "x": shard if vd else torch.empty_like(shard),
                "cand": torch.empty_like(cand),
                "cid": torch.empty_like(cid),
                "q": torch.empty_like(q),
                "temps": torch.empty_like(si.temperatures),
                "topks": torch.empty_like(si.top_ks),
                "bonus": torch.empty(bs, dtype=torch.int64, device=dev),
            }
            st["dsts"] = [
                st["cand"],
                st["cid"].view(-1, cid.shape[-1]),
                st["q"].view(-1, q.shape[-1]),
                st["temps"].view(-1),
                st["topks"].view(-1),
            ]
            ent.static = st
            if not vd:
                st["x"].copy_(shard)
            _copy(st["dsts"], srcs)
            try:
                ent.g, ent.outs = self._capture(
                    lambda: self._run(
                        st["x"],
                        st["cand"],
                        st["cid"],
                        st["q"],
                        st["temps"],
                        st["topks"],
                        st["bonus"],
                        chain,
                        **kw,
                    ),
                    dev,
                )
                if ent.outs[0].data_ptr() != ch[5].data_ptr():
                    raise RuntimeError(
                        "captured accept_len is not the chain buffer's accept_token_num"
                    )
                self._log_once(
                    ("cap", bs, M, bool(vd)),
                    "%s: captured the fused tail bs=%d M=%d direct=%s",
                    self._name,
                    bs,
                    M,
                    bool(vd),
                )
            except Exception as e:  # noqa: BLE001
                ent.failed, ent.g = True, None
                logger.warning(
                    "%s: fused tail capture failed (bs=%d): %r; eager",
                    self._name,
                    bs,
                    e,
                )
                torch.cuda.current_stream().wait_stream(self._stream)
                bonus = torch.empty(bs, dtype=torch.int64, device=dev)
                return self._run(
                    shard, cand, cid, q, si.temperatures, si.top_ks, bonus, chain, **kw
                )
        else:
            st = ent.static
            if vd:
                self._vd += 1
            else:
                st["x"].copy_(shard)
            _copy(st["dsts"], srcs)
        ent.g.replay()
        atn, bo_s = ent.outs
        bo = torch.empty(bs, dtype=torch.int64, device=dev)
        bo.copy_(bo_s)
        return atn, bo

    def _capture(self, fn, dev):
        """Warm fn on the capture stream, restore the RNG state, then capture it (the coins are drawn inside)."""
        import torch

        if self._stream is None:
            self._stream = torch.cuda.Stream(device=dev)
            self._pool = torch.cuda.graph_pool_handle()
        s = self._stream
        main = torch.cuda.current_stream(dev)
        s.wait_stream(main)
        state = torch.cuda.get_rng_state(dev)
        with torch.cuda.stream(s):
            fn()  # warm on the capture stream (per-stream scratch)
        s.synchronize()
        torch.cuda.set_rng_state(state, dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            g, pool=self._pool, stream=s, capture_error_mode="thread_local"
        ):
            outs = fn()
        main.wait_stream(s)
        return g, outs

    def _rehearse(self, large, bufs, bs, block, selector_top_k, dev, V, W):
        """One eager tail on zeros with the payload repeated in place of the all-gather: compiles every kernel."""
        import torch
        from sglang.kernels.ops.sampling.topk import radix_topk
        from sglang.srt.speculative.dflash_utils import chain_verify_buffers

        from .vtl import merge_stage_L
        from .vts import local_stage, merge_stage, sparse_accept, target_probs_sparse

        M = bs * block
        x = torch.zeros((M, bufs.S), dtype=torch.float32, device=dev)
        pay = local_stage(x, self._softcap, bufs, radix_topk)
        gath = pay.repeat(W, 1)
        out = bufs.outs(M, KSEL)
        if large:
            vals, ids, _ = merge_stage_L(gath, M, W, KSEL, out)
        else:
            vals, ids, _ = merge_stage(gath, M, W, KSEL, bufs.C, out)
        temps = torch.ones((bs, 1), dtype=torch.float32, device=dev)
        topks = torch.full((bs,), KSEL, dtype=torch.int32, device=dev)
        probs = target_probs_sparse(vals, temps, topks, block, V, KSEL, None)
        ch = chain_verify_buffers(bs=bs, draft_token_num=block, device=dev)
        cand = torch.zeros((bs, block), dtype=torch.int64, device=dev)
        cid = torch.zeros(
            (bs, block - 1, selector_top_k), dtype=torch.int64, device=dev
        )
        q = torch.zeros(
            (bs, block - 1, selector_top_k), dtype=torch.float32, device=dev
        )
        bonus = torch.empty(bs, dtype=torch.int64, device=dev)
        sparse_accept(
            cand,
            cid,
            q,
            probs,
            ids,
            V,
            (ch[0][:bs], ch[3], ch[4][:bs], ch[5][:bs]),
            bonus,
            block - 1,
        )

    # ---- counters
    def _count(self, why):
        if why is not None:
            self._why[why] = self._why.get(why, 0) + 1
            if why not in ("slot_off", "greedy"):
                self._log_once(
                    ("why", why),
                    "%s: verify handed back to SGLang (%s)",
                    self._name,
                    why,
                )
        now = time.time()
        if now - self._t_log >= LOG_S and self._rank0():
            self._t_log = now
            logger.info(
                "%s stats on=%d late=%d vdirect=%d graphs=%d stock=%s",
                self._name,
                self.verify_ct,
                self._late,
                self._vd,
                sum(g.g is not None for g in self._graphs.values()),
                dict(sorted(self._why.items())),
            )

    def _log_once(self, key, msg, *a):
        if key not in self._logged and self._rank0():
            self._logged.add(key)
            logger.warning(msg, *a)

    @staticmethod
    def _rank0() -> bool:
        from sglang.srt.runtime_context import get_parallel

        return get_parallel().tp_group.rank_in_group == 0
