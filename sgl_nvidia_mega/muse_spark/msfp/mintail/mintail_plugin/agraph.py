# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CUDA-graph the DFlash selector sampling accept (DFlashWorkerV2._selector_sampling_accept).

The eager region (dense q scatter, DSpark accept_sampling = top_k / temperature / softmax / dense target probs /
two torch.rand draws / split rejection kernels / bonus gather, q unscatter, casts) is ~35 small launches. Here it is
captured once per key and replayed.

Same kernels, same order, same inputs: bit-exact. The two torch.rand draws use torch's default CUDA generator, whose
graph-safe philox offsets make a replay draw what the eager call draws at the same generator state; a replay advances
the generator by the same increment, so TP ranks (which all replay at the same steps) stay in lockstep. Only the real
(sampled) accept is captured: SGLANG_SIMULATE_ACC_LEN's forced acceptance runs after this function, eagerly, so the
synthetic-acceptance toggle never touches a captured graph. Ragged verify (cutoff_verify_lens), top-p, min-p, seeded
sampling, block verification and stream capture keep the eager path, as do batches above MAX_BS.

Per key (bs, block, vocab, q width, dtypes, need_top_k, max_top_k, uniform_top_k_value): the first WARM_CALLS calls run
eagerly; the next call copies its inputs into static buffers (one batched small-copy kernel plus the fp32 logits copy),
warms the region once on the capture stream (the split sampler's scratch and FlashInfer's row states are cached per
stream; RNG state saved and restored around it, so the warm draw is not consumed), captures, and replays. Outputs are
copied out of the graph pool (one small-copy kernel) so nothing downstream aliases graph memory.

Buffer semantics match eager: accept_len is returned as the process-lifetime chain-verify buffer's accept_token_num
view (the captured split kernel writes it in place, exactly as the eager call does), and the chain buffers are never
regrown: a key is graphed only when the buffers sized at startup (DFlashWorkerV2.prewarm_sampling, the largest
non-greedy verify batch) already cover its bs. Something downstream keeps the startup buffer's address, so regrowing
(and freeing) it would hand later steps garbage commit lengths.

Every COUNTER_EVERY calls TP0 logs counters ("mintail agraph").
"""

from __future__ import annotations

import logging
import types

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/memory/small_copy.py": ("try_small_copy",),
    "srt/sampling/sampling_batch_info.py": ("SamplingFacts",),
    "srt/speculative/dflash_utils.py": ("_DFLASH_CHAIN_VERIFY_BUFFERS",),
    "srt/speculative/dflash_worker_v2.py": ("accept_sampling",),
}


logger = logging.getLogger("mintail_plugin")

MAX_BS = 8
WARM_CALLS = 2
COUNTER_EVERY = 2000


class _Entry:
    __slots__ = (
        "calls",
        "graph",
        "static",
        "outs",
        "dprobs",
        "si",
        "di",
        "keep",
        "failed",
    )

    def __init__(self):
        self.calls = 0
        self.graph = None
        self.static = None
        self.outs = None
        self.dprobs = None
        self.si = None
        self.di = None
        self.keep = None
        self.failed = False


class AcceptGraph:
    def __init__(self):
        import torch

        self.torch = torch
        self.entries = {}
        self.stream = None
        self.pool = None
        self.n = {"calls": 0, "replay": 0, "eager": 0, "capture": 0, "fail": 0}
        self.rank0 = None
        from sglang.kernels.ops.memory.small_copy import try_small_copy

        self.try_small_copy = try_small_copy

    # ------------------------------------------------------------------ helpers
    def _copy(self, dsts, srcs):
        if not self.try_small_copy(dsts, srcs):
            for d, s in zip(dsts, srcs):
                d.copy_(s)

    @staticmethod
    def _small_views(cand, cid, q, temps, topks):
        """2-D/1-D views the batched small-copy kernel takes (<= 8192 elements each)."""
        return [
            cand.reshape(cand.shape[0], -1),
            cid.reshape(-1, cid.shape[-1]),
            q.reshape(-1, q.shape[-1]),
            temps.reshape(-1),
            topks.reshape(-1),
        ]

    def _key(self, worker, candidates, logits, cid, q, si, di):
        return (
            int(candidates.shape[0]),
            int(candidates.shape[1]),
            tuple(logits.shape),
            logits.dtype,
            tuple(cid.shape),
            cid.dtype,
            tuple(q.shape),
            q.dtype,
            candidates.dtype,
            si.temperatures.dtype,
            tuple(si.temperatures.shape),
            si.top_ks.dtype,
            tuple(si.top_ks.shape),
            bool(si.facts.need_top_k),
            getattr(di, "max_top_k", None),
            getattr(di, "uniform_top_k_value", None),
        )

    def _eligible(self, worker, candidates, logits, cid, q, si, di, cutoff):
        torch = self.torch
        if cutoff is not None or si is None or di is None:
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        if bool(getattr(worker, "_block_verification", False)):
            return False
        # min-p renormalises in the dense verify (min_p_renorm_prob), which the static namespace below does not
        # carry, so min-p batches stay eager like top-p.
        facts = getattr(si, "facts", None)
        if facts is None or bool(facts.need_top_p) or bool(facts.need_min_p):
            return False
        if getattr(si, "sampling_seeds", None) is not None:
            return False
        if (
            getattr(si, "top_ks", None) is None
            or getattr(si, "temperatures", None) is None
        ):
            return False
        bs = int(candidates.shape[0])
        if bs < 1 or bs > MAX_BS or not logits.is_cuda or not logits.is_contiguous():
            return False
        # never regrow the process-lifetime chain buffers (see the module docstring)
        import sglang.srt.speculative.dflash_utils as dflash_utils

        cached = dflash_utils._DFLASH_CHAIN_VERIFY_BUFFERS.get(
            (logits.device.index, int(candidates.shape[1]))
        )
        if cached is None or int(cached["cap_bs"]) < bs:
            return False
        # the eager path would .item() the top_ks without a host max_top_k; host ints only (they key the graph)
        if not isinstance(getattr(di, "max_top_k", None), int):
            return False
        u = getattr(di, "uniform_top_k_value", None)
        if u is not None and not isinstance(u, int):
            return False
        return True

    # ------------------------------------------------------------------ body
    def _body(self, worker, ent, gamma, block):
        import sglang.srt.speculative.dflash_worker_v2 as w2

        torch = self.torch
        cand, logits, cid, q = (
            ent.static["cand"],
            ent.static["logits"],
            ent.static["cid"],
            ent.static["q"],
        )
        dp = ent.dprobs
        dp.scatter_(-1, cid, q.float())
        accept_len, bonus, cap = w2.accept_sampling(
            candidates=cand,
            target_logits=logits,
            draft_probs=dp,
            sampling_info=ent.si,
            draft_input=ent.di,
            gamma=gamma,
            verify_num_draft_tokens=block,
            cutoff_verify_lens=None,
            block_verification=bool(getattr(worker, "_block_verification", False)),
        )
        dp.scatter_(-1, cid, 0.0)
        return accept_len.to(torch.int32), bonus.to(torch.int64), cap

    def _capture(self, worker, ent, candidates, logits, cid, q, si, di):
        torch = self.torch
        import sglang.srt.speculative.dflash_utils as dflash_utils

        bs, block = int(candidates.shape[0]), int(candidates.shape[1])
        gamma, vocab = block - 1, int(logits.shape[-1])
        dev = logits.device
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=dev)
            self.pool = torch.cuda.graph_pool_handle()
        # The chain buffers already cover bs (_eligible); keep references to the ones the graph captures.
        ent.keep = dict(
            dflash_utils._DFLASH_CHAIN_VERIFY_BUFFERS.get((dev.index, block), {})
        )
        ent.static = {
            "cand": torch.empty_like(candidates),
            "logits": torch.empty_like(logits),
            "cid": torch.empty_like(cid),
            "q": torch.empty_like(q),
            "temps": torch.empty_like(si.temperatures),
            "topks": torch.empty_like(si.top_ks),
        }
        ent.dprobs = torch.zeros((bs, gamma, vocab), dtype=torch.float32, device=dev)
        # accept_sampling / build_speculative_verify_target_probs read si.facts, si.sampling_seeds and si.min_ps:
        # need_top_k from the key, no top-p / min-p / seed.
        from sglang.srt.sampling.sampling_batch_info import SamplingFacts

        ent.si = types.SimpleNamespace(
            temperatures=ent.static["temps"],
            top_ks=ent.static["topks"],
            top_ps=None,
            min_ps=None,
            sampling_seeds=None,
            facts=SamplingFacts(need_top_k=bool(si.facts.need_top_k)),
        )
        ent.di = types.SimpleNamespace(
            max_top_k=di.max_top_k, uniform_top_k_value=di.uniform_top_k_value
        )
        self._stage(ent, candidates, logits, cid, q, si)
        main = torch.cuda.current_stream(dev)
        s = self.stream
        s.wait_stream(main)
        rng = torch.cuda.get_rng_state(dev)
        with torch.cuda.stream(s):
            self._body(
                worker, ent, gamma, block
            )  # warm: per-stream scratch, compiled kernels
        s.synchronize()
        torch.cuda.set_rng_state(rng, dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            g, pool=self.pool, stream=s, capture_error_mode="thread_local"
        ):
            ent.outs = self._body(worker, ent, gamma, block)
        main.wait_stream(s)
        acc = ent.keep.get("accept_token_num")
        if acc is None or ent.outs[0].data_ptr() != acc.data_ptr():
            raise RuntimeError(
                "captured accept_len is not the chain buffer's accept_token_num view"
            )
        ent.graph = g
        self.n["capture"] += 1
        # every rank (the launcher's engage gate counts ranks)
        logger.warning(
            "mintail agraph: captured bs=%d block=%d vocab=%d q=%s top_k=%s (key %d, tp rank %s)",
            bs,
            block,
            vocab,
            tuple(q.shape),
            di.max_top_k,
            len(self.entries),
            getattr(worker, "_target_tp_rank", "?"),
        )

    def _stage(self, ent, candidates, logits, cid, q, si):
        st = ent.static
        self._copy(
            self._small_views(st["cand"], st["cid"], st["q"], st["temps"], st["topks"]),
            self._small_views(candidates, cid, q, si.temperatures, si.top_ks),
        )
        st["logits"].copy_(logits)

    def _out(self, ent):
        # accept_len: the chain buffer's accept_token_num view, as eager returns it; bonus / cap_trim_lens copied out
        torch = self.torch
        res = [torch.empty_like(t) for t in ent.outs[1:]]
        self._copy(res, list(ent.outs[1:]))
        return (ent.outs[0],) + tuple(res)

    # ------------------------------------------------------------------ entry
    def __call__(self, orig, worker, *args, **kw):
        torch = self.torch
        if self.rank0 is None:
            try:
                self.rank0 = int(getattr(worker, "_target_tp_rank", 0)) == 0
            except Exception:
                self.rank0 = True
        self.n["calls"] += 1
        if self.rank0 and self.n["calls"] % COUNTER_EVERY == 0:
            logger.warning("mintail agraph: %s", self.n)
        if args:
            return orig(worker, *args, **kw)
        candidates, logits = kw.get("candidates"), kw.get("next_token_logits")
        cid, q, si, di = (
            kw.get("candidate_ids"),
            kw.get("q_rows"),
            kw.get("sampling_info"),
            kw.get("draft_input"),
        )
        if (
            candidates is None
            or logits is None
            or cid is None
            or q is None
            or not self._eligible(
                worker, candidates, logits, cid, q, si, di, kw.get("cutoff_verify_lens")
            )
        ):
            self.n["eager"] += 1
            return orig(worker, *args, **kw)
        key = self._key(worker, candidates, logits, cid, q, si, di)
        ent = self.entries.get(key)
        if ent is None:
            ent = self.entries[key] = _Entry()
        if ent.failed:
            self.n["eager"] += 1
            return orig(worker, *args, **kw)
        ent.calls += 1
        if ent.graph is None:
            if ent.calls <= WARM_CALLS:
                self.n["eager"] += 1
                return orig(worker, *args, **kw)
            try:
                self._capture(worker, ent, candidates, logits, cid, q, si, di)
            except Exception as e:  # keep serving eagerly; never retry this key
                ent.failed, ent.graph = True, None
                self.n["fail"] += 1
                logger.warning(
                    "mintail agraph: capture failed for key %s: %r; eager from now on",
                    key,
                    e,
                )
                try:
                    torch.cuda.current_stream().wait_stream(self.stream)
                except Exception:
                    pass
                return orig(worker, *args, **kw)
        else:
            self._stage(ent, candidates, logits, cid, q, si)
        ent.graph.replay()
        self.n["replay"] += 1
        return self._out(ent)
