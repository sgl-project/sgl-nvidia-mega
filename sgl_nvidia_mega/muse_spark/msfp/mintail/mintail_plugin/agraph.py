"""MINTAIL-1 lever F: CUDA-graph the DFLASH selector sampling accept (DFlashWorkerV2._selector_sampling_accept).

The eager region (dense q scatter, DSpark accept_sampling = top_k / temperature / softmax / dense target probs /
two torch.rand draws / split rejection kernels / bonus gather, q unscatter, casts) is ~35 small launches: ~175 us of
device time at B1 for ~110 us of kernels, and ~1.1 ms of host time. Here it is captured once per key and replayed.

Same kernels, same order, same inputs: Q1 (bit-exact). The two torch.rand draws use torch's default CUDA generator,
whose graph-safe philox offsets make a replay draw what the eager call draws at the same generator state; a replay
advances the generator by the same increment, so TP ranks (which all replay at the same steps) stay in lockstep.
Only the real (sampled) accept is captured: SGLANG_SIMULATE_ACC_LEN's forced acceptance runs after this function, eagerly,
so the synthetic-acceptance toggle never touches a captured graph. Ragged verify (cutoff_verify_lens), top-p, seeded
sampling, block verification and stream capture keep the eager path.

Per key (bs, block, vocab, q width, dtypes, need_top_k, max_top_k, uniform_top_k_value): the first MT_AGRAPH_WARM calls
run eagerly; the next call copies its inputs into static buffers (one batched small-copy kernel plus the fp32 logits
copy), warms the region once on the capture stream (the split sampler's scratch and FlashInfer's row states are cached
per stream; RNG state saved and restored around it, so the warm draw is not consumed), captures, and replays. Outputs
are copied out of the graph pool (one small-copy kernel) so nothing downstream aliases graph memory.

Buffer semantics match eager (fix of 12-03 02:1x, MINTAIL-1 mt_stressFpg*): accept_len is returned as the
process-lifetime chain-verify buffer's accept_token_num view (the captured split kernel writes it in place, exactly as
the eager call does), and the chain buffers are never regrown: a key is graphed only when the buffers sized at startup
(DFlashWorkerV2.prewarm_sampling, the largest non-greedy verify batch) already cover its bs. The first version regrew
them to MAXBS at capture and returned fresh copies; with piecewise prefill graphs on, the first decode after an extend
then read float garbage as its commit length (num_correct ~1e9, IndexError in update_spec_correct_drafts_histogram on
every rank, within seconds of the queued extend -> decode stress). Something downstream keeps the startup buffer's
address, and the regrow freed it.

Env: MT_AGRAPH=1 enables; MT_AGRAPH_MAXBS (default 8); MT_AGRAPH_WARM (default 2); MT_AGRAPH_CHECK=N: for the first N
replays also run the eager original on the same inputs at the same RNG state and compare accept_len / bonus /
cap_trim_lens bitwise (TP0 logs "mintail agraph check"); every MT_AGRAPH_EVERY (default 2000) calls TP0 logs counters.
MT_AGRAPH_TRAIL=1 (diagnostics): keep the last 24 calls' paths; a negative or > 64 num_correct logs "mintail trail".
"""
from __future__ import annotations

import collections
import logging
import os
import types

logger = logging.getLogger("mintail_plugin")

_MAXBS = int(os.environ.get("MT_AGRAPH_MAXBS", "8"))
_WARM = int(os.environ.get("MT_AGRAPH_WARM", "2"))
_CHECK = int(os.environ.get("MT_AGRAPH_CHECK", "0"))
_EVERY = int(os.environ.get("MT_AGRAPH_EVERY", "2000"))
TRAIL = collections.deque(maxlen=24)


class _Entry:
    __slots__ = ("calls", "graph", "static", "outs", "dprobs", "si", "di", "keep", "failed")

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
        self.n = {"calls": 0, "replay": 0, "eager": 0, "capture": 0, "fail": 0, "check_ok": 0, "check_bad": 0}
        self.check_left = _CHECK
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
        return [cand.reshape(cand.shape[0], -1), cid.reshape(-1, cid.shape[-1]), q.reshape(-1, q.shape[-1]),
                temps.reshape(-1), topks.reshape(-1)]

    def _key(self, worker, candidates, logits, cid, q, si, di):
        # p1207: SamplingBatchInfo.need_top_k_sampling -> si.facts.need_top_k (SamplingFacts)
        return (int(candidates.shape[0]), int(candidates.shape[1]), tuple(logits.shape), logits.dtype,
                tuple(cid.shape), cid.dtype, tuple(q.shape), q.dtype, candidates.dtype,
                si.temperatures.dtype, tuple(si.temperatures.shape), si.top_ks.dtype, tuple(si.top_ks.shape),
                bool(si.facts.need_top_k), getattr(di, "max_top_k", None), getattr(di, "uniform_top_k_value", None))

    def _eligible(self, worker, candidates, logits, cid, q, si, di, cutoff):
        torch = self.torch
        if cutoff is not None or si is None or di is None:
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        if bool(getattr(worker, "_block_verification", False)):
            return False
        # p1207: need_top_p_sampling / sampling_seed -> si.facts.need_top_p / si.sampling_seeds; 1207 also adds
        # min-p to the dense verify (min_p_renorm_prob when facts.need_min_p), which the static namespace below does
        # not carry, so min-p batches stay eager like top-p.
        facts = getattr(si, "facts", None)
        if facts is None or bool(facts.need_top_p) or bool(facts.need_min_p):
            return False
        if getattr(si, "sampling_seeds", None) is not None:
            return False
        if getattr(si, "top_ks", None) is None or getattr(si, "temperatures", None) is None:
            return False
        bs = int(candidates.shape[0])
        if bs < 1 or bs > _MAXBS or not logits.is_cuda or not logits.is_contiguous():
            return False
        # never regrow the process-lifetime chain buffers (see the module docstring)
        from sglang.srt.speculative import dflash_utils
        cached = dflash_utils._DFLASH_CHAIN_VERIFY_BUFFERS.get((logits.device.index, int(candidates.shape[1])))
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
        cand, logits, cid, q = ent.static["cand"], ent.static["logits"], ent.static["cid"], ent.static["q"]
        dp = ent.dprobs
        dp.scatter_(-1, cid, q.float())
        accept_len, bonus, cap = w2.accept_sampling(
            candidates=cand, target_logits=logits, draft_probs=dp, sampling_info=ent.si, draft_input=ent.di,
            gamma=gamma, verify_num_draft_tokens=block, cutoff_verify_lens=None,
            block_verification=bool(getattr(worker, "_block_verification", False)))
        dp.scatter_(-1, cid, 0.0)
        return accept_len.to(torch.int32), bonus.to(torch.int64), cap

    def _capture(self, worker, ent, candidates, logits, cid, q, si, di):
        torch = self.torch
        from sglang.srt.speculative import dflash_utils
        bs, block = int(candidates.shape[0]), int(candidates.shape[1])
        gamma, vocab = block - 1, int(logits.shape[-1])
        dev = logits.device
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=dev)
            self.pool = torch.cuda.graph_pool_handle()
        # The chain buffers already cover bs (_eligible); keep references to the ones the graph captures.
        ent.keep = dict(dflash_utils._DFLASH_CHAIN_VERIFY_BUFFERS.get((dev.index, block), {}))
        ent.static = {"cand": torch.empty_like(candidates), "logits": torch.empty_like(logits),
                      "cid": torch.empty_like(cid), "q": torch.empty_like(q),
                      "temps": torch.empty_like(si.temperatures), "topks": torch.empty_like(si.top_ks)}
        ent.dprobs = torch.zeros((bs, gamma, vocab), dtype=torch.float32, device=dev)
        # p1207: 1207's accept_sampling / build_speculative_verify_target_probs read si.facts (truncates,
        # need_top_k, need_top_p, need_min_p), si.sampling_seeds and si.min_ps: same content as the 1119 namespace
        # (need_top_k from the key, no top-p / min-p / seed).
        from sglang.srt.sampling.sampling_batch_info import SamplingFacts
        ent.si = types.SimpleNamespace(temperatures=ent.static["temps"], top_ks=ent.static["topks"], top_ps=None,
                                       min_ps=None, sampling_seeds=None,
                                       facts=SamplingFacts(need_top_k=bool(si.facts.need_top_k)))
        ent.di = types.SimpleNamespace(max_top_k=di.max_top_k, uniform_top_k_value=di.uniform_top_k_value)
        self._stage(ent, candidates, logits, cid, q, si)
        main = torch.cuda.current_stream(dev)
        s = self.stream
        s.wait_stream(main)
        rng = torch.cuda.get_rng_state(dev)
        with torch.cuda.stream(s):
            self._body(worker, ent, gamma, block)  # warm: per-stream scratch, compiled kernels
        s.synchronize()
        torch.cuda.set_rng_state(rng, dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool, stream=s, capture_error_mode="thread_local"):
            ent.outs = self._body(worker, ent, gamma, block)
        main.wait_stream(s)
        acc = ent.keep.get("accept_token_num")
        if acc is None or ent.outs[0].data_ptr() != acc.data_ptr():
            raise RuntimeError("captured accept_len is not the chain buffer's accept_token_num view")
        ent.graph = g
        self.n["capture"] += 1
        # every rank (the launcher's engage gate counts ranks)
        logger.warning("mintail agraph: captured bs=%d block=%d vocab=%d q=%s top_k=%s (key %d, tp rank %s)", bs, block,
                       vocab, tuple(q.shape), di.max_top_k, len(self.entries), getattr(worker, "_target_tp_rank", "?"))

    def _stage(self, ent, candidates, logits, cid, q, si):
        st = ent.static
        self._copy(self._small_views(st["cand"], st["cid"], st["q"], st["temps"], st["topks"]),
                   self._small_views(candidates, cid, q, si.temperatures, si.top_ks))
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
        if self.rank0 and self.n["calls"] % _EVERY == 0:
            logger.warning("mintail agraph: %s", self.n)
        if args:
            return orig(worker, *args, **kw)
        candidates, logits = kw.get("candidates"), kw.get("next_token_logits")
        cid, q, si, di = kw.get("candidate_ids"), kw.get("q_rows"), kw.get("sampling_info"), kw.get("draft_input")
        if candidates is None or logits is None or cid is None or q is None or not self._eligible(
                worker, candidates, logits, cid, q, si, di, kw.get("cutoff_verify_lens")):
            self.n["eager"] += 1
            TRAIL.append((self.n["calls"], "eager-inelig", None if candidates is None else int(candidates.shape[0])))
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
            if ent.calls <= _WARM:
                self.n["eager"] += 1
                TRAIL.append((self.n["calls"], "eager-warm", int(candidates.shape[0])))
                return orig(worker, *args, **kw)
            try:
                self._capture(worker, ent, candidates, logits, cid, q, si, di)
            except Exception as e:  # keep serving eagerly; never retry this key
                ent.failed, ent.graph = True, None
                self.n["fail"] += 1
                logger.warning("mintail agraph: capture failed for key %s: %r; eager from now on", key, e)
                try:
                    torch.cuda.current_stream().wait_stream(self.stream)
                except Exception:
                    pass
                return orig(worker, *args, **kw)
        else:
            self._stage(ent, candidates, logits, cid, q, si)
        if self.check_left > 0:
            self.check_left -= 1
            rng = torch.cuda.get_rng_state(logits.device)
            ref = orig(worker, *args, **kw)
            ref = tuple(t.clone() for t in ref)
            torch.cuda.set_rng_state(rng, logits.device)
            ent.graph.replay()
            out = self._out(ent)
            ok = all(torch.equal(a, b) for a, b in zip(ref, out))
            self.n["check_ok" if ok else "check_bad"] += 1
            if self.rank0 and (not ok or self.check_left == 0):
                logger.warning("mintail agraph check: %s (last: ref %s graph %s)", self.n,
                               [t.tolist() for t in ref], [t.tolist() for t in out])
            self.n["replay"] += 1
            return out
        ent.graph.replay()
        self.n["replay"] += 1
        TRAIL.append((self.n["calls"], "replay", int(candidates.shape[0])))
        return self._out(ent)
