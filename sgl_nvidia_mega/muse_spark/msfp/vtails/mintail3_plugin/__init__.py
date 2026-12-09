"""mintail3 (MINTAIL-3, msfp): vtail-s = vocab-parallel small-M DFLASH verify tail + sparse rejection sampler, as an
SGLang general plugin (``sglang.srt.plugins`` entry point mintail3; kernels and the exactness argument in vts.py).

Scope: the TEP16 / TP8 C1-C8 decode tail (M = bs * 8 < 49 verify rows at V 202048, where stock top-k runs flashinfer's
multi-CTA radix path), selector (DFlash2) sampling branch of DFlashWorkerV2._accept_block, top-k 64 sampling.
Per verify step, every TP rank, instead of the 6.5 MB fp32 logits all-gather + full-vocab top-k + dense [M, V] target
probs + dense q scatter + 4096-tile chain sampler:
  local softcap + top-64 + argmax partials on the rank's shard -> 4 KB/rank all-gather (agx) -> exact merge (Q1)
  -> stock /T + softmax on [M, 64] (bitwise p) -> the stock two torch.rand draws -> one sparse chain kernel
     (accept_len Q1; bonus Q2: residual mass summed in a different order).
Synthetic acceptance: target_predict = the merged argmax (== stock sampling_argmax, Q1); it is not used to optimise
anything (Q10): the real sampler always runs and draws the stock coins.

Hooks:
  AROUND DFlashWorkerV2.forward_batch_generation   step context, step counter (rank-uniform mode), timer, and (once)
                                                   an INSTANCE override of _selector_sampling_accept, so this plugin
                                                   sits outside any class-level hooks (mintail agraph) on that method
  AROUND LogitsProcessor.finish_deferred_gather    eligible -> local stage + exchange + merge; returns the shard
  AROUND dflash_utils.apply_dflash_simulated_acceptance   on that shard: target_predict = merged argmax
  AROUND DFlashWorkerV2._accept_block               timer mark only (MT3_TIMER=1)
Eligible step (else stock, counted): sampling batch, no grammar / logprobs, unadjusted logits, need_top_k and not
top_p, draft_input.max_top_k == 64 (host int), selector draft, fp32 2D contiguous shard, W * S == V, C % S == 0,
M < flashinfer FilteredTopK rows, M % block == 0, no FLASHINFER_TOPK_ALGO / SGLANG_SANITIZE_NAN_LOGITS.
A ragged (cutoff_verify_lens) or otherwise unexpected accept call after an engaged gather runs the stock gather then
(collective; rank-uniform conditions) and the stock accept (counted as "late_fallback").

Env:
  MT3_VTS            0 (stock) | 1 | alt  (alt: mode flips every MT3_VTS_ALT verify steps, rank-uniform step count;
                     same-server A/B)
  MT3_VTS_ALT        steps per alt block (default 64)
  MT3_VTS_GRAPH      1 (default): CUDA-graph the post-exchange region (merge, probs, coins, sampler) per bs
  MT3_VTS_GRAPH_A    1: also graph the local stage + exchange + merge (exchange must be agx: AGX=1)  (default 0)
  MT3_VTS_CHECK_EVERY N: every N engaged steps also run the stock gather + stock accept on the same inputs at the
                     same RNG state; TP0 logs "mintail3 check" (top-k / argmax / accept_len bitwise, bonus mismatches)
  MT3_TIMER          1: device timer (CUDA events, no syncs) per mode: tail = finish_deferred_gather entry ->
                     _accept_block exit, step = forward_batch_generation entry -> next entry; TP0 logs
                     "mintail3 timer" every MT3_TIMER_EVERY (200) steps per mode
  MT3_LOG_S          60: counters ("mintail3 stats")
"""
from __future__ import annotations

import logging
import os
import statistics
import threading
import time
import types

logger = logging.getLogger("mintail3")

_tls = threading.local()
_st = {"bufs": {}, "shard": None, "res": None, "full": None, "n_steps": 0, "n_on": 0, "n_stock": 0, "why": {},
       "t_log": 0.0, "logged": set(), "graphs": {}, "late": 0, "chk": None}


def _env(name, default="0"):
    return os.environ.get(name, default).strip()


def _env_on(name, default="0"):
    return _env(name, default) not in ("", "0", "false", "False")


def _log_once(key, msg, *a):
    if key not in _st["logged"]:
        _st["logged"].add(key)
        logger.warning(msg, *a)


def _rank0():
    try:
        from sglang.srt.runtime_context import get_parallel
        return get_parallel().tp_group.rank_in_group == 0
    except Exception:
        return True


# ----------------------------------------------------------------------------------------------- device timer
class _Timer:
    def __init__(self):
        import torch
        self.torch = torch
        self.every = int(_env("MT3_TIMER_EVERY", "200"))
        self.pool, self.pend, self.rows = [], [], {}
        self.cur = None
        self.rank0 = None

    def _ev(self):
        e = self.pool.pop() if self.pool else self.torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def begin(self, bs, mode):
        if self.torch.cuda.is_current_stream_capturing():
            return
        if self.cur is not None:
            self.pend.append(self.cur)
        self.cur = {"s0": self._ev(), "bs": bs, "mode": mode, "hs0": time.perf_counter()}
        self._drain()

    def mark(self, name):
        if self.cur is None or self.torch.cuda.is_current_stream_capturing():
            return
        if name == "a1" and "g0" in self.cur:
            self.cur["ahead"] = 0 if self.cur["g0"].query() else 1  # host reached a1 before the device reached g0
        self.cur[name] = self._ev()
        self.cur["h" + name] = time.perf_counter()

    def set_mode(self, mode):
        if self.cur is not None:
            self.cur["mode"] = mode

    def _drain(self):
        while self.pend and self.cur is not None:
            st = self.pend[0]
            nxt = self.pend[1] if len(self.pend) > 1 else self.cur
            if not nxt["s0"].query():
                return
            self.pend.pop(0)
            if "g0" in st and "a1" in st:
                r = self.rows.setdefault(st["mode"], [])
                r.append((st["bs"], st["g0"].elapsed_time(st["a1"]) * 1e3, st["s0"].elapsed_time(nxt["s0"]) * 1e3,
                          st["a1"].elapsed_time(st["e9"]) * 1e3 if "e9" in st else -1.0,
                          (st["ha1"] - st["hg0"]) * 1e6, st.get("ahead", -1), (nxt["hs0"] - st["hs0"]) * 1e6))
                if len(r) >= self.every:
                    self._report(st["mode"])
            self.pool.extend(v for k, v in st.items() if k in ("s0", "g0", "a1", "e9"))

    def _report(self, mode):
        rows = self.rows.pop(mode)
        if not self.rank0:
            return
        tails = sorted(r[1] for r in rows)
        steps = sorted(r[2] for r in rows)
        q = lambda v, f: v[min(len(v) - 1, int(f * len(v)))]
        med = lambda i: statistics.median(r[i] for r in rows)
        logger.warning("mintail3 timer mode=%s n=%d bs_mean=%.2f tail_med=%.1f tail_p10=%.1f tail_p90=%.1f "
                       "step_med=%.1f step_p10=%.1f step_p90=%.1f post_med=%.1f htail_med=%.1f hstep_med=%.1f "
                       "ahead=%.2f t=%.3f", mode, len(rows),
                       sum(r[0] for r in rows) / len(rows), statistics.median(tails), q(tails, 0.1), q(tails, 0.9),
                       statistics.median(steps), q(steps, 0.1), q(steps, 0.9), med(3), med(4), med(6),
                       sum(r[5] for r in rows) / len(rows), time.time())


_T = None


def _timer():
    global _T
    if _T is None and _env_on("MT3_TIMER"):
        _T = _Timer()
    return _T


# ----------------------------------------------------------------------------------------------- mode / eligibility
def _mode_on(n):
    m = _env("MT3_VTS", "0")
    if m == "alt":
        return (n // max(1, int(_env("MT3_VTS_ALT", "64")))) % 2 == 1
    return m not in ("", "0", "false", "False")


def _count(ok, why=None):
    if ok:
        _st["n_on"] += 1
    else:
        _st["n_stock"] += 1
        _st["why"][why] = _st["why"].get(why, 0) + 1
    now = time.time()
    if now - _st["t_log"] >= float(_env("MT3_LOG_S", "60")):
        _st["t_log"] = now
        if _rank0():
            flag = sum(int(b.flag.item()) for b in _st["bufs"].values()) if _st["bufs"] else 0
            c = _st["chk"]
            chk = "" if c is None else (f" check_steps={c['n']} topk_bad={c['topk_bad']} argmax_bad={c['am_bad']} "
                                        f"len_bad={c['len_bad']} bonus_bad={c['bonus_bad']}/{c['rows']}")
            logger.warning("mintail3 stats steps=%d on=%d stock=%d late_fallback=%d why=%s graphs=%s pad_picks=%d%s",
                           _st["n_steps"], _st["n_on"], _st["n_stock"], _st["late"], dict(sorted(_st["why"].items())),
                           sorted(str(k) for k in _st["graphs"]), flag, chk)


def _eligible(lp, logits):
    import torch
    ctx = getattr(_tls, "ctx", None)
    if ctx is None:
        return False, "no_ctx", 0
    worker, batch, di0, on = ctx
    if not on:
        return False, "mode_off", 0
    # p1207: SGLang 1207 (11249fb587ad) has its own vocab-parallel sparse verify (DFlashSparseVerify,
    # SGLANG_OPT_DFLASH_SPARSE_VERIFY, default = SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION): when the worker built
    # one, an eligible step never reaches finish_deferred_gather (sparse_on_shard), so vts yields to it.
    if getattr(worker, "_sparse_verify", None) is not None:
        _log_once("native_sv", "mintail3: 1207 native sparse verify active (worker._sparse_verify): vts yields")
        return False, "native_sparse_verify", 0
    si = getattr(batch, "sampling_info", None)
    # p1207: SamplingBatchInfo.is_all_greedy / need_top_k_sampling / need_top_p_sampling / sampling_seed moved to
    # si.facts (SamplingFacts) and si.sampling_seeds.
    facts = getattr(si, "facts", None)
    if si is None or facts is None or facts.all_greedy:
        return False, "greedy", 0
    if batch.has_grammar or batch.return_logprob:
        return False, "grammar_logprob", 0
    if getattr(worker, "_selector_sample", None) is None:
        return False, "no_selector", 0
    if bool(getattr(worker, "_block_verification", False)):
        return False, "block_verif", 0
    # p1207: dflash_worker_v2._verify_logits_unadjusted is gone; its 1207 form is facts.edits_logits (grammar,
    # watermark, penalties, logit bias, custom logit processors, NaN sanitize) plus no sampling-mask capture rows,
    # the same test 1207's DFlashSparseVerify.eligible uses for "the shard is the model's logits".
    if (facts.edits_logits or getattr(si, "sampling_mask_batch_indices", None) is not None
            or getattr(si, "acc_linear_penalties", None) is not None):
        return False, "adjusted", 0
    # 1207 also renormalises min-p in the dense verify (min_p_renorm_prob); the sparse probs here do not.
    if not bool(facts.need_top_k) or bool(facts.need_top_p) or bool(facts.need_min_p):
        return False, "topk_topp", 0
    if getattr(si, "sampling_seeds", None) is not None:
        return False, "seeded", 0
    di = di0 if di0 is not None else getattr(batch, "spec_info", None)
    ksel = getattr(di, "max_top_k", None)
    if not isinstance(ksel, int) or ksel != 64:
        return False, f"max_top_k={ksel if isinstance(ksel, int) and ksel < (1 << 20) else 'ALL'}", 0
    u = getattr(di, "uniform_top_k_value", None)
    if u is not None and not isinstance(u, int):
        return False, "utk", 0
    if logits.dtype != torch.float32 or logits.dim() != 2 or not logits.is_contiguous() or not logits.is_cuda:
        return False, "layout", 0
    from sglang.srt.runtime_context import get_parallel
    from ._vtail_v03 import filtered_topk_min_rows
    from .vts import multicta_chunk
    group = get_parallel().tp_group
    M, S = logits.shape
    V = int(lp.vocab_size)
    W = group.world_size
    if W * S != V or W & (W - 1) or S < 64 or W * 64 > 2048:
        return False, "shape", 0
    if multicta_chunk(V) % S:
        return False, "chunk", 0
    block = int(worker.block_size)
    if M != len(batch.reqs) * block:
        return False, "rows", 0
    if M >= filtered_topk_min_rows(V):
        return False, "large_m", 0
    # The exactness argument (vts.py) pins FlashInfer's RadixTopKMultiCTA chunking / ShouldUseFilteredTopK; between
    # 0.7.4 (1119) and 0.7.5.post1 (1207) include/flashinfer/topk.cuh only gained three barriers (no order or dispatch
    # change; csrc/topk.cu and flashinfer/topk.py unchanged).
    if os.environ.get("FLASHINFER_TOPK_ALGO") or _env_on("SGLANG_SANITIZE_NAN_LOGITS"):
        return False, "env", 0
    return True, None, ksel


def _bufs_for(logits, rank, world, V):
    from .vts import VtsBuffers, multicta_chunk
    key = (logits.device.index, rank, world, logits.shape[1])
    b = _st["bufs"].get(key)
    if b is None:
        b = VtsBuffers(logits.device, logits.shape[1], rank, world, 48, multicta_chunk(V))
        _st["bufs"][key] = b
        _log_once(("bufs", key), "mintail3: vts buffers rank %d/%d S %d C %d off %d", rank, world, logits.shape[1],
                  b.C, b.off)
    return b


# ----------------------------------------------------------------------------------------------- graphs
class _Graph:
    """One captured region; inputs staged by the caller into its static tensors."""
    __slots__ = ("g", "outs", "static", "calls", "failed")

    def __init__(self):
        self.g, self.outs, self.static, self.calls, self.failed = None, None, None, 0, False


def _capture(fn, dev, rng=True):
    import torch
    if _st.get("stream") is None:
        _st["stream"] = torch.cuda.Stream(device=dev)
        _st["pool"] = torch.cuda.graph_pool_handle()
    s = _st["stream"]
    main = torch.cuda.current_stream(dev)
    s.wait_stream(main)
    state = torch.cuda.get_rng_state(dev) if rng else None
    with torch.cuda.stream(s):
        fn()  # warm on the capture stream (per-stream scratch)
    s.synchronize()
    if rng:
        torch.cuda.set_rng_state(state, dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=_st["pool"], stream=s, capture_error_mode="thread_local"):
        outs = fn()
    main.wait_stream(s)
    return g, outs


def _copy(dsts, srcs):
    from sglang.kernels.ops.memory.small_copy import try_small_copy
    if not try_small_copy(dsts, srcs):
        for d, s in zip(dsts, srcs):
            d.copy_(s)


# ----------------------------------------------------------------------------------------------- stage A
def _stage_a(lp, logits, ksel):
    """local stage + exchange + merge -> (vals, ids, am) persistent buffers."""
    import torch
    from sglang.kernels.ops.sampling.topk import radix_topk
    from sglang.srt.runtime_context import get_parallel
    from .vts import local_stage, merge_stage
    group = get_parallel().tp_group
    W, r = group.world_size, group.rank_in_group
    M = logits.shape[0]
    V = int(lp.vocab_size)
    bufs = _bufs_for(logits, r, W, V)
    softcap = lp.final_logit_softcapping

    def run(x):
        pay = local_stage(x, softcap, bufs, radix_topk)
        gath = bufs.views(M)[4]
        group.all_gather_into_tensor(gath, pay)
        return merge_stage(gath, M, W, ksel, bufs.C, bufs.outs(M, ksel))

    if not (_env_on("MT3_VTS_GRAPH_A") and _env_on("AGX")):
        return run(logits)
    key = ("A", M, ksel)
    ent = _st["graphs"].get(key)
    if ent is None:
        ent = _st["graphs"][key] = _Graph()
    ent.calls += 1
    if ent.failed or ent.calls <= 2:
        return run(logits)
    if ent.g is None:
        ent.static = torch.empty_like(logits)
        ent.static.copy_(logits)
        try:
            ent.g, ent.outs = _capture(lambda: run(ent.static), logits.device, rng=False)
            _log_once(key, "mintail3: captured stage A M=%d", M)
        except Exception as e:
            ent.failed = True
            logger.warning("mintail3: stage A capture failed (M=%d): %r; eager", M, e)
            torch.cuda.current_stream().wait_stream(_st["stream"])
            return run(logits)
    else:
        ent.static.copy_(logits)
    ent.g.replay()
    return ent.outs


# ----------------------------------------------------------------------------------------------- hooks
def _fbg_around(original, self, *args, **kwargs):
    batch = args[0] if args else kwargs.get("batch")
    prev = getattr(_tls, "ctx", None)
    on = False
    t = None
    if batch is not None:
        try:
            fm = batch.forward_mode
            if fm.is_decode() or fm.is_target_verify():
                n = _st["n_steps"]
                _st["n_steps"] = n + 1
                on = _mode_on(n)
                t = _timer()
                if t is not None:
                    if t.rank0 is None:
                        t.rank0 = int(getattr(self, "_target_tp_rank", 0) or 0) == 0
                    t.begin(len(batch.reqs), "vts_off" if not on else "vts_pend")
        except Exception:
            pass
    if "_selector_sampling_accept" not in self.__dict__:
        cls_fn = type(self)._selector_sampling_accept
        self._selector_sampling_accept = types.MethodType(lambda w, **kw: _ssa(cls_fn, w, **kw), self)
        _log_once("inst", "mintail3: instance override of _selector_sampling_accept installed (outer: %s)",
                  getattr(cls_fn, "__qualname__", cls_fn))
    _tls.ctx = (self, batch, getattr(batch, "spec_info", None) if batch is not None else None, on)
    try:
        return original(self, *args, **kwargs)
    finally:
        if t is not None:
            t.mark("e9")
        _tls.ctx = prev
        _st["shard"] = None
        _st["res"] = None
        _st["full"] = None
        _st["meta"] = None


def _fdg_around(original, self, logits):
    t = _timer()
    if t is not None:
        t.mark("g0")
    ok, why, ksel = _eligible(self, logits)
    ctx = getattr(_tls, "ctx", None)
    if why != "mode_off" or (ctx is not None and ctx[3]):
        _count(ok, why)
    if not ok:
        if t is not None:
            t.set_mode("vts_off" if why == "mode_off" else "vts_inelig")
        return original(self, logits)
    _st["shard"] = logits
    _st["lp"] = (original, self)
    if _fuse_on():
        _st["res"] = None  # stage A runs inside the fused graph at the accept call (_ssa)
        _st["meta"] = (ksel, int(self.vocab_size))
    else:
        vals, ids, am = _stage_a(self, logits, ksel)
        _st["res"] = (vals, ids, am, ksel, int(self.vocab_size))
    if t is not None:
        t.set_mode("vts_on")
    ce = int(_env("MT3_VTS_CHECK_EVERY", "0") or 0)
    if ce > 0 and _st["n_on"] % ce == 0:
        _st["full"] = original(self, logits)  # collective; n_on is rank-uniform
        if t is not None:
            t.set_mode("vts_chk")
    return logits


def _simacc_around(original, *args, **kwargs):
    nl = kwargs.get("next_token_logits")
    if nl is not None and nl is _st["shard"] and not args:
        if _st["res"] is not None:
            if kwargs.get("target_predict") is None:
                bs, block = kwargs["candidates"].shape
                kwargs["target_predict"] = _st["res"][2].view(bs, block)
        else:  # fused mode, accept not engaged (late fallback): the stock gathered logits
            if _st["full"] is None:
                orig_fdg, lp = _st["lp"]
                _st["full"] = orig_fdg(lp, nl)
            kwargs["next_token_logits"] = _st["full"]
    return original(*args, **kwargs)


def _accept_around(original, self, *args, **kwargs):
    out = original(self, *args, **kwargs)
    t = _timer()
    if t is not None:
        t.mark("a1")
    return out


def _post_region(cand, cid, q, temps, topks, vals, ids, V, utk, chain, bonus, gamma):
    from .vts import target_probs_sparse, sparse_accept
    NS = cand.shape[1]
    probs = target_probs_sparse(vals, temps, topks, NS, V, vals.shape[1], utk)
    atn, bo = sparse_accept(cand, cid, q, probs, ids, V, chain, bonus, gamma)
    return atn, bo


def _ssa(cls_fn, worker, **kw):
    """Instance override of DFlashWorkerV2._selector_sampling_accept."""
    import torch
    nl = kw.get("next_token_logits")
    fused = _st.get("meta") is not None
    if nl is None or nl is not _st["shard"] or (_st["res"] is None and not fused):
        return cls_fn(worker, **kw)
    cand, cid, q = kw["candidates"], kw["candidate_ids"], kw["q_rows"]
    si, di = kw["sampling_info"], kw["draft_input"]
    if kw.get("cutoff_verify_lens") is not None or cid.dim() != 3 or cid.shape[-1] & (cid.shape[-1] - 1):
        # late fallback: the stock gather (collective, rank-uniform) + the stock accept
        _st["late"] += 1
        orig_fdg, lp = _st["lp"]
        full = _st["full"] if _st["full"] is not None else orig_fdg(lp, nl)
        _st["full"] = full
        kw["next_token_logits"] = full
        return cls_fn(worker, **kw)
    if fused:
        return _fused(cls_fn, worker, kw, cand, cid, q, si, di)
    vals, ids, am, ksel, V = _st["res"]
    from sglang.srt.speculative import dflash_utils as du
    bs, block = cand.shape
    gamma = block - 1
    dev = cand.device
    cached = du._DFLASH_CHAIN_VERIFY_BUFFERS.get((dev.index, block))
    use_graph = _env_on("MT3_VTS_GRAPH", "1") and cached is not None and int(cached["cap_bs"]) >= bs
    if not use_graph:
        chain = du._get_or_create_chain_verify_buffers(bs=bs, draft_token_num=block, device=dev)
        chain = (chain[0][:bs], chain[3], chain[4][:bs], chain[5][:bs])
    else:
        chain = (cached["retrieve_index"][:bs], cached["predicts"], cached["accept_index"][:bs],
                 cached["accept_token_num"][:bs])
    full = _st["full"]
    rng_state = torch.cuda.get_rng_state(dev) if full is not None else None
    utk = getattr(di, "uniform_top_k_value", None)
    if not use_graph:
        bonus = torch.empty(bs, dtype=torch.int64, device=dev)
        atn, bo = _post_region(cand, cid, q, si.temperatures, si.top_ks, vals, ids, V, utk, chain, bonus, gamma)
        out = (atn, bo, torch.zeros_like(atn))
    else:
        key = ("B", bs, block, tuple(cid.shape), cid.dtype, q.dtype, cand.dtype, si.temperatures.dtype,
               tuple(si.temperatures.shape), si.top_ks.dtype, ksel, utk, vals.data_ptr(), ids.data_ptr())
        ent = _st["graphs"].get(key)
        if ent is None:
            ent = _st["graphs"][key] = _Graph()
        ent.calls += 1
        if ent.g is None and not ent.failed and ent.calls > 2:
            st = {"cand": torch.empty_like(cand), "cid": torch.empty_like(cid), "q": torch.empty_like(q),
                  "temps": torch.empty_like(si.temperatures), "topks": torch.empty_like(si.top_ks),
                  "bonus": torch.empty(bs, dtype=torch.int64, device=dev),
                  "zero": torch.zeros_like(chain[3])}
            ent.static = st
            _copy([st["cand"], st["cid"].view(-1, cid.shape[-1]), st["q"].view(-1, q.shape[-1]), st["temps"].view(-1),
                   st["topks"].view(-1)],
                  [cand, cid.reshape(-1, cid.shape[-1]), q.reshape(-1, q.shape[-1]), si.temperatures.reshape(-1),
                   si.top_ks.reshape(-1)])
            try:
                ent.g, ent.outs = _capture(lambda: _post_region(st["cand"], st["cid"], st["q"], st["temps"],
                                                                st["topks"], vals, ids, V, utk, chain, st["bonus"],
                                                                gamma), dev, rng=True)
                if ent.outs[0].data_ptr() != cached["accept_token_num"].data_ptr():
                    raise RuntimeError("captured accept_len is not the chain buffer accept_token_num view")
                _log_once(("capB", bs), "mintail3: captured stage B bs=%d block=%d (tp rank %s)", bs, block,
                          getattr(worker, "_target_tp_rank", "?"))
            except Exception as e:
                ent.failed, ent.g = True, None
                logger.warning("mintail3: stage B capture failed (bs=%d): %r; eager", bs, e)
                torch.cuda.current_stream().wait_stream(_st["stream"])
        if ent.g is None:
            bonus = torch.empty(bs, dtype=torch.int64, device=dev)
            atn, bo = _post_region(cand, cid, q, si.temperatures, si.top_ks, vals, ids, V, utk, chain, bonus, gamma)
            out = (atn, bo, torch.zeros_like(atn))
        else:
            st = ent.static
            _copy([st["cand"], st["cid"].view(-1, cid.shape[-1]), st["q"].view(-1, q.shape[-1]), st["temps"].view(-1),
                   st["topks"].view(-1)],
                  [cand, cid.reshape(-1, cid.shape[-1]), q.reshape(-1, q.shape[-1]), si.temperatures.reshape(-1),
                   si.top_ks.reshape(-1)])
            ent.g.replay()
            bo = torch.empty(bs, dtype=torch.int64, device=dev)
            cap = torch.empty_like(chain[3])
            _copy([bo, cap], [ent.outs[1], st["zero"]])
            out = (ent.outs[0], bo, cap)
    if full is not None:
        _check(worker, cls_fn, kw, full, out, rng_state, vals, ids, am, ksel)
    return out[0].to(torch.int32), out[1].to(torch.int64), out[2]


def _fuse_on():
    return _env_on("MT3_VTS_FUSE") and _env_on("MT3_VTS_GRAPH", "1") and _env_on("AGX")


def _fused(cls_fn, worker, kw, cand, cid, q, si, di):
    """MT3_VTS_FUSE: ONE graph per shape = stage A (local softcap/top-k/argmax + agx all-gather + merge) + the post
    region (probs, the two stock coin draws, sparse chain). Host per step: stage the shard (one D2D copy) and the small
    inputs (one small_copy), replay, copy out bonus + cap (one small_copy). Collective inside: calls / capture are
    rank-uniform (same step count and shapes on every TP rank)."""
    import torch
    from sglang.kernels.ops.sampling.topk import radix_topk
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative import dflash_utils as du
    from .vts import local_stage, merge_stage
    ksel, V = _st["meta"]
    orig_fdg, lp = _st["lp"]
    shard = _st["shard"]
    M, S = shard.shape
    bs, block = cand.shape
    gamma = block - 1
    dev = cand.device
    group = get_parallel().tp_group
    W, r = group.world_size, group.rank_in_group
    bufs = _bufs_for(shard, r, W, V)
    softcap = lp.final_logit_softcapping
    utk = getattr(di, "uniform_top_k_value", None)
    cached = du._DFLASH_CHAIN_VERIFY_BUFFERS.get((dev.index, block))
    full = _st["full"]
    rng_state = torch.cuda.get_rng_state(dev) if full is not None else None

    def run(x, cand_, cid_, q_, temps_, topks_, bonus_, chain_):
        pay = local_stage(x, softcap, bufs, radix_topk)
        gath = bufs.views(M)[4]
        group.all_gather_into_tensor(gath, pay)
        vals, ids, am = merge_stage(gath, M, W, ksel, bufs.C, bufs.outs(M, ksel))
        atn, bo = _post_region(cand_, cid_, q_, temps_, topks_, vals, ids, V, utk, chain_, bonus_, gamma)
        return vals, ids, am, atn, bo

    have = cached is not None and int(cached["cap_bs"]) >= bs
    key = ("F", bs, block, M, S, tuple(cid.shape), cid.dtype, q.dtype, cand.dtype, si.temperatures.dtype,
           tuple(si.temperatures.shape), si.top_ks.dtype, ksel, utk,
           cached["accept_token_num"].data_ptr() if have else 0)
    ent = _st["graphs"].get(key)
    if ent is None:
        ent = _st["graphs"][key] = _Graph()
    ent.calls += 1
    if not have or (ent.g is None and (ent.failed or ent.calls <= 2)):
        if not have:
            ch = du._get_or_create_chain_verify_buffers(bs=bs, draft_token_num=block, device=dev)
            chain = (ch[0][:bs], ch[3], ch[4][:bs], ch[5][:bs])
        else:
            chain = (cached["retrieve_index"][:bs], cached["predicts"], cached["accept_index"][:bs],
                     cached["accept_token_num"][:bs])
        bonus = torch.empty(bs, dtype=torch.int64, device=dev)
        vals, ids, am, atn, bo = run(shard, cand, cid, q, si.temperatures, si.top_ks, bonus, chain)
        out = (atn, bo, torch.zeros_like(atn))
    else:
        chain = (cached["retrieve_index"][:bs], cached["predicts"], cached["accept_index"][:bs],
                 cached["accept_token_num"][:bs])
        srcs = [cand, cid.reshape(-1, cid.shape[-1]), q.reshape(-1, q.shape[-1]), si.temperatures.reshape(-1),
                si.top_ks.reshape(-1)]
        if ent.g is None:
            st = {"x": torch.empty_like(shard), "cand": torch.empty_like(cand), "cid": torch.empty_like(cid),
                  "q": torch.empty_like(q), "temps": torch.empty_like(si.temperatures),
                  "topks": torch.empty_like(si.top_ks), "bonus": torch.empty(bs, dtype=torch.int64, device=dev),
                  "zero": torch.zeros_like(chain[3])}
            ent.static = st
            st["dsts"] = [st["cand"], st["cid"].view(-1, cid.shape[-1]), st["q"].view(-1, q.shape[-1]),
                          st["temps"].view(-1), st["topks"].view(-1)]
            st["x"].copy_(shard)
            _copy(st["dsts"], srcs)
            try:
                ent.g, ent.outs = _capture(lambda: run(st["x"], st["cand"], st["cid"], st["q"], st["temps"],
                                                       st["topks"], st["bonus"], chain), dev, rng=True)
                if ent.outs[3].data_ptr() != cached["accept_token_num"].data_ptr():
                    raise RuntimeError("captured accept_len is not the chain buffer accept_token_num view")
                _log_once(("capF", bs), "mintail3: captured fused graph bs=%d M=%d block=%d (tp rank %d)", bs, M,
                          block, r)
            except Exception as e:
                ent.failed, ent.g = True, None
                logger.warning("mintail3: fused capture failed (bs=%d): %r; eager", bs, e)
                torch.cuda.current_stream().wait_stream(_st["stream"])
                bonus = torch.empty(bs, dtype=torch.int64, device=dev)
                vals, ids, am, atn, bo = run(shard, cand, cid, q, si.temperatures, si.top_ks, bonus, chain)
                out = (atn, bo, torch.zeros_like(atn))
        else:
            st = ent.static
            st["x"].copy_(shard)
            _copy(st["dsts"], srcs)
        if ent.g is not None:
            ent.g.replay()
            vals, ids, am, atn, bo_s = ent.outs
            bo = torch.empty(bs, dtype=torch.int64, device=dev)
            cap = torch.empty_like(chain[3])
            _copy([bo, cap], [bo_s, st["zero"]])
            out = (atn, bo, cap)
    _st["res"] = (vals, ids, am, ksel, V)
    if full is not None:
        _check(worker, cls_fn, kw, full, out, rng_state, vals, ids, am, ksel)
    return out[0].to(torch.int32), out[1].to(torch.int64), out[2]


def _check(worker, cls_fn, kw, full, out, rng_state, vals, ids, am, ksel):
    """Stock accept on the gathered logits at the same RNG state; compare. The stock call advances the generator by
    the same increment as ours, so the state after it is the one the stock step would leave."""
    import torch
    from sglang.kernels.ops.sampling import argmax as sampling_argmax
    from sglang.kernels.ops.sampling.topk import radix_topk
    dev = full.device
    mine = tuple(t.clone() for t in out)
    after = torch.cuda.get_rng_state(dev)
    torch.cuda.set_rng_state(rng_state, dev)
    kw2 = dict(kw)
    kw2["next_token_logits"] = full
    ref = cls_fn(worker, **kw2)
    after2 = torch.cuda.get_rng_state(dev)
    rv, ri = radix_topk(full, ksel)
    c = _st["chk"]
    if c is None:
        c = _st["chk"] = {"n": 0, "rows": 0, "topk_bad": 0, "am_bad": 0, "len_bad": 0, "bonus_bad": 0, "rng_bad": 0}
    c["n"] += 1
    c["rows"] += int(mine[0].numel())
    c["topk_bad"] += int(((rv.view(torch.int32) != vals.view(torch.int32)).any(1) | (ri != ids).any(1)).sum())
    c["am_bad"] += int((sampling_argmax(full).long() != am).sum())
    c["len_bad"] += int((ref[0].to(torch.int64) != mine[0].to(torch.int64)).sum())
    c["bonus_bad"] += int((ref[1].to(torch.int64) != mine[1].to(torch.int64)).sum())
    c["rng_bad"] += int(not torch.equal(after, after2))
    # serve our result; the generator ends where both paths leave it
    out[0].copy_(mine[0])
    if c["n"] % 50 == 1 and _rank0():
        logger.warning("mintail3 check %s", c)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    W2 = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2."
    HookRegistry.register(W2 + "forward_batch_generation", _fbg_around, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.logits_processor.LogitsProcessor.finish_deferred_gather",
                          _fdg_around, HookType.AROUND)
    HookRegistry.register("sglang.srt.speculative.dflash_utils.apply_dflash_simulated_acceptance",
                          _simacc_around, HookType.AROUND)
    if _env_on("MT3_TIMER"):
        HookRegistry.register(W2 + "_accept_block", _accept_around, HookType.AROUND)
    logger.warning("mintail3 plugin v0.2: vts hooks registered (MT3_VTS=%s graph=%s graph_a=%s fuse=%s check=%s "
                   "timer=%s)", _env("MT3_VTS"), _env("MT3_VTS_GRAPH", "1"), _env("MT3_VTS_GRAPH_A"),
                   _env("MT3_VTS_FUSE"), _env("MT3_VTS_CHECK_EVERY"), _env("MT3_TIMER"))
    logger.warning("mintail3 p1207: eligibility reads SamplingBatchInfo.facts; yields to native sparse verify "
                   "(SGLANG_OPT_DFLASH_SPARSE_VERIFY=%s)", os.environ.get("SGLANG_OPT_DFLASH_SPARSE_VERIFY"))
