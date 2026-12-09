"""msfp merge: this package is release v0.7-lmh2-d15a (dtail1-65c0126fbe405028, the 2P3D decode), which is a superset
of release v0.6i (dtail1-1a2f9e5519f47577, the 1P2D decode): every lever d7a / d9a / d15a / lmh2 added is off unless
its own setting turns it on. v0.6i's behaviour needs the two settings whose d15a default differs from v0.6i's code:
  DT_VTL_MAXROWS=256  (v0.6i: _MAX_ROWS_L = 256; d15a default 512)
  DT_LMH_PAY=0        (v0.6i has no lmh2h1 payload lookup; d15a's default 1 tries `import lmh2h1_plugin` per step)
DT_DEM / DT_AP3 / DT_AP3_SPLIT / DT_AA unset (v0.6i has none of them). The vts.py / vtl.py / _vtail_v03.py are
byte-identical between the two releases.
SGLang 1207 (11249fb5) port:
  - SamplingBatchInfo: is_all_greedy / need_top_k_sampling / need_top_p_sampling / sampling_seed became
    facts.all_greedy / facts.need_top_k / facts.need_top_p / sampling_seeds; dflash_worker_v2._verify_logits_unadjusted
    is gone (its test is facts.edits_logits + sampling_mask_batch_indices, as DFlashSparseVerify.eligible).
  - dflash_worker_v2._commit_accept is gone: _accept_block now commits after the accept branches, with
    dflash_commit_block (one Triton launch that also writes new_seq_lens, when _use_triton_accept_bonus) or
    dflash_utils.block_accept_tokens (1119's _commit_accept body, same signature and ops). DT_COMMIT hooks
    block_accept_tokens and folds the commit into the fused graph only for a worker that commits that way.
  - _append_target_hidden_decode takes corrector_locs (LiLiCorr: a 5th aux graph input); AUXPRE-2 / AP3 refuse a
    call that has one.
  - SGLANG_OPT_DFLASH_SPARSE_VERIFY (default = SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION, off) must stay off: the
    sparse verify accepts on the shard without finish_deferred_gather / _selector_sampling_accept, so this plugin would
    never engage.

dtail1 v0.7-lmh2-d15a (DRAFT-15 fork of d9a = $W/runs2/draft9/rel/d9a, md5 a636e450 __init__; only change: the vtail-L row
cap _MAX_ROWS_L 256 -> env DT_VTL_MAXROWS (default 512), so F0 engages at fx-T B33-64 (M264-512). Identity "dtail1 plugin
v0.7-lmh2-d15a loaded (md5 <8 hex>)"; every other line and log is d9a's.

dtail1 v0.7-lmh2-d9a (DRAFT-9 fork of DRAFT-7's d7a = $W/runs2/draft7/rel/d7a, md5 ce5b184f; d7a untouched):
+ DT_AP3_SPLIT 1 (default 0 = d7a behaviour): AP3's fc + zeros + column copy still start on the green-context stream
           right after the verify forward (overlapping the verify tail; no collective there), but the side-stream
           custom AR + hidden_norm is issued only after the fused tail graph (the tail's exchange all-gather) on
           every rank: the side waits on the green event AND on the main stream at that point. Fallback launch points
           (rank-uniform): the aux append (stock-tail / late_fallback steps: after the stock gather on main), else the
           end of forward_batch_generation (dropped: main waits on the green fc). So every rank's collectives run
           tail AG -> side AR -> (main waits) draft embedding AR, never two at once. Why (notes/kernels/draft9.md s2):
           d7a AP3 issues the side AR concurrently with the tail exchange with no cross-stream order (2shot_push
           needs all its CTAs co-resident); the fx-T TP8 D hung the GPU at the first vtail-L + AP3 step (M >= 96) on
           2 / 2 servers. Same kernels, inputs and order of ops: Q1 (stream placement only). Counters ap3s_tail /
           ap3s_append / ap3s_drop. Engage: "dtail1 d9: AP3-split engaged bs=<B>".
---- d7a docstring ----
dtail1 v0.7-lmh2-d7a (DRAFT-7 fork of LMH-2's v0.7-lmh2 = $W/lmh2/rel/dt7, md5 18bb3819; dt7 untouched):
the verify->draft boundary levers of notes/kernels/draft7.md (every toggle 0 | 1 | alt on dtail1's rank-uniform step
count; timer mode suffixes +dem / +ap3 / +aa):
+ DT_DEM   draft early metadata: the draft runner's attention-metadata inputs (positions, out_cache_loc, req_pool_indices,
           seq_lens) and its captured metadata glue graph (host2w H2_DRAFT_GLUE) are staged on a side stream that
           waits on an event recorded at the draft block embedding's entry (after D2_PREP produced every input), so
           they run beside the embedding + AR + norm instead of after them; load_batch takes them through the stock
           EarlyVerifyMetadata take/skip_slots path (the same class SGLang uses for the DSV4.1 target). Same graph, same
           inputs: Q1. Needs dtail2 D2_PREP (the ring locs must come from the fused prep) and host2 glue on; else stock.
           DT_DEM_CHECK_EVERY N: on check steps run the full stock fill_from + glue replay on the main stream after
           the take and compare the backend metadata bitwise (dem_bad).
+ DT_AP3   AUXPRE-3: the DT_AUXPRE v1 side projection split over two streams, same ops in the same order as stock
           (_gather_fc_columns + hidden_norm): fc + zeros + column copy on a green-context stream of DT_AP3_SMS (64)
           SMs (the DRAM-heavy GEMM cannot occupy the SMs the verify tail needs); custom AR (2shot_push lamport polls
           need all CTAs co-resident: never inside the partition) + hidden_norm on the plain side stream; the aux
           graph (not the main stream) waits on it (_append_v2 path); the main stream waits on it before its next
           custom AR (the draft block embedding entry; any non-decode step's entry). Q1 (lab: cuBLAS picks the same
           algorithm inside the green context, bitwise at B2-8). DT_AP3_CHECK_EVERY N: stock projection on main on
           check steps, bitwise (ap3_bad).
+ DT_AA    no-op toggle folded into the timer key (A/A noise floor).
+ DT_D7_MODE_FILE  real-AL gate: file content 'A' (DEM + AP3 off) / 'B' (both on), re-read every 0.5 s (overrides alt).
Identity (d9a): "dtail1 plugin v0.7-lmh2-d9a loaded (md5 <8 hex>)"; d7a's: "dtail1 plugin v0.7-lmh2-d7a loaded (md5 <8 hex>)"; engage (every rank): "dtail1 d7: DEM engaged bs=<B>",
"dtail1 d7: AP3 engaged sms=<K> bs=<B>"; per-rank counters "dtail1 d7 stats".
---- v0.7-lmh2 docstring (LMH-2) ----
dtail1 v0.7-lmh2 (LMH-2 fork of DTAIL-2's v0.6 = $W/dtail2/rel/v1 py/dtail1_plugin d8c1f899; rel/v1 untouched):
+ DT_LMH_PAY (default 1): with DT_VDIRECT engaged on a verify shard that lmh2h1 (LMH-2 H1: G + T3 in the verify graph)
registered, the fused tail graph takes lmh2h1's [M, 65] payload (the same _pack layout local_stage writes) instead of
running local_stage on the shard; key ("F", vd, lmh, ...); the payload's order flag must match vts / vtail-L for M
(else local_stage, counted lmh_order). Engage: "dtail1: fused graph on lmh2h1 payload" per bs, stats lmhpay=<steps>.
+ check steps (DT_VTS_CHECK_EVERY): NaN census of the verify logits (real rows: the shard; padded rows: the registered
graph output past M) -> stats nan_rows real=<rows with any NaN>/<rows> (>=64: n) pad=...; the existing dtail1 check
(top-k / argmax / accept_len vs the stock gather + accept) is the end-to-end exactness check of the payload.
Identity: "dtail1 plugin v0.7-lmh2 loaded (md5 <8 hex>)" (AUDIT-31 #6).
---- v0.6 docstring (DTAIL-2) ----
dtail1 v0.6 (DTAIL-2 fork of the DTAIL-1 v0.3 release: + DT_VDIRECT 0|1|alt, the fused tail graph captured on
the verify graph's own logits shard, keyed on its pointer, instead of a staged DtoD copy; notes/kernels/dtail2.md lever 4;
+ DT_AUXPRE2 0|1|alt (lever 3, AUXPRE-2): the late side-stream projection gathers its columns on agx instead of the
custom AR (+0.0 reproduces the AR's -0.0 -> +0.0; bitwise), writes the aux graph's static hidden buffer on the side
stream, and the aux stream (not the main stream) waits for it, so the draft prep covers the whole projection;
dtail1 checks (DT_VTS_CHECK_EVERY) now fall on the rank-uniform step count, n % N == N - 1, like dtail2's;
v0.6: DT_VDIRECT engages only when the verify forward replayed a CUDA graph (target_out.can_run_cuda_graph,
rank-uniform), so the shard pointer in the fused-graph key is a graph's static output on every rank and a capture
(whose warm-up runs the exchange collective once more) happens on the same step on every rank. DT_AUXPRE2 was
measured and killed (notes/kernels/dtail2.md s2): leave it unset).
dtail1 (DTAIL-1, msfp): fork of mintail3 v0.2 (MINTAIL-3 vtail-s: vocab-parallel small-M DFLASH verify tail +
sparse rejection sampler) extended to LARGE M (vtail-L, vtl.py: M >= flashinfer FilteredTopK rows, B7+ at block 8,
the AGGDEC-4 vtail v0.3 merge order), for the TEP8 D decode step tail (notes/kernels/dtail1.md).
Small M is the frozen vtails v0.2 path unchanged (same kernels, same pad offset, same graphs) under DT_VTS; large M
under DT_VTL. Env prefix MT3_ -> DT_ so it never double-engages with the vtails plugin (run with vtails dropped).

Original mintail3 scope (small M):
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
  AROUND DFlashWorkerV2._accept_block               timer mark only (DT_TIMER=1)
Eligible step (else stock, counted): sampling batch, no grammar / logprobs, unadjusted logits, need_top_k and not
top_p, draft_input.max_top_k == 64 (host int), selector draft, fp32 2D contiguous shard, W * S == V, C % S == 0,
M % block == 0, small M (< flashinfer FilteredTopK rows, vts) or large M (16 <= M <= DT_VTL_MAXROWS [d15a: 512; d9a: 256] and S > 16384, vtail-L), no FLASHINFER_TOPK_ALGO / SGLANG_SANITIZE_NAN_LOGITS.
A ragged (cutoff_verify_lens) or otherwise unexpected accept call after an engaged gather runs the stock gather then
(collective; rank-uniform conditions) and the stock accept (counted as "late_fallback").

Env:
  DT_VTS            0 (stock) | 1 | alt  small M (alt: mode flips every DT_VTS_ALT verify steps, rank-uniform step
                     count; same-server A/B)
  DT_VTL            0 (stock) | 1 | alt  large M (vtail-L), same alt clock
  DT_AUXPRE         0 | 1 | alt  glue: draft project_target_hidden (fc + column AR + hidden_norm) on a side stream
                     right after the verify forward (overlaps the verify tail; bitwise the same call/inputs)
  DT_AUXPRE_LATE    0 | 1 | alt  with DT_AUXPRE on: launch the projection right after the fused tail graph instead
                     (no SM / NVLink contention with the tail; overlaps only the post-tail eager glue)
  DT_COMMIT         0 | 1 | alt  glue: _commit_accept folded into the fused graph (stock torch ops) + one copy-out
  DT_AUXPRE2        0 | 1 | alt  with DT_AUXPRE on: late launch + agx column gather + no main-stream wait (aux stream
                     waits on the side event; main waits on it only at the end of forward_batch_generation, after
                     the draft graph is enqueued). Check steps (DT_VTS_CHECK_EVERY) take the v1 path and compare
                     the agx projection with the stock one (ap_bad). Needs AGX=1 on the tp group (else v1, counted)
  <NAME>_ALT        per-toggle alt period (default DT_VTS_ALT)
  DT_VTS_ALT        steps per alt block (default 64)
  DT_VTS_GRAPH      1 (default): CUDA-graph the post-exchange region (merge, probs, coins, sampler) per bs
  DT_VTS_GRAPH_A    1: also graph the local stage + exchange + merge (exchange must be agx: AGX=1)  (default 0)
  DT_VTS_CHECK_EVERY N: every N engaged steps also run the stock gather + stock accept on the same inputs at the
                     same RNG state; TP0 logs "dtail1 check" (top-k / argmax / accept_len bitwise, bonus mismatches)
  DT_TIMER          1: device timer (CUDA events, no syncs) per mode: tail = finish_deferred_gather entry ->
                     _accept_block exit, step = forward_batch_generation entry -> next entry; TP0 logs
                     "dtail1 timer" every DT_TIMER_EVERY (200) steps per mode
  DT_LOG_S          60: counters ("dtail1 stats")
"""
from __future__ import annotations

import logging
import os
import statistics
import threading
import time
import types

logger = logging.getLogger("dtail1")

RELEASE = "v0.7-lmh2-d15a"


def _pkg_md5():
    """AUDIT-31 #6: md5 of the MD5SUMS rows of dtail1_plugin/*.py (C-sorted), 8 hex; offline:
    grep "  ./dtail1_plugin/" <rel>/MD5SUMS | md5sum | cut -c1-8."""
    import hashlib
    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rows = "".join("%s  ./dtail1_plugin/%s\n" % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
                       for f in sorted(os.listdir(d)) if f.endswith(".py"))
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]


# ---- SGLang 1207 sampling-info predicates (the 1119 flags they replace in brackets)
def _si_all_greedy(si):  # [si.is_all_greedy]
    return bool(si.facts.all_greedy)


def _si_unadjusted(si):
    """[dflash_worker_v2._verify_logits_unadjusted: no custom processor, required penalizer, grammar mask, logit bias
    or sampling mask] 1207: no stage edits the logits (grammar / watermark / penalties / logit_bias / custom processor
    / sanitize) and no sampling-mask rows."""
    return not si.facts.edits_logits and si.sampling_mask_batch_indices is None


def _si_need_top_k(si):  # [si.need_top_k_sampling]
    return bool(si.facts.need_top_k)


def _si_need_top_p(si):  # [si.need_top_p_sampling]
    return bool(si.facts.need_top_p)


def _si_seeded(si):  # [si.sampling_seed is not None]
    return si.sampling_seeds is not None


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
        self.every = int(_env("DT_TIMER_EVERY", "200"))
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
            m = self.cur["mode"]
            self.cur["mode"] = mode + m[m.index("+"):] if "+" in m else mode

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
        logger.warning("dtail1 timer mode=%s n=%d bs_mean=%.2f tail_med=%.1f tail_p10=%.1f tail_p90=%.1f "
                       "step_med=%.1f step_p10=%.1f step_p90=%.1f post_med=%.1f htail_med=%.1f hstep_med=%.1f "
                       "ahead=%.2f t=%.3f", mode, len(rows),
                       sum(r[0] for r in rows) / len(rows), statistics.median(tails), q(tails, 0.1), q(tails, 0.9),
                       statistics.median(steps), q(steps, 0.1), q(steps, 0.9), med(3), med(4), med(6),
                       sum(r[5] for r in rows) / len(rows), time.time())


_T = None


def _timer():
    global _T
    if _T is None and _env_on("DT_TIMER"):
        _T = _Timer()
    return _T


# ----------------------------------------------------------------------------------------------- mode / eligibility
def _mode_on(n, name="DT_VTS"):
    """0 | 1 | alt; alt flips every <name>_ALT (default DT_VTS_ALT, 64) steps on the rank-uniform step count, so two
    toggles with periods P and 2P give a 2x2 same-server design (timer mode suffixes +ap / +cm)."""
    m = _env(name, "0")
    if m == "alt":
        return (n // max(1, int(_env(name + "_ALT", _env("DT_VTS_ALT", "64"))))) % 2 == 1
    return m not in ("", "0", "false", "False")


def _count(ok, why=None):
    if ok:
        _st["n_on"] += 1
    else:
        _st["n_stock"] += 1
        _st["why"][why] = _st["why"].get(why, 0) + 1
    now = time.time()
    if now - _st["t_log"] >= float(_env("DT_LOG_S", "60")):
        _st["t_log"] = now
        if _rank0():
            flag = sum(int(b.flag.item()) for b in _st["bufs"].values()) if _st["bufs"] else 0
            c = _st["chk"]
            chk = "" if c is None else (f" check_steps={c['n']} topk_bad={c['topk_bad']} argmax_bad={c['am_bad']} "
                                        f"len_bad={c['len_bad']} bonus_bad={c['bonus_bad']}/{c['rows']}")
            logger.warning("dtail1 stats steps=%d on=%d stock=%d late_fallback=%d why=%s graphs=%s pad_picks=%d "
                           "auxpre=%d ap2=%d ap_unused=%d ap_late_drop=%d commit=%d vdirect=%d lmhpay=%d nan_rows=%s glue_chk ap=%d/%d cm=%d/%d%s",
                           _st["n_steps"], _st["n_on"], _st["n_stock"], _st["late"], dict(sorted(_st["why"].items())),
                           sorted(str(k)[:40] for k in _st["graphs"]), flag, _st.get("n_ap", 0), _st.get("n_ap2", 0),
                           _st.get("ap_unused", 0), _st.get("ap_late_drop", 0), _st.get("n_commit", 0), _st.get("n_vd", 0), _st.get("n_lmh", 0), _st.get("nan"), _st.get("ap_bad", 0), _st.get("ap_chk", 0),
                           _st.get("cm_bad", 0), _st.get("cm_chk", 0), chk)


def _eligible(lp, logits):
    import torch
    ctx = getattr(_tls, "ctx", None)
    if ctx is None:
        return False, "no_ctx", 0
    worker, batch, di0, on = ctx
    if not (on[0] or on[1]):
        return False, "mode_off", 0
    si = getattr(batch, "sampling_info", None)
    if si is None or _si_all_greedy(si):
        return False, "greedy", 0
    if batch.has_grammar or batch.return_logprob:
        return False, "grammar_logprob", 0
    if getattr(worker, "_selector_sample", None) is None:
        return False, "no_selector", 0
    if bool(getattr(worker, "_block_verification", False)):
        return False, "block_verif", 0
    if not _si_unadjusted(si) or getattr(si, "acc_linear_penalties", None) is not None:
        return False, "adjusted", 0
    if not _si_need_top_k(si) or _si_need_top_p(si):
        return False, "topk_topp", 0
    if _si_seeded(si):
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
    block = int(worker.block_size)
    if M != len(batch.reqs) * block:
        return False, "rows", 0
    large = M >= filtered_topk_min_rows(V)
    if not on[1 if large else 0]:
        return False, "mode_off", 0
    if large:
        # vtail-L: the local radix_topk on the padded shard must run FilteredTopK too (max_len > 16384, M >= 16)
        if S <= 16384 or M > min(_MAX_ROWS_L, int(os.environ.get("DT_VTL_ROWCAP", _MAX_ROWS_L))) or M < 16:  # d15a: call-time cap (mab twins)
            return False, "large_shape", 0
    elif multicta_chunk(V) % S:
        return False, "chunk", 0
    if os.environ.get("FLASHINFER_TOPK_ALGO") or _env_on("SGLANG_SANITIZE_NAN_LOGITS"):
        return False, "env", 0
    _st["large"] = large
    return True, None, ksel


_MAX_ROWS_L = int(os.environ.get("DT_VTL_MAXROWS", "512"))  # d15a (DRAFT-15): d9a had 256 (B32); 512 = B64 at block 8


def _bufs_for(logits, rank, world, V, large=False):
    """Small M: multi-CTA chunk C, pad ((r*S) % C) % 1024 (vts). Large M: C = V, pad (r*S) % 1024 (vtail-L)."""
    from .vts import VtsBuffers, multicta_chunk
    key = (logits.device.index, rank, world, logits.shape[1], large)
    b = _st["bufs"].get(key)
    if b is None:
        b = VtsBuffers(logits.device, logits.shape[1], rank, world, _MAX_ROWS_L if large else 48,
                       V if large else multicta_chunk(V))
        _st["bufs"][key] = b
        _log_once(("bufs", key), "dtail1: %s buffers rank %d/%d S %d C %d off %d", "vtl" if large else "vts", rank,
                  world, logits.shape[1], b.C, b.off)
    return b


def _merge(gath, M, W, ksel, bufs, large):
    if large:
        from .vtl import merge_stage_L
        return merge_stage_L(gath, M, W, ksel, bufs.outs(M, ksel))
    from .vts import merge_stage
    return merge_stage(gath, M, W, ksel, bufs.C, bufs.outs(M, ksel))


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
    large = bool(_st.get("large"))
    bufs = _bufs_for(logits, r, W, V, large)
    softcap = lp.final_logit_softcapping

    def run(x):
        pay = local_stage(x, softcap, bufs, radix_topk)
        gath = bufs.views(M)[4]
        group.all_gather_into_tensor(gath, pay)
        return _merge(gath, M, W, ksel, bufs, large)

    if not (_env_on("DT_VTS_GRAPH_A") and _env_on("AGX")):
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
            _log_once(key, "dtail1: captured stage A M=%d", M)
        except Exception as e:
            ent.failed = True
            logger.warning("dtail1: stage A capture failed (M=%d): %r; eager", M, e)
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
    if _st.get("ao_ev") is not None:  # AP3: a non-decode step's collectives must follow the side projection's AR
        fm0 = getattr(batch, "forward_mode", None) if batch is not None else None
        if fm0 is None or not (fm0.is_decode() or fm0.is_target_verify()):
            _ao_wait("fbg")
    on = (False, False, False, False, False, False, False)
    t = None
    if batch is not None:
        try:
            fm = batch.forward_mode
            if fm.is_decode() or fm.is_target_verify():
                n = _st["n_steps"]
                _st["n_steps"] = n + 1
                on = (_mode_on(n, "DT_VTS"), _mode_on(n, "DT_VTL"), _mode_on(n, "DT_AUXPRE"), _mode_on(n, "DT_COMMIT"),
                      _env("DT_AUXPRE_LATE") not in ("", "0") and _mode_on(n, "DT_AUXPRE_LATE"),
                      _mode_on(n, "DT_VDIRECT"), _env("DT_AUXPRE2") not in ("", "0") and _mode_on(n, "DT_AUXPRE2"),
                      _D7["dem"] and _d7_on(n, "DT_DEM"), _D7["ap3"] and _d7_on(n, "DT_AP3"),
                      _env("DT_AA") not in ("", "0") and _mode_on(n, "DT_AA"))
                t = _timer()
                if t is not None:
                    if t.rank0 is None:
                        t.rank0 = int(getattr(self, "_target_tp_rank", 0) or 0) == 0
                    t.begin(len(batch.reqs), ("vts_off" if not any(on[:2]) else "vts_pend")
                            + (("+ap2" if on[6] else "+apL" if on[4] else "+ap") if on[2] else "") + ("+cm" if on[3] else "")
                            + ("+dem" if on[7] else "") + ("+ap3" if on[8] else "") + ("+aa" if on[9] else ""))
        except Exception:
            pass
    if "_selector_sampling_accept" not in self.__dict__:
        cls_fn = type(self)._selector_sampling_accept
        self._selector_sampling_accept = types.MethodType(lambda w, **kw: _ssa(cls_fn, w, **kw), self)
        _log_once("inst", "dtail1: instance override of _selector_sampling_accept installed (outer: %s)",
                  getattr(cls_fn, "__qualname__", cls_fn))
    _tls.ctx = (self, batch, getattr(batch, "spec_info", None) if batch is not None else None, on)
    try:
        return original(self, *args, **kwargs)
    finally:
        if t is not None:
            t.mark("e9")
        _tls.ctx = prev
        _ap3_split_drop()
        ap = _st.get("auxpre")
        if ap is not None:  # not consumed (tail_done / other append path): order later collectives after it
            import torch
            torch.cuda.current_stream(ap[2].device).wait_event(ap[3])
            _st["auxpre"] = None
            _st["ap_unused"] = _st.get("ap_unused", 0) + 1
        if _st.pop("auxpre_req", None) is not None:  # late launch never reached (stock tail path): stock projection
            _st["ap_late_drop"] = _st.get("ap_late_drop", 0) + 1
        ev2 = _st.pop("ap2_ev", None)
        if ev2 is not None:  # AUXPRE-2: order everything after this step (next verify rewrites the hidden input) after
            import torch     # the side stream; the draft graph already joined it via the aux stream, so this is free
            torch.cuda.current_stream().wait_event(ev2)
        _st["commit"] = None
        _st["vgraph"] = None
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
    if why != "mode_off" or (ctx is not None and any(ctx[3][:2])):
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
    ce = int(_env("DT_VTS_CHECK_EVERY", "0") or 0)
    if ce > 0 and (_st["n_steps"] - 1) % ce == ce - 1:  # rank-uniform step count (== dtail2's check steps)
        _st["full"] = original(self, logits)  # collective; n_on is rank-uniform
        _nan_census(logits)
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
    use_graph = _env_on("DT_VTS_GRAPH", "1") and cached is not None and int(cached["cap_bs"]) >= bs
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
                _log_once(("capB", bs), "dtail1: captured stage B bs=%d block=%d (tp rank %s)", bs, block,
                          getattr(worker, "_target_tp_rank", "?"))
            except Exception as e:
                ent.failed, ent.g = True, None
                logger.warning("dtail1: stage B capture failed (bs=%d): %r; eager", bs, e)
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


def _lmh_pay(shard, large):
    """v0.7-lmh2: lmh2h1's registered payload for this verify shard (by pointer), or None (local_stage)."""
    if not _env_on("DT_LMH_PAY", "1"):
        return None
    try:
        import lmh2h1_plugin as L
    except ImportError:
        return None
    r = L.payload_for(shard)
    if r is None:
        return None
    pay, order_b, _y = r
    if bool(order_b) != (not large):
        _st["why"]["lmh_order"] = _st["why"].get("lmh_order", 0) + 1
        return None
    return pay


def _nan_census(logits):
    """v0.7-lmh2 check steps: rows of the verify logits with any NaN / >= 64 NaNs, real (the shard) and padded
    (lmh2h1's registered graph output past M, when this shard is registered)."""
    import torch
    c = _st.setdefault("nan", {"real": 0, "real64": 0, "rows": 0, "pad": 0, "pad64": 0, "prows": 0})
    n = torch.isnan(logits).sum(1)
    c["real"] += int((n > 0).sum())
    c["real64"] += int((n >= 64).sum())
    c["rows"] += int(logits.shape[0])
    try:
        import lmh2h1_plugin as L
        r = L.payload_for(logits)
    except ImportError:
        r = None
    if r is not None and r[2].shape[0] > logits.shape[0]:
        npad = torch.isnan(r[2][logits.shape[0]:]).sum(1)
        c["pad"] += int((npad > 0).sum())
        c["pad64"] += int((npad >= 64).sum())
        c["prows"] += int(npad.shape[0])


def _fuse_on():
    return _env_on("DT_VTS_FUSE") and _env_on("DT_VTS_GRAPH", "1") and _env_on("AGX")


def _fused(cls_fn, worker, kw, cand, cid, q, si, di):
    """DT_VTS_FUSE: ONE graph per shape = stage A (local softcap/top-k/argmax + agx all-gather + merge) + the post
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
    large = bool(_st.get("large"))
    bufs = _bufs_for(shard, r, W, V, large)
    softcap = lp.final_logit_softcapping
    utk = getattr(di, "uniform_top_k_value", None)
    cached = du._DFLASH_CHAIN_VERIFY_BUFFERS.get((dev.index, block))
    full = _st["full"]
    rng_state = torch.cuda.get_rng_state(dev) if full is not None else None

    ctx = getattr(_tls, "ctx", None)
    commit = bool(ctx is not None and ctx[3][3])
    if commit:
        # _accept_block may overwrite accept_len / bonus in place (rank-0 broadcast) between this accept and
        # _commit_accept: precompute the commit only when neither broadcast can run
        from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
        tps = getattr(worker, "_tp_sync", None)
        if getattr(worker, "_megakernel_bcast", None) is not None:
            commit = False
            _st["why"]["cm_mk_bcast"] = _st["why"].get("cm_mk_bcast", 0) + 1
        elif tps is None or tps.enabled(SpecTpSyncSite.DFLASH_SELECTOR):
            commit = False
            _st["why"]["cm_tp_sync"] = _st["why"].get("cm_tp_sync", 0) + 1
        elif bool(getattr(worker, "_use_triton_accept_bonus", False)):
            # SGLang 1207: this worker commits with dflash_commit_block (one Triton launch into its own rotating
            # buffers, + new_seq_lens), not block_accept_tokens (the 1119 _commit_accept ops) -> nothing to fold
            commit = False
            _st["why"]["cm_triton"] = _st["why"].get("cm_triton", 0) + 1

    lmh = None  # v0.7-lmh2: set below when DT_VDIRECT engages on an lmh2h1-registered shard

    def run(x, cand_, cid_, q_, temps_, topks_, bonus_, chain_):
        if lmh is not None and x.data_ptr() == shard.data_ptr():
            pay = lmh  # written by the verify graph (G + T3) earlier on this stream
        else:
            pay = local_stage(x, softcap, bufs, radix_topk)
        gath = bufs.views(M)[4]
        group.all_gather_into_tensor(gath, pay)
        vals, ids, am = _merge(gath, M, W, ksel, bufs, large)
        atn, bo = _post_region(cand_, cid_, q_, temps_, topks_, vals, ids, V, utk, chain_, bonus_, gamma)
        if not commit:
            return vals, ids, am, atn, bo
        # DT_COMMIT: dflash_worker_v2._commit_accept on the same tensors (the stock torch ops, bitwise)
        acc = atn.to(torch.int32)
        ot = torch.empty_like(cand_, dtype=torch.int64)
        ot[:, :-1].copy_(cand_[:, 1:])
        ot[:, -1].fill_(0)
        ot.scatter_(1, acc.to(torch.int64)[:, None], bo.to(torch.int64)[:, None])
        cl = acc.to(torch.int32) + 1
        return vals, ids, am, atn, bo, ot, cl

    have = cached is not None and int(cached["cap_bs"]) >= bs
    # DT_VDIRECT (DTAIL-2 lever 4): capture on the verify graph's own shard (pointer-stable per bs) instead of a
    # staged copy; keyed on the pointer (MAB twins / recapture move it), at most 4 pointers per bs, else staged
    vd = 0
    if ctx is not None and len(ctx[3]) > 5 and ctx[3][5] and _st.get("vgraph") is True:
        ptrs = _st.setdefault("vd_ptrs", {}).setdefault(bs, set())
        if shard.data_ptr() in ptrs or len(ptrs) < 4:
            ptrs.add(shard.data_ptr())
            vd = shard.data_ptr()
        else:
            _st["why"]["vd_ptr_cap"] = _st["why"].get("vd_ptr_cap", 0) + 1
    if vd:
        lmh = _lmh_pay(shard, large)
    key = ("F", vd, lmh is not None, large, commit, bs, block, M, S, tuple(cid.shape), cid.dtype, q.dtype, cand.dtype, si.temperatures.dtype,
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
        vals, ids, am, atn, bo = run(shard, cand, cid, q, si.temperatures, si.top_ks, bonus, chain)[:5]
        out = (atn, bo, torch.zeros_like(atn))
    else:
        chain = (cached["retrieve_index"][:bs], cached["predicts"], cached["accept_index"][:bs],
                 cached["accept_token_num"][:bs])
        srcs = [cand, cid.reshape(-1, cid.shape[-1]), q.reshape(-1, q.shape[-1]), si.temperatures.reshape(-1),
                si.top_ks.reshape(-1)]
        if ent.g is None:
            st = {"x": shard if vd else torch.empty_like(shard), "cand": torch.empty_like(cand),
                  "cid": torch.empty_like(cid),
                  "q": torch.empty_like(q), "temps": torch.empty_like(si.temperatures),
                  "topks": torch.empty_like(si.top_ks), "bonus": torch.empty(bs, dtype=torch.int64, device=dev),
                  "zero": torch.zeros_like(chain[3])}
            ent.static = st
            st["dsts"] = [st["cand"], st["cid"].view(-1, cid.shape[-1]), st["q"].view(-1, q.shape[-1]),
                          st["temps"].view(-1), st["topks"].view(-1)]
            if not vd:
                st["x"].copy_(shard)
            _copy(st["dsts"], srcs)
            try:
                ent.g, ent.outs = _capture(lambda: run(st["x"], st["cand"], st["cid"], st["q"], st["temps"],
                                                       st["topks"], st["bonus"], chain), dev, rng=True)
                if ent.outs[3].data_ptr() != cached["accept_token_num"].data_ptr():
                    raise RuntimeError("captured accept_len is not the chain buffer accept_token_num view")
                _log_once(("capF", bs), "dtail1: captured fused graph bs=%d M=%d block=%d (tp rank %d)", bs, M,
                          block, r)
                if lmh is not None:
                    _log_once(("capL", bs), "dtail1: fused graph on lmh2h1 payload bs=%d M=%d large=%s (tp rank %d)",
                              bs, M, large, r)
            except Exception as e:
                ent.failed, ent.g = True, None
                logger.warning("dtail1: fused capture failed (bs=%d): %r; eager", bs, e)
                torch.cuda.current_stream().wait_stream(_st["stream"])
                bonus = torch.empty(bs, dtype=torch.int64, device=dev)
                vals, ids, am, atn, bo = run(shard, cand, cid, q, si.temperatures, si.top_ks, bonus, chain)[:5]
                out = (atn, bo, torch.zeros_like(atn))
        else:
            st = ent.static
            if vd:
                _st["n_vd"] = _st.get("n_vd", 0) + 1
                if lmh is not None:
                    _st["n_lmh"] = _st.get("n_lmh", 0) + 1
            else:
                st["x"].copy_(shard)
            _copy(st["dsts"], srcs)
        if ent.g is not None:
            ent.g.replay()
            vals, ids, am, atn, bo_s = ent.outs[:5]
            bo = torch.empty(bs, dtype=torch.int64, device=dev)
            cap = torch.empty_like(chain[3])
            if len(ent.outs) == 7:
                ot = torch.empty_like(ent.outs[5])
                cl = torch.empty_like(ent.outs[6])
                _copy([bo, cap, ot.view(-1), cl], [bo_s, st["zero"], ent.outs[5].view(-1), ent.outs[6]])
                _st["commit_pend"] = (ot, cl)
            else:
                _copy([bo, cap], [bo_s, st["zero"]])
            out = (atn, bo, cap)
    _st["res"] = (vals, ids, am, ksel, V)
    _ap3_split_ar("tail")
    req = _st.pop("auxpre_req", None)
    if req is not None:  # DT_AUXPRE_LATE: start the projection after the tail graph (no overlap with it)
        why = _auxpre_launch(*req)
        if why is not None:
            _st["why"]["ap_" + why] = _st["why"].get("ap_" + why, 0) + 1
    if full is not None:
        _check(worker, cls_fn, kw, full, out, rng_state, vals, ids, am, ksel)
    ret = (out[0].to(torch.int32), out[1].to(torch.int64), out[2])
    cp = _st.pop("commit_pend", None)
    if cp is not None:
        _st["commit"] = (ret[0], ret[1], cp[0], cp[1])
    return ret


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
        logger.warning("dtail1 check %s", c)


# ----------------------------------------------------------------------------------------------- glue toggles
def _commit_around(original, *args, **kwargs):
    """DT_COMMIT: the commit (1119 _commit_accept / 1207 block_accept_tokens) already ran inside the fused graph on
    these exact tensors -> its copied-out result."""
    c = _st.get("commit")
    if c is not None and not kwargs and len(args) == 3 and args[1] is c[0] and args[2] is c[1]:
        _st["commit"] = None
        _st["n_commit"] = _st.get("n_commit", 0) + 1
        if _st.get("full") is not None:  # check step: the stock commit on the same tensors, bitwise
            import torch
            ref = original(*args)
            bad = int(not (torch.equal(ref[0], c[2]) and torch.equal(ref[1], c[3]) and ref[1].dtype == c[3].dtype))
            _st["cm_bad"] = _st.get("cm_bad", 0) + bad
            _st["cm_chk"] = _st.get("cm_chk", 0) + 1
        return c[2], c[3]
    return original(*args, **kwargs)


def _agx_for(dm):
    """AUXPRE-2: the agx state of the draft TP group (rank-uniform: agx enables a group only if every rank set up),
    plus a one-time rank-uniform check (CPU MIN all-reduce) that the column layout is agx slot order."""
    import sys
    c = _st.get("agx2")
    if c is not None:
        return c if c[0] is not None else None
    import torch
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel as gp
    agx = sys.modules.get("agx_plugin")
    grp = gp().tp_group
    st = None if agx is None else agx._STATE.get(id(grp))
    hs = int(dm.config.hidden_size)
    ok = 0
    if st is not None and dm.fc_tp_columns is not None:
        w = hs // st.W
        ok = int(st.W * w == hs and tuple(dm.fc_tp_columns) == (st.rank * w, (st.rank + 1) * w))
    f = torch.tensor([ok], dtype=torch.int32)
    dist.all_reduce(f, op=dist.ReduceOp.MIN, group=grp.cpu_group)
    if int(f.item()) == 1:
        _st["agx2"] = (st, agx, hs // st.W)
        logger.warning("dtail1: AUXPRE-2 on (agx w%d, %d columns per rank)", st.W, hs // st.W)
        return _st["agx2"]
    _st["agx2"] = (None,)
    logger.warning("dtail1: AUXPRE-2 unavailable on some rank (agx state %s, ok %d); v1 projection", st is not None, ok)
    return None


def _project_agx(dm, x, a):
    """fc (TP-split columns) -> agx all-gather of the [N, w] shards -> column-major reorder with + 0.0 (the custom AR of
    one-rank-nonzero rows returns exactly a, and -0.0 as +0.0) -> hidden_norm. Same as project_target_hidden, bitwise."""
    import torch
    st, agx, w = a
    loc = dm.fc(x)
    if not loc.is_contiguous():
        loc = loc.contiguous()
    N = int(loc.shape[0])
    W = st.W
    g = torch.empty((W * N, w), dtype=loc.dtype, device=loc.device)
    agx.ag_into(st, g, loc)
    full = torch.empty((N, W, w), dtype=loc.dtype, device=loc.device)
    torch.add(g.view(W, N, w).permute(1, 0, 2), 0.0, out=full)
    return dm.hidden_norm(full.view(N, W * w))


def _auxpre_launch(w, out, v2=False, ap3=False):
    """DT_AUXPRE: start draft_model.project_target_hidden (TP-split fc + column all-reduce + hidden_norm) on a side
    stream right after the verify forward returns, so it overlaps the verify tail instead of following the accept on
    the main stream. Same call, same inputs (the verify graph's static hidden buffer) -> bitwise the same projection.
    Every condition here is rank-uniform (the AR inside must be issued on every rank or none)."""
    import torch
    from sglang.srt.speculative.spec_utils import draft_tp_context
    lo = getattr(out, "logits_output", None)
    hid = getattr(lo, "hidden_states", None)
    if hid is None or not hid.is_cuda or hid.dim() < 2:
        return "no_hidden"
    dm = getattr(w, "draft_model", None)
    if dm is None or getattr(dm, "fc_tp_columns", None) is None or not getattr(w, "_use_aux_graph", False):
        return "not_tp_fc"
    x = hid.reshape(-1, hid.shape[-1])
    mka = getattr(w, "_megakernel_aux", None)
    if mka is not None and int(x.shape[0]) in mka.draft_aux_rows:
        return "mk_aux"
    dev = x.device
    cur = torch.cuda.current_stream(dev)
    side = _st.get("aux_side")
    if side is None:
        side = _st["aux_side"] = torch.cuda.Stream(device=dev)
    if ap3 and not v2:
        g = _ap3_stream(dev)
        if g is None:
            ap3 = False
            _d7c("ap3_nogc")
        else:
            why = _ap3_project(w, dm, x, g, side, cur)
            if why is None:
                return None
            ap3 = False
            _d7c("ap3_fb_" + why)
    side.wait_stream(cur)
    a = None
    if v2:
        with torch.inference_mode(), draft_tp_context(w.draft_parallel_layout):
            a = _agx_for(dm)
        if a is None:
            _st["why"]["ap2_noagx"] = _st["why"].get("ap2_noagx", 0) + 1
        elif int(x.shape[0]) * a[2] * x.element_size() > a[0].ch:
            a = None
            _st["why"]["ap2_big"] = _st["why"].get("ap2_big", 0) + 1
    with torch.cuda.stream(side), torch.inference_mode(), draft_tp_context(w.draft_parallel_layout):
        pre = _project_agx(dm, x, a) if a is not None else dm.project_target_hidden(x)
    ev = torch.cuda.Event()
    ev.record(side)
    pre.record_stream(cur)
    if a is not None:  # the main stream no longer waits before it drops hidden_states: keep x's block off reuse
        x.record_stream(side)
    _st["auxpre"] = (x.data_ptr(), tuple(x.shape), pre, ev, a is not None, side, False)
    return None


def _ap3_project(w, dm, x, g, side, cur):
    """AP3: draft_model.project_target_hidden split over two side streams, same ops in the same order as stock
    (fc -> new_zeros -> column copy -> tp all_reduce -> hidden_norm, DFlashDraftModel._gather_fc_columns):
      green (DT_AP3_SMS SMs): fc (nvjet splitK GEMM + splitKreduce, the DRAM-heavy part) + zeros + column copy
      plain side stream:      custom all-reduce (2shot_push, num_push_blocks = num_sm lamport polls: it needs all its
                              CTAs co-resident, so it never runs inside the SM partition) + hidden_norm
    The main stream waits on the side event at the next draft-block embedding (before its own custom AR) or at
    the append (fallbacks). Returns None when launched, else the fallback reason (v1 plain side stream)."""
    import torch
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.spec_utils import draft_tp_context
    if getattr(dm, "quantizable", True) or getattr(dm, "fc_tp_columns", None) is None \
            or not hasattr(dm, "_gather_fc_columns") or not hasattr(dm, "hidden_norm"):
        return "shape"
    g.wait_stream(cur)
    with torch.cuda.stream(g), torch.inference_mode(), draft_tp_context(w.draft_parallel_layout):
        loc = dm.fc(x)
        s0, s1 = dm.fc_tp_columns
        full = loc.new_zeros(loc.shape[0], int(dm.config.hidden_size))
        full[:, s0:s1] = loc
    eg = torch.cuda.Event()
    eg.record(g)
    if _env_on("DT_AP3_SPLIT"):
        x.record_stream(g)
        _st["ap3_pend"] = (dm, full, eg, side, x.data_ptr(), tuple(x.shape), w.draft_parallel_layout,
                           int(x.shape[0]) // max(1, int(getattr(w, "block_size", 8))))
        _d7c("ap3_launch")
        _log_once(("ap3", int(x.shape[0])), "dtail1 d7: AP3 engaged sms=%s bs=%d rank=%s (fc on a green context "
                  "stream; split: AR + norm after the tail exchange)", _env("DT_AP3_SMS", "64"),
                  int(x.shape[0]) // max(1, int(getattr(w, "block_size", 8))), _tp_rank())
        return None
    side.wait_event(eg)
    with torch.cuda.stream(side), torch.inference_mode(), draft_tp_context(w.draft_parallel_layout):
        pre = dm.hidden_norm(get_parallel().tp_group.all_reduce(full))
    ev = torch.cuda.Event()
    ev.record(side)
    x.record_stream(g)  # read on the green stream; main no longer waits before it drops hidden_states
    full.record_stream(side)
    pre.record_stream(cur)
    _st["auxpre"] = (x.data_ptr(), tuple(x.shape), pre, ev, False, side, True)
    _d7c("ap3_launch")
    _log_once(("ap3", int(x.shape[0])), "dtail1 d7: AP3 engaged sms=%s bs=%d rank=%s (fc on a green context "
              "stream, AR + norm on the side stream)", _env("DT_AP3_SMS", "64"),
              int(x.shape[0]) // max(1, int(getattr(w, "block_size", 8))), _tp_rank())
    return None


def _ap3_split_ar(where):
    """DT_AP3_SPLIT: issue the pending AP3 side AR + hidden_norm now (after the tail's exchange on the main stream):
    the side stream waits on the green fc and on everything enqueued on main so far. Rank-uniform call sites."""
    pend = _st.pop("ap3_pend", None)
    if pend is None:
        return
    import torch
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.spec_utils import draft_tp_context
    dm, full, eg, side, xp, xs, layout, bs = pend
    cur = torch.cuda.current_stream(full.device)
    side.wait_event(eg)
    side.wait_stream(cur)
    with torch.cuda.stream(side), torch.inference_mode(), draft_tp_context(layout):
        pre = dm.hidden_norm(get_parallel().tp_group.all_reduce(full))
    ev = torch.cuda.Event()
    ev.record(side)
    full.record_stream(side)
    pre.record_stream(cur)
    _st["auxpre"] = (xp, xs, pre, ev, False, side, True)
    _d7c("ap3s_" + where)
    _log_once(("ap3s", bs), "dtail1 d9: AP3-split engaged bs=%d rank=%s (fc on the green stream during the tail; AR + "
              "norm after the tail exchange, first launch at %s)", bs, _tp_rank(), where)


def _ap3_split_drop():
    """No consumer this step (rank-uniform): drop the pending AR; main waits on the green fc (it reads the verify
    graph's static hidden buffer, which the next verify rewrites)."""
    pend = _st.pop("ap3_pend", None)
    if pend is None:
        return
    import torch
    torch.cuda.current_stream(pend[1].device).wait_event(pend[2])
    _d7c("ap3s_drop")


def _tpw_fbg_around(original, self, *args, **kwargs):
    out = original(self, *args, **kwargs)
    if not kwargs.get("is_verify"):
        return out
    _st["vgraph"] = bool(getattr(out, "can_run_cuda_graph", False))  # DT_VDIRECT guard (rank-uniform)
    ctx = getattr(_tls, "ctx", None)
    if ctx is None or not ctx[3][2]:
        return out
    import torch
    if torch.cuda.is_current_stream_capturing():
        return out
    v2 = len(ctx[3]) > 6 and bool(ctx[3][6])
    if ctx[3][4] or v2:  # late: launched by _fused after the tail graph; dropped (stock projection) if the tail is stock
        _st["auxpre_req"] = (ctx[0], out, v2)
        return out
    why = _auxpre_launch(ctx[0], out, ap3=len(ctx[3]) > 8 and bool(ctx[3][8]))
    if why is not None:
        _st["why"]["ap_" + why] = _st["why"].get("ap_" + why, 0) + 1
    return out


def _append_v2(w, pre, ev, kw, side=None):
    """AUXPRE-2 steady state of DFlashWorkerV2._append_target_hidden_decode (aux graph captured, overlapped aux
    replay): the 3 small inputs staged on the main stream exactly as stock, the projected hidden copied into the aux
    graph's static buffer on the side stream (ordered after the projection; the previous step's aux replay was joined
    before the draft graph, which precedes this step's tail graph, which the side stream waited on), then the aux
    stream waits on the side as well as on main. Returns None when done, else the fallback reason (stock order)."""
    import sys
    import torch
    if not getattr(w, "_use_aux_graph", False) or kw.get("swa_cache_loc") is not None:
        return "swa"
    if not getattr(w, "_aux_overlap", False) or getattr(w, "_aux_stream", None) is None:
        return "no_overlap"
    mka = getattr(w, "_megakernel_aux", None)
    if mka is not None and int(pre.shape[0]) in mka.draft_aux_rows:
        return "mk_aux"
    if kw.get("corrector_locs") is not None:  # SGLang 1207 LiLiCorr: the aux graph has a 5th static input
        return "corrector"
    c2 = kw.get("cache_loc_2d")
    ins = (pre, kw.get("cache_loc"), kw.get("positions"), kw.get("commit_lens"))
    if c2 is None or any(t is None for t in ins) or set(kw) - {"target_hidden", "cache_loc", "positions",
                                                               "cache_loc_2d", "commit_lens", "swa_cache_loc",
                                                               "corrector_locs"}:
        return "args"
    entry = w._aux_graphs.get((tuple(pre.shape), tuple(c2.shape)))
    if entry is None:
        return "no_entry"
    static = entry[0]
    if any(d.shape != t.shape or d.dtype != t.dtype for d, t in zip(static, ins)):
        return "meta"
    tsc = getattr(sys.modules.get(type(w).__module__), "try_small_copy", None)
    if not (getattr(w, "_batched_small_copy", False) and tsc is not None and tsc(list(static[1:]), list(ins[1:]))):
        for dst, src in zip(static[1:], ins[1:]):
            dst.copy_(src)
    side = side if side is not None else _st["aux_side"]
    with torch.cuda.stream(side):
        static[0].copy_(pre)
    ev2 = torch.cuda.Event()
    ev2.record(side)
    w._aux_stream.wait_event(ev2)
    w._replay_aux_overlapped(entry[1])
    _st["ap2_ev"] = ev2
    return None


def _append_around(original, self, *args, **kwargs):
    if _D7["dem"] or _D7["ap3"]:
        _d7_log()
    _ap3_split_ar("append")
    ap = _st.get("auxpre")
    th = kwargs.get("target_hidden")
    if ap is None or th is None or th.data_ptr() != ap[0] or tuple(th.shape) != ap[1]:
        return original(self, *args, **kwargs)
    import torch
    _st["auxpre"] = None
    if len(ap) > 6 and ap[6] and not ap[4] and _st.get("full") is None and not args:
        k = int(_env("DT_AP3_CHECK_EVERY", "0") or 0)
        if k > 0 and _st["n_steps"] % k == 0:  # rank-uniform: the stock projection on main after the side, bitwise
            from sglang.srt.speculative.spec_utils import draft_tp_context
            torch.cuda.current_stream(th.device).wait_event(ap[3])
            with torch.inference_mode(), draft_tp_context(self.draft_parallel_layout):
                ref = self.draft_model.project_target_hidden(th)
            bad = not torch.equal(ref, ap[2])
            _d7c("ap3_chk")
            if bad:
                _d7c("ap3_bad")
                _log_once("ap3_bad", "dtail1 d7: AP3 CHECK MISMATCH maxdiff %s",
                          float((ref.float() - ap[2].float()).abs().max()))
        why = _append_v2(self, ap[2], ap[3], kwargs, side=ap[5])
        if why is None:
            _st["n_ap"] = _st.get("n_ap", 0) + 1
            _st["ao_ev"] = ap[3]  # the main stream waits on the projection before its next custom AR
            _st.pop("ap2_ev", None)  # ... not here: the aux stream (joined before the draft graph) orders the rest
            _d7c("ap3_ao")
            return None
        _d7c("ap3_fb_" + why)
    if len(ap) > 4 and ap[4] and _st.get("full") is None and not args:
        why = _append_v2(self, ap[2], ap[3], kwargs)
        if why is None:
            _st["n_ap"] = _st.get("n_ap", 0) + 1
            _st["n_ap2"] = _st.get("n_ap2", 0) + 1
            return None
        _st["why"]["ap2_" + why] = _st["why"].get("ap2_" + why, 0) + 1
    torch.cuda.current_stream(th.device).wait_event(ap[3])
    dm = self.draft_model
    pre = ap[2]
    if _st.get("full") is not None:  # check step (rank-uniform): the stock projection on the main stream, bitwise
        from sglang.srt.speculative.spec_utils import draft_tp_context
        with torch.inference_mode(), draft_tp_context(self.draft_parallel_layout):
            ref = dm.project_target_hidden(th)
        _st["ap_bad"] = _st.get("ap_bad", 0) + int(not torch.equal(ref, pre))
        _st["ap_chk"] = _st.get("ap_chk", 0) + 1
    dm.project_target_hidden = lambda t: pre  # instance attribute shadows the method for this one call
    try:
        return original(self, *args, **kwargs)
    finally:
        del dm.project_target_hidden
        _st["n_ap"] = _st.get("n_ap", 0) + 1

# ----------------------------------------------------------------------------------------------- DRAFT-7 (d7a) levers
_D7 = {"dem": _env("DT_DEM") not in ("", "0"), "ap3": _env("DT_AP3") not in ("", "0"), "c": {}, "t_log": 0.0}


def _d7_on(n, name):
    """DT_DEM / DT_AP3 per step: DT_D7_MODE_FILE (real-AL gate; 'A' = both off, 'B' = both on; re-read at most every
    0.5 s, switched while idle) overrides the 0 | 1 | alt env."""
    mf = _env("DT_D7_MODE_FILE", "")
    if mf not in ("", "0"):
        now = time.monotonic()
        if now - _D7.get("mf_t", -1e9) >= 0.5:
            _D7["mf_t"] = now
            try:
                m = open(mf).read().strip()[:1]
            except OSError:
                m = "A"
            if m != _D7.get("mf"):
                logger.warning("dtail1 d7: mode file -> %s rank=%s steps=%d", m, _tp_rank(), _st["n_steps"])
            _D7["mf"] = m
        return _D7.get("mf") == "B"
    return _mode_on(n, name)


def _d7c(k, n=1):
    _D7["c"][k] = _D7["c"].get(k, 0) + n


def _tp_rank():
    try:
        from sglang.srt.runtime_context import get_parallel
        return get_parallel().tp_group.rank_in_group
    except Exception:  # noqa: BLE001
        return -1


def _d7_log():
    now = time.time()
    if now - _D7["t_log"] >= float(_env("DT_LOG_S", "60")):
        _D7["t_log"] = now
        logger.warning("dtail1 d7 stats rank=%s steps=%d %s", _tp_rank(), _st["n_steps"], dict(sorted(_D7["c"].items())))


def _ap3_stream(dev):
    """The AP3 side stream: one green context of DT_AP3_SMS SMs per process (None if unavailable; counted)."""
    s = _st.get("ap3_side")
    if s is None:
        try:
            import torch
            import torch.cuda.green_contexts as gcm
            torch.empty(1, device=dev)  # the driver context must exist before a green context is carved from it
            k = int(_env("DT_AP3_SMS", "64"))
            g = gcm.GreenContext.create(num_sms=k, device_id=dev.index if dev.index is not None else 0)
            s = g.Stream()
            _st["ap3_gc"] = g  # keep the context alive with its stream
            logger.warning("dtail1 d7: AP3 green context ready (%d SMs) rank=%s", k, _tp_rank())
        except Exception as e:  # noqa: BLE001
            logger.warning("dtail1 d7: AP3 green context unavailable (%r): plain side stream", e)
            s = False
        _st["ap3_side"] = s
    return s or None


def _ao_wait(where):
    ev = _st.get("ao_ev")
    if ev is None:
        return
    import torch
    torch.cuda.current_stream().wait_event(ev)
    _st["ao_ev"] = None
    _d7c("ao_wait_" + where)


def _emb_d7_around(original, self, *args, **kwargs):
    """_NormalizedEmbedding.forward: (AP3) order this call's custom AR after the side projection; (DEM) at the draft
    block embedding of a DEM step, record the event every staged input is complete at (D2_PREP ran before it)."""
    ctx = getattr(_tls, "ctx", None)
    if ctx is not None and len(ctx[3]) > 7 and ctx[3][7] and len(args) == 1 and not kwargs:
        try:  # recorded before the AP3 wait below: the staged inputs are complete here, the projection is not needed
            _dem_mark(ctx[0], args[0])
        except Exception as e:  # noqa: BLE001
            _st.pop("dem_e1", None)
            _d7c("dem_mark_exc")
            _log_once("dem_mark_exc", "dtail1 d7: DEM mark failed (%r), stock path", e)
    _ao_wait("emb")
    return original(self, *args, **kwargs)


def _dem_mark(w, x):
    import sys
    import torch
    _st.pop("dem_e1", None)
    buf = getattr(w, "_draft_block_ids_buf", None)
    if buf is None or x.data_ptr() != buf.data_ptr() or x.dim() != 2:
        return
    if getattr(w, "use_compact_draft_cache", False):  # windowed draft cache: other loc sources, not covered
        _d7c("dem_compact")
        return
    if torch.cuda.is_current_stream_capturing():
        return
    bs = int(x.shape[0])
    d2 = sys.modules.get("dtail2_plugin")
    c = getattr(getattr(d2, "_tls", None), "d2", None) if d2 is not None else None
    pl = c.get("pend_loc") if isinstance(c, dict) else None
    if getattr(w, "draft_kv_ring", None) is not None:
        if pl is None:  # the ring locs will be computed after this point (stock block_locs): not stageable
            _d7c("dem_no_fused_ring")
            return
        loc = pl[3]
    else:
        loc = getattr(w, "_draft_verify_out_cache_loc_buf", None)
        if loc is None:
            return
    pos = getattr(w, "_draft_block_positions_buf", None)
    if pos is None:
        return
    ev = torch.cuda.Event()
    ev.record()
    _st["dem_e1"] = {"ev": ev, "bs": bs, "pos": pos.data_ptr(), "loc": loc.data_ptr(), "n": _st["n_steps"]}


def _host2_glue_ok():
    import sys
    h2 = sys.modules.get("host2_plugin")
    St = getattr(h2, "_St", None) if h2 is not None else None
    if St is None:
        return True
    return bool(getattr(St, "glue_on", True)) and int(getattr(St, "check_left", 0) or 0) <= 0


def _take_d7_around(original, self, forward_batch, *args, **kwargs):
    """DecodeCudaGraphRunner._take_early_verify_metadata on the DFlash draft runner: stage + take (DEM)."""
    e = _st.pop("dem_e1", None)
    if e is None:
        return original(self, forward_batch, *args, **kwargs)
    why = None
    try:
        why = _dem_take(self, forward_batch, e, kwargs)
    except Exception as ex:  # noqa: BLE001
        why = "exc"
        _log_once("dem_exc", "dtail1 d7: DEM stage failed (%r), stock path", ex)
    _d7_log()
    if why is True:
        return True
    _d7c("dem_why_" + str(why))
    return original(self, forward_batch, *args, **kwargs)


def _dem_take(r, fb, e, kw):
    import torch
    mr = r.model_runner
    if not getattr(mr, "is_draft_worker", False) or getattr(r, "_early_verify_metadata", None) is not None:
        return "not_draft"
    raw_bs, bs, rag, key = kw.get("raw_bs"), kw.get("bs"), kw.get("is_ragged"), kw.get("key")
    if rag or raw_bs != bs or bs != e["bs"] or key is None:
        return "shape"
    glue = getattr(r, "_metadata_glue", None)
    if glue is None or glue.disabled or not glue.is_captured(key) or not hasattr(glue, "replay"):
        return "glue"
    if getattr(r, "enable_two_batch_overlap", False) or getattr(mr, "lora_manager", None) is not None:
        return "tbo_lora"
    if not _host2_glue_ok():
        return "host2"
    pos, loc, req, sl = fb.positions, fb.out_cache_loc, fb.req_pool_indices, fb.seq_lens
    if pos is None or loc is None or req is None or sl is None:
        return "fields"
    if pos.data_ptr() != e["pos"] or loc.data_ptr() != e["loc"] or pos.numel() != loc.numel():
        return "src"
    from sglang.srt.model_executor.runner.early_verify_metadata import EarlyVerifyMetadata, VerifyInputSources
    em = getattr(r, "_d7_dem", None)
    if em is None:
        em = r._d7_dem = EarlyVerifyMetadata(device=pos.device, log_every=1 << 30)
    em.stage(glue=glue, key=key, registry=r.buffer_registry,
             sources=VerifyInputSources(positions=pos, out_cache_loc=loc, req_pool_indices=req, seq_lens=sl),
             after=e["ev"])
    if not em.take(key=key, forward_batch=fb):
        return "take_mismatch"
    _d7c("dem_taken")
    _log_once(("dem", bs), "dtail1 d7: DEM engaged bs=%d rank=%s (draft glue staged on the side stream, taken)", bs,
              _tp_rank())
    N = int(_env("DT_DEM_CHECK_EVERY", "0"))
    if N > 0 and e["n"] % N == N - 1:
        _dem_check(r, fb, glue, key, bs)
    return True


def _dem_check(r, fb, glue, key, bs):
    """Check step (rank-uniform): after the take (the main stream waited on the side), snapshot the backend metadata
    the staged glue wrote, then run what stock load_batch would: the FULL fill_from (every slot, so a glue read of a
    slot DEM does not stage would show as a mismatch) + the glue replay on the main stream; compare bitwise. The
    following stock fill_from (skip STAGED_SLOTS) rewrites the same values (same sources)."""
    import sys
    h2 = sys.modules.get("host2_plugin")
    snap, same = getattr(h2, "_snap", None), getattr(h2, "_same", None)
    if snap is None or same is None:
        _d7c("dem_chk_noh2")
        return
    got = snap(r.attn_backend, bs)
    n = bs * int(r.captured_req_width)
    r.buffer_registry.fill_from(fb, raw_bs=bs, padded_bs=bs, raw_num_tokens=n, padded_num_tokens=n,
                                pp_proxy_tensors=None)
    glue.replay(key)
    ref = snap(r.attn_backend, bs)
    ok = same(ref, got)
    _d7c("dem_chk")
    if not ok:
        _d7c("dem_bad")
        logger.warning("dtail1 d7: DEM CHECK MISMATCH bs=%d rank=%s", bs, _tp_rank())


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    W2 = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2."
    HookRegistry.register(W2 + "forward_batch_generation", _fbg_around, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.logits_processor.LogitsProcessor.finish_deferred_gather",
                          _fdg_around, HookType.AROUND)
    HookRegistry.register("sglang.srt.speculative.dflash_utils.apply_dflash_simulated_acceptance",
                          _simacc_around, HookType.AROUND)
    if _env_on("DT_TIMER"):
        HookRegistry.register(W2 + "_accept_block", _accept_around, HookType.AROUND)
    if _env("DT_COMMIT") not in ("", "0"):
        # SGLang 1207: 1119's dflash_worker_v2._commit_accept(candidates, accept_len, bonus) is
        # dflash_utils.block_accept_tokens(candidates, num_correct_drafts, bonus_tokens) (same body); _accept_block
        # calls it when the worker does not commit with the Triton dflash_commit_block (see _fused's cm_triton)
        HookRegistry.register("sglang.srt.speculative.dflash_utils.block_accept_tokens", _commit_around,
                              HookType.AROUND)
    if _env("DT_AUXPRE") not in ("", "0") or _env("DT_VDIRECT") not in ("", "0"):
        HookRegistry.register("sglang.srt.managers.tp_worker.TpModelWorker.forward_batch_generation", _tpw_fbg_around,
                              HookType.AROUND)
    if _env("DT_AUXPRE") not in ("", "0"):
        HookRegistry.register(W2 + "_append_target_hidden_decode", _append_around, HookType.AROUND)
    if _D7["dem"] or _D7["ap3"]:
        if _env("D2_EMBG") not in ("", "0"):  # dtail2's D2_EMBG hooks the same embedding forward: refuse the overlap
            logger.warning("dtail1 d7: D2_EMBG on -> DT_DEM / DT_AP3 disabled (same hook target)")
            _D7["dem"] = _D7["ap3"] = False
        else:
            HookRegistry.register("sglang.srt.models.muse_spark_omni._NormalizedEmbedding.forward", _emb_d7_around,
                                  HookType.AROUND)
    if _D7["dem"]:
        HookRegistry.register(
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner._take_early_verify_metadata",
            _take_d7_around, HookType.AROUND)
    logger.warning("dtail1 d7a: DT_DEM=%s DT_AP3=%s (sms %s) DT_AA=%s DT_DEM_CHECK_EVERY=%s DT_AP3_CHECK_EVERY=%s "
                   "DT_D7_MODE_FILE=%s", _env("DT_DEM"), _env("DT_AP3"), _env("DT_AP3_SMS", "64"), _env("DT_AA"),
                   _env("DT_DEM_CHECK_EVERY"), _env("DT_AP3_CHECK_EVERY"), _env("DT_D7_MODE_FILE"))
    logger.warning("dtail1 plugin %s loaded (md5 %s)", RELEASE, _pkg_md5())
    logger.warning("dtail1 plugin v0.7-lmh2: hooks registered (DT_LMH_PAY=%s DT_AUXPRE2=%s DT_VDIRECT=%s DT_VTS=%s DT_VTL=%s DT_AUXPRE=%s DT_AUXPRE_LATE=%s "
                   "DT_COMMIT=%s alt=%s "
                   "graph=%s graph_a=%s fuse=%s check=%s timer=%s)", _env("DT_LMH_PAY", "1"), _env("DT_AUXPRE2"), _env("DT_VDIRECT"), _env("DT_VTS"), _env("DT_VTL"), _env("DT_AUXPRE"),
                   _env("DT_AUXPRE_LATE"), _env("DT_COMMIT"), _env("DT_VTS_ALT", "64"),
                   _env("DT_VTS_GRAPH", "1"), _env("DT_VTS_GRAPH_A"), _env("DT_VTS_FUSE"), _env("DT_VTS_CHECK_EVERY"),
                   _env("DT_TIMER"))
