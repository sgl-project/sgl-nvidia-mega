"""MINTAIL-1 SGLang general plugin (SGLang 1119 / 6b374a55): DFLASH decode-tail observability and tail levers.

Loaded through the ``sglang.srt.plugins`` entry point (dist-info next to this package); off unless MT_TIMER=1.

  MT_TIMER=1   Profiler-off device timer for every DFLASH decode step (CUDA events on the worker's main stream; no
               syncs: a step's events are read once its last event has completed). Phase marks, in program order:
                 s0 forward_batch_generation entry (decode / target-verify only)
                 d0/d1 around the draft model forward (draft graph replay + its runner prep)
                 v0/v1 around the target verify forward (verify graph / mk)
                 a0/a1 around _accept_block (sampling + accept + simulated acceptance)
                 x0/x1 around _append_target_hidden_decode (aux append: fc, norm, KV proj, KV writes)
                 s1 forward_batch_generation return
               Segments reported (median us over the last MT_TIMER_EVERY steps, TP0 log line "mintail timer"):
                 prep = s0->d0, draft = d0->d1, glue = d1->v0, verify = v0->v1, gather = v1->a0 (logits gather /
                 adjust), accept = a0->a1, post = a1->x0, aux = x0->x1, tail_end = x1->s1, gap = s1->next s0
                 (scheduler / host between steps), step = s0->next s0.
               Event records are ~1 us GPU-side each (10 per step); compare arms with the timer in both.
    MT_TIMER_EVERY  steps per report (default 400)
  MT_AGRAPH=1  CUDA-graph the selector sampling accept (agraph.py; Q1, synthetic acceptance stays eager).
  Always (plugin loaded): at the 64th DFLASH decode step every rank logs, once, how the worker resolved 1119's DFLASH
  decode-tail switches: "mintail: dflash tail tp_aux_fc=.. aux_graph=.. aux_overlap=.. small_copy=.. cand_ag=..
  l2pf=.. agraph=.." (several resolve to off on unsupported layouts, and none logs on its own).
    MT_TIMER_HOST=1 also host-side: per mark, the host perf_counter (segments reported as h_<seg>) and whether the
               GPU had already drained the previous mark's event when the host reached this mark (st_<mark> = fraction
               of steps; 1.0 = the GPU was idle waiting for the host there). Adds one event query per mark (~1 us host).
"""
from __future__ import annotations

import logging
import os
import statistics
import time

logger = logging.getLogger("mintail_plugin")

_MARKS = ("s0", "d0", "d1", "v0", "v1", "a0", "a1", "x0", "x1", "s1")
_SEGS = (("prep", "s0", "d0"), ("draft", "d0", "d1"), ("glue", "d1", "v0"), ("verify", "v0", "v1"),
         ("gather", "v1", "a0"), ("accept", "a0", "a1"), ("post", "a1", "x0"), ("aux", "x0", "x1"),
         ("tail_end", "x1", "s1"))


class _Timer:
    def __init__(self):
        import torch
        self.torch = torch
        self.every = int(os.environ.get("MT_TIMER_EVERY", "400"))
        self.cur = None  # dict mark -> event for the step being recorded
        self.pending = []  # completed-recording steps waiting for their events
        self.rows = []
        self.prev_s0 = None
        self.worker = None
        self.rank0 = None
        self.pool = []
        self.host = os.environ.get("MT_TIMER_HOST", "0") not in ("", "0")
        self.last_ev = None

    def _ev(self):
        if self.pool:
            return self.pool.pop()
        return self.torch.cuda.Event(enable_timing=True)

    def mark(self, name):
        if self.cur is None:
            return
        torch = self.torch
        if torch.cuda.is_current_stream_capturing():
            return
        if self.host:
            self.cur["_h_" + name] = time.perf_counter_ns()
            self.cur["_st_" + name] = 1.0 if (self.last_ev is not None and self.last_ev.query()) else 0.0
        e = self._ev()
        e.record()
        self.cur[name] = e
        self.last_ev = e

    def begin(self, worker):
        if self.rank0 is None:
            try:
                self.rank0 = int(getattr(worker, "_target_tp_rank", 0)) == 0
            except Exception:
                self.rank0 = True
        self.worker = worker
        self.cur = {}
        self.mark("s0")

    def end(self):
        if self.cur is None:
            return
        self.mark("s1")
        self.pending.append(self.cur)
        self.cur = None
        self._drain()

    def _drain(self):
        while len(self.pending) >= 2 and self.pending[1].get("s0") is not None and self.pending[1]["s0"].query():
            st, nxt = self.pending.pop(0), self.pending[0]
            row = {}
            for seg, a, b in _SEGS:
                if a in st and b in st:
                    row[seg] = st[a].elapsed_time(st[b]) * 1000.0
            if "s1" in st:
                row["gap"] = st["s1"].elapsed_time(nxt["s0"]) * 1000.0
            row["step"] = st["s0"].elapsed_time(nxt["s0"]) * 1000.0
            if self.host:
                for seg, a, b in _SEGS:
                    if "_h_" + a in st and "_h_" + b in st:
                        row["h_" + seg] = (st["_h_" + b] - st["_h_" + a]) / 1000.0
                if "_h_s1" in st and "_h_s0" in nxt:
                    row["h_gap"] = (nxt["_h_s0"] - st["_h_s1"]) / 1000.0
                    row["h_step"] = (nxt["_h_s0"] - st["_h_s0"]) / 1000.0
                for m in _MARKS:
                    if "_st_" + m in st:
                        row["st_" + m] = st["_st_" + m]
            self.rows.append(row)
            self.pool.extend(v for k, v in st.items() if not k.startswith("_"))
            if len(self.rows) >= self.every:
                self._report()

    def _report(self):
        rows, self.rows = self.rows, []
        if not self.rank0:
            return
        keys = [s for s, _, _ in _SEGS] + ["gap", "step"]
        if self.host:
            keys += ["h_" + k for k in keys]
        parts = []
        for k in keys:
            v = [r[k] for r in rows if k in r]
            if v:
                parts.append(f"{k}={statistics.median(v):.1f}")
        if self.host:
            for m in _MARKS:
                v = [r["st_" + m] for r in rows if "st_" + m in r]
                if v:
                    parts.append(f"st_{m}={sum(v) / len(v):.2f}")
        logger.warning("mintail timer n=%d (us, median): %s", len(rows), " ".join(parts))


_T = None
_STATE = {"n": 0, "done": False}


def _tail_state(worker):
    """How the worker resolved the 1119 DFLASH decode-tail switches (attributes only; no side effects)."""
    out = {}
    dm = getattr(worker, "draft_model", None)
    out["tp_aux_fc"] = getattr(dm, "fc_tp_columns", None) is not None
    out["aux_graph"] = bool(getattr(worker, "_use_aux_graph", False))
    out["aux_overlap"] = bool(getattr(worker, "_aux_overlap", False))
    out["small_copy"] = bool(getattr(worker, "_batched_small_copy", False))
    try:
        from sglang.srt.models import dflash as dmod
        reg = dmod._candidate_ag_registered
        # only read cached results. Never call k3_ar_fusion.enabled() here: it is a lazy auto-probe that leases the
        # TP symmetric workspace on first call (MINLAT-3 12-03: it turned K3 on in the FCAG-off F' stack,
        # ml-agx-tp8mk5fp-c2m1-1203-0230). reg is only ever cached after dflash saw k3 enabled.
        fcag = os.environ.get("SGLANG_OPT_DFLASH_FUSED_CANDIDATE_AG", "0") not in ("", "0")
        out["cand_ag"] = bool(fcag and reg.cache_info().currsize > 0 and reg())
    except Exception:
        out["cand_ag"] = None
    try:
        from sglang.srt.speculative.dflash_draft_l2_prefetch import DraftL2Prefetch
        hooks = getattr(getattr(worker, "draft_model_runner", None), "capture_head_hooks", []) or []
        out["l2pf"] = any(isinstance(getattr(h, "__self__", None), DraftL2Prefetch) for h in hooks)
    except Exception:
        out["l2pf"] = None
    out["agraph"] = os.environ.get("MT_AGRAPH", "0") not in ("", "0")
    return out


def _state_around(orig, self, *args, **kwargs):
    if _STATE["done"]:
        return orig(self, *args, **kwargs)
    # classify before the call: the worker rewrites batch.forward_mode during the step
    try:
        batch = args[0] if args else kwargs.get("batch")
        fm = getattr(batch, "forward_mode", None)
        decode = (fm is not None and not fm.is_extend() and not fm.is_idle()
                  and not getattr(batch, "is_extend_in_batch", False))
    except Exception:
        decode = False
    out = orig(self, *args, **kwargs)
    if decode:
        _STATE["n"] += 1
        if _STATE["n"] >= 64:
            _STATE["done"] = True
            try:
                st = _tail_state(self)
                logger.warning("mintail: dflash tail %s (tp rank %s)",
                               " ".join(f"{k}={v}" for k, v in st.items()), getattr(self, "_target_tp_rank", "?"))
            except Exception as e:
                logger.warning("mintail: dflash tail state unavailable: %r", e)
    return out


def _fbg_around(orig, self, batch, *args, **kwargs):
    fm = getattr(batch, "forward_mode", None)
    decode = (fm is not None and not fm.is_extend() and not fm.is_idle()
              and not getattr(batch, "is_extend_in_batch", False))
    if not decode:
        return orig(self, batch, *args, **kwargs)
    _T.begin(self)
    try:
        return orig(self, batch, *args, **kwargs)
    finally:
        _T.end()


def _mr_forward_around(orig, self, *args, **kwargs):
    w = _T.worker if _T is not None else None
    if _T is None or _T.cur is None or w is None:
        return orig(self, *args, **kwargs)
    if self is getattr(w, "draft_model_runner", None):
        _T.mark("d0")
        out = orig(self, *args, **kwargs)
        _T.mark("d1")
        return out
    return orig(self, *args, **kwargs)


def _tpw_fbg_around(orig, self, *args, **kwargs):
    if _T is None or _T.cur is None or not kwargs.get("is_verify", False):
        return orig(self, *args, **kwargs)
    _T.mark("v0")
    out = orig(self, *args, **kwargs)
    _T.mark("v1")
    return out


def _wrap(a, b):
    def around(orig, self, *args, **kwargs):
        if _T is None or _T.cur is None:
            return orig(self, *args, **kwargs)
        _T.mark(a)
        out = orig(self, *args, **kwargs)
        _T.mark(b)
        return out
    return around


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    global _T
    on = []
    HookRegistry.register("sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.forward_batch_generation",
                          _state_around, HookType.AROUND)
    on.append("state")
    if os.environ.get("MT_TIMER", "0") not in ("", "0"):
        _T = _Timer()
        W = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2."
        HookRegistry.register(W + "forward_batch_generation", _fbg_around, HookType.AROUND)
        HookRegistry.register(W + "_accept_block", _wrap("a0", "a1"), HookType.AROUND)
        HookRegistry.register(W + "_append_target_hidden_decode", _wrap("x0", "x1"), HookType.AROUND)
        HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.forward", _mr_forward_around,
                              HookType.AROUND)
        HookRegistry.register("sglang.srt.managers.tp_worker.TpModelWorker.forward_batch_generation",
                              _tpw_fbg_around, HookType.AROUND)
        on.append("timer")
    if os.environ.get("MT_AGRAPH", "0") not in ("", "0"):
        from .agraph import AcceptGraph
        state = {"ag": None}

        def _ag_around(orig, self, *args, **kwargs):
            if state["ag"] is None:
                state["ag"] = AcceptGraph()
            return state["ag"](orig, self, *args, **kwargs)
        HookRegistry.register("sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2._selector_sampling_accept",
                              _ag_around, HookType.AROUND)
        on.append("agraph")
        if os.environ.get("MT_AGRAPH_TRAIL", "0") not in ("", "0"):
            from . import agraph as _agm

            def _hist_around(orig, self, num_correct_drafts):
                if num_correct_drafts < 0 or num_correct_drafts > 64:
                    logger.warning("mintail trail: num_correct=%r rid=%s verify_ct=%s trail=%s", num_correct_drafts,
                                   getattr(self, "rid", "?"), getattr(self, "spec_verify_ct", "?"), list(_agm.TRAIL))
                return orig(self, num_correct_drafts)
            # p1207: Req moved to sglang.srt.managers.req (schedule_batch re-imports the same class)
            HookRegistry.register("sglang.srt.managers.req.Req.update_spec_correct_drafts_histogram",
                                  _hist_around, HookType.AROUND)
            on.append("trail")
    logger.warning("mintail plugin loaded: %s", on or "nothing")
    logger.warning("mintail p1207: agraph reads SamplingBatchInfo.facts (SGLang 1207)")
