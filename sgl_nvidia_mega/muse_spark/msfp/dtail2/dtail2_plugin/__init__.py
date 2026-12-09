"""dtail2 (DTAIL-2, msfp): the TEP8 D decode step's remaining eager draft-prep glue (notes/kernels/dtail2.md).
Composes with dtail1 v0.3 (both wrap DFlashWorkerV2.forward_batch_generation: allow_hook_overlap).

Levers (each 0 | 1 | alt; alt flips every <NAME>_ALT (default D2_ALT = 64) rank-uniform decode steps):
  D2_PREP   one Triton kernel = _prepare_dflash_draft_block (block ids, positions, verify cache locs)
            + DFlashDraftKVRing.block_locs (paged ring, 5 torch / Triton ops) + _SelectorDraftSampler.
            stage_sampling_params (clamp, top_k <= 1, copy): 9 dependent eager launches -> 1. Integer math and
            the same fp32 clamp constant / NaN rule: Q1.
  D2_EMBG   per-bs CUDA graph of the draft block embedding (_NormalizedEmbedding: vocab-parallel embedding +
            custom AR (eager plan) + norm) whose last op writes the draft runner's static input_embeds, so the
            draft load_batch copy becomes a same-data no-op. Same kernels / inputs: Q1. The AR moves into a graph
            on the same stream at the same point (fuzz gate).
  D2_POST   (v0.2) the verify runner's num_token_non_padded post-fill (localize: sub + clamp, then DtoD) -> one DtoD
            from a per-(global count, padded tokens) device constant computed once by the stock post-fill. Q1 (int).
  DT_VDIRECT  dtail1 v0.4's lever 4 toggle; read here only for the timer mode key (same rank-uniform step clock).
Hooks:
  AROUND DFlashWorkerV2.forward_batch_generation   step context / rank-uniform step clock / timer; D2_POST installs
                                                   (once) an instance-level post_fill wrapper on the target decode
                                                   runner's num_token_non_padded GraphSlot
  AROUND dflash._prepare_dflash_draft_block_unchecked   D2_PREP fused kernel (decode draft block call only)
  AROUND DFlashDraftKVRing.block_locs                    returns the fused kernel's ring locs (same inputs only)
  AROUND _BoundRuntimeDraftSampler.prepare_step          skipped when the fused kernel staged this bs / sampling_info
                                                   (1119: DFlashWorkerV2._stage_draft_sampler, removed in 1207)
  AROUND muse_spark_omni._NormalizedEmbedding.forward    D2_EMBG (input = the worker's static block-ids buffer only)
Dev env:
  D2_CHECK_EVERY N  every N steps (rank-uniform) recompute the stock results on the same inputs and compare bitwise
                    (prep: ids / positions / cache locs / ring locs / temperatures / greedy mask; embg: embedding);
                    the stock values are what the step then uses
  D2_TIMER 1        device step timer per mode: CUDA event at each decode forward_batch_generation entry; step =
                    entry -> next entry; the first step after a mode flip and steps followed by a non-decode call
                    are dropped; TP0 logs "dtail2 timer" every D2_TIMER_EVERY (200) steps per (mode, bs)
                    (v0.3: mode = p<prep> e<embg> q<post> v<DT_VDIRECT> x<DT_AUXPRE2> a<D2_AA>; the dtail1 toggles are
                    read from the same env on the same rank-uniform step count)
  D2_AA 0|alt       no-op toggle folded into the timer mode key (A/A noise floor)
  D2_LOG_S 60       counters ("dtail2 stats")
"""
from __future__ import annotations

import logging
import os
import statistics
import threading
import time

logger = logging.getLogger("dtail2")


def _pkg_md5():
    """MEGA-15 12-04 (AUDIT-31 #6 identity line): md5 of this package's MD5SUMS rows (every file under dtail2_plugin/,
    C-sorted): grep "  ./dtail2_plugin/" <rel>/MD5SUMS | md5sum | cut -c1-8. Read from the mounted files at load."""
    import hashlib

    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rel = sorted(os.path.relpath(os.path.join(r, f), d) for r, dn, fs in os.walk(d)
                     if "__pycache__" not in r for f in fs if not f.endswith((".pyc", ".pyo")))
        rows = "".join("%s  ./dtail2_plugin/%s\n" % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
                       for f in rel)
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]

_tls = threading.local()
_st = {"n": 0, "t_log": 0.0, "logged": set(), "cnt": {}, "why": {}, "graphs": {}, "stream": None, "pool": None,
       "kern": None}


def _env(name, default="0"):
    return os.environ.get(name, default).strip()


def _mode_on(n, name):
    m = _env(name, "0")
    if m == "alt":
        return (n // max(1, int(_env(name + "_ALT", _env("D2_ALT", "64"))))) % 2 == 1
    return m not in ("", "0", "false", "False")


def _inc(key, k=1):
    _st["cnt"][key] = _st["cnt"].get(key, 0) + k


def _why(key):
    _st["why"][key] = _st["why"].get(key, 0) + 1


def _log_once(key, msg, *a):
    if key not in _st["logged"]:
        _st["logged"].add(key)
        logger.warning(msg, *a)


# ----------------------------------------------------------------------------------------------- fused prep kernel
def _kernel():
    if _st["kern"] is not None:
        return _st["kern"]
    import triton
    import triton.language as tl

    @triton.jit
    def _d2_prep_kernel(bonus_ptr, prefix_ptr, req_ptr, r2t_ptr, ids_ptr, pos_ptr, loc_ptr, ring_ptr, minpos_ptr,
                        tin_ptr, topk_ptr, tout_ptr, greedy_ptr,
                        bonus_s, prefix_s, req_s, r2t_row_s, ids_row_s, pos_row_s, loc_row_s, tin_s, topk_s,
                        r2t_width, block_size, mask_token_id, rows_per_req, dcp_size, sink_add,
                        RING: tl.constexpr, PAGED: tl.constexpr, STAGE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
        # == _prepare_dflash_draft_block_contig_kernel (same loads / casts / stores)
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        row_mask = cols < block_size
        prefix_len = tl.load(prefix_ptr + row * prefix_s)
        req_idx = tl.load(req_ptr + row * req_s)
        bonus_token = tl.load(bonus_ptr + row * bonus_s)
        logical_pos = prefix_len.to(tl.int64) + cols
        valid = row_mask & (logical_pos < r2t_width)
        req_row_ptr = r2t_ptr + req_idx * r2t_row_s
        slot_ids = tl.load(req_row_ptr + logical_pos, mask=valid, other=0)
        block_ids = tl.full((BLOCK_SIZE,), mask_token_id, tl.int64)
        block_ids = tl.where(cols == 0, bonus_token.to(tl.int64), block_ids)
        tl.store(ids_ptr + row * ids_row_s + cols, block_ids, mask=row_mask)
        tl.store(pos_ptr + row * pos_row_s + cols, logical_pos, mask=row_mask)
        tl.store(loc_ptr + row * loc_row_s + cols, slot_ids.to(tl.int64), mask=row_mask)
        # == DFlashDraftKVRing.block_locs: (positions - min_pos[req].to(int64)) -> _dflash_ring_block_locs_kernel
        #    -> + (sink_rows - 1)  (paged); the kernel alone (unpaged)
        if RING:
            pos = logical_pos
            if PAGED:
                pos = pos - tl.load(minpos_ptr + req_idx).to(tl.int64)
            req = req_idx.to(tl.int64)
            q = pos // dcp_size
            r = pos - q * dcp_size
            q = tl.where(r < 0, q - 1, q)
            r = tl.where(r < 0, r + dcp_size, r)
            rr = q % rows_per_req
            rr = tl.where(rr < 0, rr + rows_per_req, rr)
            local = 1 + req * rows_per_req + rr
            out = local * dcp_size + r
            if PAGED:
                out = out + sink_add
            tl.store(ring_ptr + row * block_size + cols, out, mask=row_mask)
        # == _SelectorDraftSampler.stage_sampling_params
        if STAGE == 1:
            t = tl.load(tin_ptr + row * tin_s).to(tl.float32)
            # torch.clamp(min=1e-5) = isnan(v) ? v : max(v, 1e-5f), the NaN passed through bit for bit. The NaN
            # test is on the bits (v0.4): the v0.2 float select returned NaN as 0x7fffffff, not the input 0x7fc00000
            # (lab test: 38 / 400 cases, all NaN temperatures)
            tb = t.to(tl.int32, bitcast=True)
            t = tl.where((tb & 0x7FFFFFFF) > 0x7F800000, t, tl.where(t < 1e-5, 1e-5, t))
            tl.store(tout_ptr + row, t)
            k = tl.load(topk_ptr + row * topk_s)
            tl.store(greedy_ptr + row, k <= 1)
        if STAGE == 2:
            tl.store(tout_ptr + row, 1.0)
            tl.store(greedy_ptr + row, True)

    _st["kern"] = (_d2_prep_kernel, triton)
    return _st["kern"]


def _host_staged_sampler(sampler):
    """The draft sampler whose rows are staged from the host (``stage_sampling_params``), or None.
    1119: DFlashWorkerV2._draft_sampler itself (_SelectorDraftSampler / _MegakernelSelectorDraftSampler), staged by
    DFlashWorkerV2._stage_draft_sampler (dflash_worker_v2.py 1119 l.1396-1403, called at l.4117). 1207 (11249fb587ad):
    a bound runtime's sampler is wrapped in _BoundRuntimeDraftSampler (l.439), staged by its prepare_step (l.467-473:
    the same max_bs gate, then runtime_sampler.stage_sampling_params), which the worker calls at the same point
    (l.3605); the stock 1207 _SelectorDraftSampler resolves temperatures / greedy rows inside the graph from the
    sampling-params table (prepare_step l.399; no host staging: nothing to fuse)."""
    if sampler is None:
        return None
    rs = getattr(sampler, "runtime_sampler", None)
    if rs is not None:
        sampler = rs
    if not hasattr(sampler, "stage_sampling_params"):
        return None
    return sampler


def _rc(t):
    """row-major contiguous 2D"""
    return t.dim() == 2 and t.stride(1) == 1 and t.stride(0) == t.shape[1]


def _prep_fused(c, kw):
    """None = engaged; else the fallback reason (nothing launched)."""
    import torch
    if torch.cuda.is_current_stream_capturing():
        return "capturing"
    w, batch = c["w"], c["batch"]
    bonus, prefix, req = kw["bonus_tokens"], kw["prefix_lens"], kw["req_pool_indices"]
    r2t, ids, pos, loc = kw["req_to_token"], kw["block_ids_out"], kw["positions_out"], kw["cache_loc_out"]
    bs = int(bonus.numel())
    if bs == 0:
        return "empty"
    buf = getattr(w, "_draft_block_ids_buf", None)
    if buf is None or ids.data_ptr() != buf.data_ptr():
        return "not_draft_block"
    if getattr(w, "use_compact_draft_cache", False):
        return "compact"
    if r2t.ndim != 2 or r2t.stride(1) != 1 or not (_rc(ids) and _rc(pos) and _rc(loc)):
        return "layout"
    block = int(ids.shape[1])
    if block != int(w.block_size) or tuple(pos.shape) != (bs, block) or tuple(loc.shape) != (bs, block) \
            or int(ids.shape[0]) != bs or prefix.numel() != bs or req.numel() != bs:
        return "shape"
    if bonus.dim() != 1 or prefix.dim() != 1 or req.dim() != 1:
        return "dims"
    if req.data_ptr() != batch.req_pool_indices.data_ptr():
        return "req_alias"
    dev = ids.device
    ring = getattr(w, "draft_kv_ring", None)
    RING = ring is not None
    PAGED = bool(RING and ring.paged)
    L = torch.empty(bs * block, dtype=torch.int64, device=dev) if RING else ids
    minpos = ring.min_pos if PAGED else ids
    if PAGED and (minpos.dim() != 1 or minpos.stride(0) != 1):
        return "minpos"
    rpr = int(ring.rows_per_req) if RING else 1
    dcp = int(ring.dcp_size) if RING else 1
    sink_add = int(ring.sink_rows) - 1 if PAGED else 0
    STAGE, si, sampler = 0, None, None
    if getattr(w, "selector", None) is not None or getattr(w, "lilicorr", None) is not None:
        sampler = _host_staged_sampler(getattr(w, "_draft_sampler", None))
        if sampler is not None and (sampler.max_bs is None or bs <= sampler.max_bs):
            si = batch.sampling_info
            if si is None or not sampler.sampling_enabled:
                STAGE = 2
            else:
                tin = si.temperatures.view(-1)
                topk = si.top_ks.view(-1) if si.top_ks is not None else None
                if topk is None or tin.numel() < bs or topk.numel() != bs:
                    return "si_shape"
                if not (tin.is_floating_point() and tin.device == dev and topk.device == dev):
                    return "si_dtype"
                STAGE = 1
    if STAGE == 1:
        tin, topk = si.temperatures.view(-1), si.top_ks.view(-1)
        tin_s, topk_s = tin.stride(0), topk.stride(0)
    else:
        tin = topk = ids
        tin_s = topk_s = 0
    tout = sampler.temperatures if STAGE else ids
    greedy = sampler.greedy_mask if STAGE else ids
    kern, triton = _kernel()
    BS = triton.next_power_of_2(block)
    kern[(bs,)](bonus, prefix, req, r2t, ids, pos, loc, L, minpos, tin, topk, tout, greedy,
                bonus.stride(0), prefix.stride(0), req.stride(0), r2t.stride(0), ids.stride(0), pos.stride(0),
                loc.stride(0), tin_s, topk_s,
                int(r2t.shape[1]), block, int(kw["mask_token_id"]), rpr, dcp, sink_add,
                RING=RING, PAGED=PAGED, STAGE=STAGE, BLOCK_SIZE=BS, num_warps=1)
    c["pend_loc"] = (pos.data_ptr(), bs * block, req.data_ptr(), L) if RING else None
    c["staged"] = (bs, si) if STAGE else None
    c["prep_bs"] = bs
    return None


def _check_prep(c, original, kw):
    """Check step (rank-uniform): the stock prepare / block_locs / staging on the same inputs; the stock values stand."""
    import torch
    ids, pos, loc = kw["block_ids_out"], kw["positions_out"], kw["cache_loc_out"]
    mine = (ids.clone(), pos.clone(), loc.clone())
    original(**kw)  # stock prepare, in place
    bad = [n for n, a, b in zip(("ids", "pos", "loc"), mine, (ids, pos, loc)) if not torch.equal(a, b)]
    w, batch = c["w"], c["batch"]
    p = c.get("pend_loc")
    if p is not None:
        ring = w.draft_kv_ring
        from sglang.kernels.ops.speculative.dflash_ring_locs import dflash_ring_block_locs
        block = int(ids.shape[1])
        positions = pos.reshape(-1)
        req = batch.req_pool_indices
        if ring.paged:
            positions = (positions.reshape(-1, block) - ring.min_pos[req].to(positions.dtype)[:, None]).reshape(-1)
        ref = dflash_ring_block_locs(req, positions, block_size=block, rows_per_req=ring.rows_per_req,
                                     dcp_size=ring.dcp_size)
        ref = ref + (ring.sink_rows - 1) if ring.paged else ref
        if not torch.equal(ref, p[3]):
            bad.append("ring")
        p[3].copy_(ref)
    s = c.get("staged")
    if s is not None:
        sampler = _host_staged_sampler(w._draft_sampler)
        bs = s[0]
        mt, mg = sampler.temperatures[:bs].clone(), sampler.greedy_mask[:bs].clone()
        type(sampler).stage_sampling_params(sampler, bs=bs, sampling_info=s[1])
        if not torch.equal(mt, sampler.temperatures[:bs]):
            bad.append("temp")
        if not torch.equal(mg, sampler.greedy_mask[:bs]):
            bad.append("greedy")
    _inc("chk_prep")
    if bad:
        _inc("chk_prep_bad")
        _log_once("prepbad" + ",".join(bad), "dtail2 CHECK prep mismatch %s bs=%s", bad, c.get("prep_bs"))


def _prep_around(original, *args, **kwargs):
    c = getattr(_tls, "d2", None)
    if c is None or not c["prep"] or args:
        return original(*args, **kwargs)
    try:
        why = _prep_fused(c, kwargs)
    except Exception as e:  # never raise into the worker (it would drop its Triton prepare for good)
        why = "exc"
        _log_once("prepexc", "dtail2: fused prep failed, stock path: %r", e)
    if why is not None:
        _why("prep_" + why)
        c["pend_loc"] = c["staged"] = None
        return original(*args, **kwargs)
    _inc("prep")
    if c["check"]:
        _check_prep(c, original, kwargs)
    return None


def _bloc_around(original, self, *args, **kwargs):
    c = getattr(_tls, "d2", None)
    p = c.get("pend_loc") if c is not None else None
    if p is not None and len(args) >= 2 and not kwargs:
        req, positions = args[0], args[1]
        if (self is c["w"].draft_kv_ring and positions.data_ptr() == p[0] and positions.numel() == p[1]
                and req.data_ptr() == p[2]):
            c["pend_loc"] = None
            _inc("bloc")
            return p[3]
        _why("bloc_mismatch")
    return original(self, *args, **kwargs)


def _stage_around(original, self, *args, **kwargs):
    """AROUND _BoundRuntimeDraftSampler.prepare_step (1207; 1119 hooked DFlashWorkerV2._stage_draft_sampler, whose body
    moved there): skipped when the fused prep kernel already staged this bs / sampling_info into this worker's sampler."""
    c = getattr(_tls, "d2", None)
    s = c.get("staged") if c is not None else None
    if s is not None and not args and kwargs.get("bs") == s[0] and kwargs.get("sampling_info") is s[1] \
            and self is c["w"]._draft_sampler:
        c["staged"] = None
        _inc("stage_skip")
        return None
    if s is not None:
        _why("stage_mismatch")
    return original(self, *args, **kwargs)


# ----------------------------------------------------------------------------------------------- embedding graph
def _emb_around(original, self, *args, **kwargs):
    c = getattr(_tls, "d2", None)
    if c is None or not c["embg"] or len(args) != 1 or kwargs:
        return original(self, *args, **kwargs)
    x = args[0]
    w = c["w"]
    buf = getattr(w, "_draft_block_ids_buf", None)
    if buf is None or x.data_ptr() != buf.data_ptr() or x.dim() != 2 or int(x.shape[1]) != int(w.block_size):
        return original(self, *args, **kwargs)
    import torch
    if torch.cuda.is_current_stream_capturing():
        return original(self, *args, **kwargs)
    try:
        r = _embg(c, original, self, x)
    except Exception as e:
        _log_once("embexc", "dtail2: embedding graph failed, stock path: %r", e)
        _why("embg_exc")
        r = None
    if r is None:
        return original(self, *args, **kwargs)
    return r


def _embg(c, original, mod, x):
    import torch
    w = c["w"]
    bs, block = int(x.shape[0]), int(x.shape[1])
    runner = getattr(w.draft_model_runner, "decode_cuda_graph_runner", None)
    ie = getattr(getattr(runner, "buffers", None), "input_embeds", None)
    if ie is None or ie.dim() != 2 or int(ie.shape[0]) < bs * block or not ie.is_contiguous():
        _why("embg_nobuf")
        return None
    if float(getattr(w, "_noise_embed_scale", 1.0)) != 1.0:
        _why("embg_scale")
        return None
    key = (bs, x.data_ptr(), ie.data_ptr())
    g = _st["graphs"].get(key)
    if g == "failed":
        _why("embg_failed")
        return None
    out = ie[: bs * block].view(bs, block, ie.shape[-1])
    if g is None:
        # first use of this bs: stock eager (= warm-up, all ranks in lockstep: same bs, same step), then capture
        ref = original(mod, x)
        if ref.dtype != ie.dtype or tuple(ref.shape) != (bs, block, int(ie.shape[-1])):
            _st["graphs"][key] = "failed"
            _why("embg_shape")
            return ref
        dev = x.device
        if _st["stream"] is None:
            _st["stream"] = torch.cuda.Stream(device=dev)
            _st["pool"] = torch.cuda.graph_pool_handle()
        s = _st["stream"]
        main = torch.cuda.current_stream(dev)
        g = torch.cuda.CUDAGraph()
        try:
            s.wait_stream(main)
            with torch.cuda.graph(g, pool=_st["pool"], stream=s, capture_error_mode="thread_local"):
                e = original(mod, x)
                out.copy_(e)
            main.wait_stream(s)
        except Exception as ex:
            _st["graphs"][key] = "failed"
            _log_once("embcap", "dtail2: embedding graph capture failed bs=%d: %r", bs, ex)
            _why("embg_capfail")
            return ref
        _st["graphs"][key] = g
        _log_once("embcap%d" % bs, "dtail2: captured embedding graph bs=%d", bs)
        _inc("embg_capture")
        return ref
    g.replay()
    _inc("embg")
    if c["check"]:
        ref = original(mod, x)
        _inc("chk_emb")
        if not torch.equal(ref, out):
            _inc("chk_emb_bad")
            _log_once("embbad", "dtail2 CHECK embedding mismatch bs=%d", bs)
            out.copy_(ref)
    return out


# ----------------------------------------------------------------------------------------------- verify post-fill
def _install_post(w):
    _st["post_inst"] = None
    try:
        runner = w.target_worker.model_runner.decode_cuda_graph_runner
        slot = runner.buffer_registry.get_slot("num_token_non_padded")
        orig = slot.post_fill
        if orig is None:
            _why("post_noslot")
            return
    except Exception as e:
        _log_once("postinst", "dtail2: D2_POST not installed: %r", e)
        _why("post_noinst")
        return
    import torch
    cache = {}

    def pf(buf, fb, ctx):
        c = getattr(_tls, "d2", None)
        g = getattr(fb, "global_num_token_non_padded_cpu", None)
        if c is None or not c["post"] or fb.global_num_token_non_padded is None or type(g) is not int \
                or torch.cuda.is_current_stream_capturing():
            return orig(buf, fb, ctx)
        key = (g, int(ctx.padded_num_tokens), buf.data_ptr(), tuple(buf.shape), buf.dtype)
        k = cache.get(key)
        if k is None:
            k = torch.empty_like(buf)
            orig(k, fb, ctx)  # the stock localization, once per key
            cache[key] = k
            _inc("post_const")
        if c["check"]:
            orig(buf, fb, ctx)
            _inc("chk_post")
            if not torch.equal(buf, k):
                _inc("chk_post_bad")
                _log_once("postbad", "dtail2 CHECK post-fill mismatch key=%s", key[:2])
            return None
        buf.copy_(k)
        _inc("post")
        return None

    slot.post_fill = pf
    _st["post_inst"] = slot
    _log_once("postok", "dtail2: D2_POST post-fill wrapper installed on the target decode runner")


# ----------------------------------------------------------------------------------------------- timer / stats
class _Timer:
    def __init__(self):
        import torch
        self.torch = torch
        self.every = int(_env("D2_TIMER_EVERY", "200"))
        self.pool, self.rows, self.cur, self.pend = [], {}, None, []

    def begin(self, bs, mode, valid):
        e = self.pool.pop() if self.pool else self.torch.cuda.Event(enable_timing=True)
        e.record()
        prev_mode = None
        if self.cur is not None:
            self.cur["next"] = e
            prev_mode = self.cur["mode"]
            self.pend.append(self.cur)
        # a step counts if it is not a check step, ran the same mode as the step before it (no flip transient),
        # and no non-decode call ran before the next decode step (invalidate)
        self.cur = {"e": e, "bs": bs, "mode": mode, "ok": valid and prev_mode == mode}
        while self.pend and self.pend[0]["next"].query():
            st = self.pend.pop(0)
            if st["ok"]:
                k = (st["mode"], st["bs"])
                r = self.rows.setdefault(k, [])
                r.append(st["e"].elapsed_time(st["next"]) * 1e3)
                if len(r) >= self.every:
                    self._report(k)
            self.pool.append(st["e"])

    def invalidate(self):
        if self.cur is not None:
            self.cur["ok"] = False

    def _report(self, k):
        v = sorted(self.rows.pop(k))
        if not _st.get("rank0"):
            return
        q = lambda f: v[min(len(v) - 1, int(f * len(v)))]
        logger.warning("dtail2 timer mode=%s bs=%d n=%d step_med=%.1f step_p10=%.1f step_p90=%.1f mean=%.1f t=%.3f",
                       k[0], k[1], len(v), statistics.median(v), q(0.1), q(0.9), sum(v) / len(v), time.time())


_T = None


def _stats():
    now = time.time()
    if now - _st["t_log"] < float(_env("D2_LOG_S", "60")):
        return
    _st["t_log"] = now
    if _st.get("rank0"):
        logger.warning("dtail2 stats steps=%d cnt=%s why=%s graphs=%d", _st["n"], dict(sorted(_st["cnt"].items())),
                       dict(sorted(_st["why"].items())), sum(1 for g in _st["graphs"].values() if g != "failed"))


def _fbg_around(original, self, *args, **kwargs):
    global _T
    batch = args[0] if args else kwargs.get("batch")
    prev = getattr(_tls, "d2", None)
    c = None
    try:
        if "rank0" not in _st:
            _st["rank0"] = int(getattr(self, "_target_tp_rank", 0) or 0) == 0
        fm = batch.forward_mode
        dec = fm.is_decode() or fm.is_target_verify()
        if _T is None and _env("D2_TIMER") not in ("", "0"):
            _T = _Timer()
        if dec:
            n = _st["n"]
            _st["n"] = n + 1
            ce = int(_env("D2_CHECK_EVERY", "0") or 0)
            c = {"w": self, "batch": batch, "prep": _mode_on(n, "D2_PREP"), "embg": _mode_on(n, "D2_EMBG"),
                 "post": _mode_on(n, "D2_POST"), "check": ce > 0 and n % ce == ce - 1, "pend_loc": None,
                 "staged": None}
            if _env("D2_POST") not in ("", "0") and "post_inst" not in _st:
                _install_post(self)
            if _T is not None:
                import torch
                if not torch.cuda.is_current_stream_capturing():
                    # D2_AA=alt: a no-op toggle in the mode key (A/A noise floor); check steps and the two after
                    # them (host re-runs ahead after the check's syncs) are not timed
                    near_chk = ce > 0 and (n % ce) in (ce - 1, 0, 1)
                    _T.begin(len(batch.reqs), "p%de%dq%dv%dx%da%d" % (c["prep"], c["embg"], c["post"],
                                                                      _mode_on(n, "DT_VDIRECT"),
                                                                      _env("DT_AUXPRE") not in ("", "0")
                                                                      and _mode_on(n, "DT_AUXPRE2"),
                                                                      _mode_on(n, "D2_AA")),
                             not near_chk)
        elif _T is not None:
            _T.invalidate()
    except Exception as e:
        _log_once("fbgexc", "dtail2: step context failed: %r", e)
        c = None
    _tls.d2 = c
    try:
        return original(self, *args, **kwargs)
    finally:
        _tls.d2 = prev
        if c is not None:
            if c.get("pend_loc") is not None:
                _why("bloc_unused")
            if c.get("staged") is not None:
                _why("stage_unused")
        _stats()


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    W2 = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2."
    HookRegistry.register(W2 + "forward_batch_generation", _fbg_around, HookType.AROUND)
    if _env("D2_PREP") not in ("", "0"):
        HookRegistry.register("sglang.kernels.ops.speculative.dflash._prepare_dflash_draft_block_unchecked",
                              _prep_around, HookType.AROUND)
        HookRegistry.register("sglang.srt.speculative.dflash_draft_ring.DFlashDraftKVRing.block_locs", _bloc_around,
                              HookType.AROUND)
        HookRegistry.register("sglang.srt.speculative.dflash_worker_v2._BoundRuntimeDraftSampler.prepare_step",
                              _stage_around, HookType.AROUND)
    if _env("D2_EMBG") not in ("", "0"):
        HookRegistry.register("sglang.srt.models.muse_spark_omni._NormalizedEmbedding.forward", _emb_around,
                              HookType.AROUND)
    logger.warning("dtail2 plugin v0.4i loaded (md5 %s): hooks registered (D2_PREP=%s D2_EMBG=%s D2_POST=%s alt=%s check=%s timer=%s)",
                   _pkg_md5(), _env("D2_PREP"), _env("D2_EMBG"), _env("D2_POST"), _env("D2_ALT", "64"), _env("D2_CHECK_EVERY"),
                   _env("D2_TIMER"))
