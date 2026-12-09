"""HOST-2 SGLang general plugin (SGLang 1119 / 6b374a55): B1 host cuts on the DFLASH decode loop. Q1 only: every
lever moves the same device work into a CUDA graph or skips a host re-stage whose device result is unchanged.

Loaded through the ``sglang.srt.plugins`` entry point (dist-info next to this package). Inert unless a switch is set.

H2_DRAFT_GLUE=1
  The FA4 draft runner (DFLASH draft, TARGET_VERIFY, topk 1) declares its replay metadata prep host-free, so
  DecodeCudaGraphRunner's MetadataGlueGraph captures it once per replay key and replays it (base
  ``glue_draft_metadata`` refuses: "the attention backend declares no host-free draft prep"). The prep it captures
  (flashattention_backend._apply_cuda_graph_metadata, target-verify topk<=1 branch) reads only the runner's static
  slots (req_pool_indices, seq_lens), the ring's persistent min_pos and the backend's static metadata buffers, with
  host ints that are constant per backend (seq-len delta, page size, max pages): ring.relative_seq_lens, the
  normal_decode_set_metadata Triton kernel, ring.fill_page_table. Refused (reason logged) for a translating
  runner (copies the per-step plan's table), an SWA draft pool, prefill-aware SWA, local attention, host seq lens,
  a KV shard pool, topk > 1, ragged verify, context parallelism, or fa != 4.
  Pair with SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW=1 (a captured replay skips building the replay ForwardBatch view).
H2_GLUE_CHECK=N
  For the first N captured draft-glue replays per rank, also run the eager prep on the same inputs first and compare
  the metadata it wrote (cache_seqlens_int32, cu_seqlens_k, cu_seqlens_q, page_table rows [:bs]) and the installed
  forward_metadata object with the graph's, bitwise. TP0 logs "host2 glue check" (all ranks log a mismatch).
H2_STAGE_SKIP=1
  _SelectorDraftSampler.stage_sampling_params skips its clamp/compare/copy when called with the same bs and the same
  sampling tensors (identity, data_ptr and version counter of temperatures and top_ks) as the immediately preceding
  call: the static buffers already hold exactly what it would write. Inference tensors (no version counter) and
  sampling_enabled changes always re-stage.

Mode tokens (same-server toggles; read from HOST1_MODE_FILE or H2_MODE_FILE every 2 s, applied between iterations,
per rank; none of them is a collective, so ranks may flip a step apart):
  h2glue=0|1   bypass / use the captured draft glue (eager prep through the replay view when 0; the graph is kept)
  h2skip=0|1   stage-skip off / on (needs H2_STAGE_SKIP=1 at launch to have hooks installed)
  fill=0|1     SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH in os.environ (read on every fill_from call)
  rs=0|1       every DecodeCudaGraphRunner's _restage_skip (= SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS, init-read)
H2_ACCEPT_WATCH=1 (diagnostic for the MINLAT-3 F' crash): after every _accept_block, snapshot commit_lens / accept_len to
  pinned host on the stream (event, no sync); in process_batch_result_decode compare the snapshot with the scheduler's
  result.accept_lens (its own D2H) and range-check it (1..block). Logs "host2 watch" on any anomaly (with the
  mintail agraph TRAIL tail) and every 2000 ok steps on TP0. bad_range = garbage at _accept_block exit (compute);
  bad_late = the scheduler read differs from the stream-ordered snapshot (stale / overwritten / raced read).
  H2_WATCH_KEEP=1 also holds the GPU commit_lens until its result is processed and, on an anomaly only, re-reads it
  from the device (after a device sync): dev == snap means the device tensor stayed right (host-side stale read);
  dev garbage means a live tensor was overwritten on the device; no anomaly with KEEP=1 but anomalies without it
  points at the block being freed / reused before the scheduler's copy ran. Every anomaly logs the device and host
  data_ptrs.
H2_AUXWS_FIX=1 (fix for the F' crash): a FusedKVMaterializeHelper.materialize call made under CUDA-graph capture (the
  DFLASH decode aux graph, a megakernel tail that appends aux) runs on its own workspace, allocated inside the capture
  (graph-private pool) and held for the process lifetime, instead of the helper's shared workspace that a later larger
  eager extend regrows and frees (the captured graph then writes K/V rows into freed memory). Same kernels, same rows,
  same math: Q1. H2_AUXWS_TRACE=1: log captures of the shared workspace, regrows that free captured ranges, and, on
  a watch anomaly, whether the corrupted commit_lens lies in a captured / stale workspace range.
Every H2_EVERY (default 4000) draft replays TP0 logs counters ("host2 counters").
"""
from __future__ import annotations

import logging
import os
import time
import weakref

logger = logging.getLogger("host2_plugin")

_GLUE = os.environ.get("H2_DRAFT_GLUE", "0") not in ("", "0")
_CHECK = int(os.environ.get("H2_GLUE_CHECK", "0"))
_SKIP = os.environ.get("H2_STAGE_SKIP", "0") not in ("", "0")
_EVERY = int(os.environ.get("H2_EVERY", "4000"))
_MODE_FILE = os.environ.get("H2_MODE_FILE") or os.environ.get("HOST1_MODE_FILE")


class _St:
    glue_on = True
    skip_on = True
    runners = weakref.WeakSet()
    draft_runners = weakref.WeakSet()
    mode = None
    mode_t = 0.0
    rank = None
    n = {"glue_replay": 0, "glue_bypass": 0, "glue_other": 0, "check_ok": 0, "check_bad": 0, "stage_skip": 0,
         "stage_run": 0}
    check_left = _CHECK
    last_stage = None


def _rank():
    if _St.rank is None:
        try:
            from sglang.srt.runtime_context import get_parallel
            _St.rank = int(get_parallel().tp_rank)
        except Exception:
            return -1
    return _St.rank


# ----------------------------------------------------------------------------------------- draft glue declaration
def _fa4_draft_glue_refusal(be) -> str:
    try:
        from sglang.srt.runtime_context import get_parallel
        cp = get_parallel().attn_cp_size
    except Exception:
        cp = 1
    try:
        from sglang.srt.speculative.ragged_verify import RaggedVerifyMode, read_ragged_verify_mode
        ragged = read_ragged_verify_mode() is not RaggedVerifyMode.STATIC
    except Exception:
        ragged = None
    rid = getattr(be, "runner_ids", None)
    checks = (
        (getattr(be, "fa_impl_ver", None) != 4, "fa != 4"),
        ((getattr(be, "topk", 0) or 0) > 1, "topk > 1"),
        (rid is None, "no runner ids"),
        (rid is not None and bool(getattr(rid, "is_translating", True)), "a translating runner"),
        (rid is not None and bool(getattr(rid, "reads_are_translated", True)), "translated reads"),
        (bool(getattr(be, "use_sliding_window_kv_pool", True)), "an SWA draft pool"),
        (bool(getattr(be, "is_prefill_aware_swa", True)), "prefill-aware SWA"),
        (getattr(be, "local_attn_builder", None) is not None, "local attention"),
        (bool(getattr(be, "needs_cpu_seq_lens", True)), "host sequence lengths"),
        (getattr(be, "_kv_shard_pool", None) is not None, "a KV shard pool"),
        (bool(getattr(be, "use_mla", False)), "MLA"),
        (ragged is not False, f"ragged verify ({ragged})"),
        (cp != 1, "context parallelism"),
    )
    for bad, why in checks:
        if bad:
            return why
    return ""


def _glue_draft_around(orig, self, *a, **k):
    if not getattr(self, "is_draft_runner", False):
        return orig(self, *a, **k)
    why = _fa4_draft_glue_refusal(self)
    ring = getattr(self, "_draft_kv_ring", None) is not None
    logger.warning("host2 draft glue (tp rank %s): %s (ring=%s fa=%s topk=%s)", _rank(),
                   "captured per replay key" if not why else "refused: " + why, ring,
                   getattr(self, "fa_impl_ver", None), getattr(self, "topk", None))
    return why or ""


# ----------------------------------------------------------------------------------------- runner tracking
def _runner_init_around(orig, self, *a, **k):
    out = orig(self, *a, **k)
    _St.runners.add(self)
    try:
        if getattr(self, "_draft_metadata_glue", False):
            _St.draft_runners.add(self)
    except Exception:
        pass
    return out


def _snap(be, bs):
    md = be.target_verify_metadata[bs]
    out = {"obj": be.forward_metadata}
    for name in ("cache_seqlens_int32", "cu_seqlens_k", "cu_seqlens_q"):
        t = getattr(md, name, None)
        if t is not None:
            out[name] = t.clone()
    pt = getattr(md, "page_table", None)
    if pt is not None:
        out["page_table"] = pt[:bs].clone()
    return out


def _same(x, y):
    import torch
    if x.keys() != y.keys() or x["obj"] is not y["obj"]:
        return False
    return all(torch.equal(x[k], y[k]) for k in x if k != "obj")


def _init_replay_attn_around(orig, self, forward_batch, *a, **k):
    if self not in _St.draft_runners:
        return orig(self, forward_batch, *a, **k)
    glue = self._metadata_glue
    if glue is None:
        _St.n["glue_other"] += 1
        return orig(self, forward_batch, *a, **k)
    if not _St.glue_on:
        # bypass: the runner sees no glue -> eager prep through the replay view; the captured graph is kept
        self._metadata_glue = None
        try:
            return orig(self, forward_batch, *a, **k)
        finally:
            self._metadata_glue = glue
            _St.n["glue_bypass"] += 1
    key = k.get("glue_key")
    if _St.check_left > 0 and key is not None and glue.is_captured(key) and not glue.disabled:
        bs = int(k.get("bs"))
        be = self.attn_backend
        self._metadata_glue = None
        try:
            orig(self, forward_batch, *a, **k)
        finally:
            self._metadata_glue = glue
        ref = _snap(be, bs)
        out = orig(self, forward_batch, *a, **k)
        got = _snap(be, bs)
        ok = _same(ref, got)
        _St.check_left -= 1
        _St.n["check_ok" if ok else "check_bad"] += 1
        if not ok or (_rank() == 0 and _St.check_left == 0):
            logger.warning("host2 glue check (tp rank %s): %s ok=%s", _rank(), _St.n, ok)
        return out
    out = orig(self, forward_batch, *a, **k)
    _St.n["glue_replay"] += 1
    if _rank() == 0 and _St.n["glue_replay"] % _EVERY == 0:
        logger.warning("host2 counters: %s glue replays=%d eager=%d disabled=%s", _St.n, glue.replays, glue.eager,
                       glue.disabled)
    return out


# ----------------------------------------------------------------------------------------- stage skip
def _sig(t):
    if t is None:
        return None
    if t.is_inference():
        raise RuntimeError("inference tensor")
    return (id(t), t.data_ptr(), t._version, tuple(t.shape), t.dtype)


def _stage_around(orig, self, *a, **k):
    if not _St.skip_on or a:
        _St.last_stage = None
        return orig(self, *a, **k)
    bs, si = k.get("bs"), k.get("sampling_info")
    try:
        sig = (id(self), int(bs), bool(self.sampling_enabled), id(si),
               None if si is None else _sig(getattr(si, "temperatures", None)),
               None if si is None else _sig(getattr(si, "top_ks", None)))
    except Exception:
        sig = None
    if sig is not None and sig == _St.last_stage:
        _St.n["stage_skip"] += 1
        return None
    out = orig(self, *a, **k)
    # the signature is taken before the call; staging does not write the sampling tensors
    _St.last_stage = sig
    _St.n["stage_run"] += 1
    return out



# ----------------------------------------------------------------------------------------- accept watch
_WATCH = os.environ.get("H2_ACCEPT_WATCH", "0") not in ("", "0")
_KEEP = os.environ.get("H2_WATCH_KEEP", "0") not in ("", "0")
_WN = {"ok": 0, "bad_range": 0, "bad_late": 0, "none": 0}


def _accept_watch_around(orig, self, *a, **k):
    out = orig(self, *a, **k)
    try:
        import torch
        if hasattr(out, "accept_lens"):  # p1207: _accept_block returns a BlockAccept (verify_accept.py)
            accept_len, commit_lens = out.num_correct_drafts, out.accept_lens
        else:  # 1119: (accept_len, commit_lens, bonus, out_tokens, new_seq_lens, cap_trim_lens)
            accept_len, commit_lens = out[0], out[1]
        bs = int(commit_lens.shape[0])
        host = torch.empty((2, bs), dtype=torch.int64, pin_memory=True)
        host[0].copy_(commit_lens.to(torch.int64), non_blocking=True)
        host[1].copy_(accept_len.to(torch.int64), non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        trail = None
        try:
            from sgl_nvidia_mega.muse_spark.msfp.mintail.mintail_plugin import agraph as _ag
            trail = _ag.TRAIL[-1] if _ag.TRAIL else None
        except Exception:
            pass
        self._h2_snap = (ev, host, trail, int(getattr(self, "block_size", 0)), int(commit_lens.data_ptr()),
                         commit_lens if _KEEP else None, int(commit_lens.storage_offset()))
    except Exception as e:  # never break the step
        self._h2_snap = None
        logger.warning("host2 watch snapshot failed: %r", e)
    return out


def _fbg_watch_around(orig, self, batch, *a, **k):
    self._h2_snap = None
    out = orig(self, batch, *a, **k)
    snap = getattr(self, "_h2_snap", None)
    if snap is not None:
        try:
            out._h2_watch = snap
        except Exception:
            pass
    self._h2_snap = None
    return out


def _proc_watch_around(orig, self, batch, result, *a, **k):
    snap = getattr(result, "_h2_watch", None)
    if snap is None:
        _WN["none"] += 1
        return orig(self, batch, result, *a, **k)
    ev, host, trail, block, dptr, keep, doff = snap
    ev.synchronize()
    cd = getattr(result, "copy_done", None)
    if cd is not None:
        cd.synchronize()
    mine = host[0].tolist()
    try:
        got = [int(x) for x in result.accept_lens.tolist()]
    except Exception:
        got = None
    bad_range = any(v < 1 or (block and v > block) for v in mine)
    bad_late = got is not None and got != mine
    if bad_range:
        _WN["bad_range"] += 1
    if bad_late:
        _WN["bad_late"] += 1
    if not bad_range and not bad_late:
        _WN["ok"] += 1
    if bad_range or bad_late or (_rank() == 0 and _WN["ok"] % 2000 == 0):
        extra = ""
        if bad_range or bad_late:
            dev = None
            if keep is not None:
                try:
                    import torch
                    torch.cuda.synchronize()
                    dev = [int(x) for x in keep.tolist()][:8]
                except Exception as e:  # noqa: BLE001
                    dev = repr(e)[:120]
            try:
                hp = result.accept_lens.data_ptr()
                pinned = bool(result.accept_lens.is_pinned())
            except Exception:
                hp, pinned = None, None
            extra = (f" dev_reread={dev} dptr={dptr:#x} doff={doff} host_ptr={hp if hp is None else hex(hp)} "
                     f"pinned={pinned} keep={_KEEP} reqs={[(r.rid[:8], r.spec_verify_ct) for r in batch.reqs][:4]}"
                     f" auxws={_ws_where(dptr)} auxws_n={ {k2: v for k2, v in _WS.items() if not isinstance(v, list)} }")
        logger.warning("host2 watch (tp rank %s): %s snap commit=%s accept=%s result=%s trail=%s%s", _rank(), _WN,
                       mine[:8], host[1].tolist()[:8], None if got is None else got[:8], trail, extra)
    return orig(self, batch, result, *a, **k)

# ----------------------------------------------------------------------------------------- aux workspace (F' root cause)
# FusedKVMaterializeHelper keeps one process-lifetime workspace (_proj/_k/_v_workspace) and regrows it (doubling) on
# an eager call with more rows. The DFLASH decode aux CUDA graph (captured lazily, rows = bs * block) captures
# materialize() with the workspace of that moment; the next larger extend regrows it and frees the captured blocks,
# and every later aux replay keeps writing projected / normed / roped K,V rows (bf16, rank-dependent: 1 KV head per
# rank) into freed memory, i.e. into whatever the allocator hands out there next (F': the commit_lens tensor).
_WSFIX = os.environ.get("H2_AUXWS_FIX", "0") not in ("", "0")
_WSTRACE = os.environ.get("H2_AUXWS_TRACE", "0") not in ("", "0")
_WS = {"captured": [], "stale": [], "regrow": 0, "regrow_after_capture": 0, "private": 0}


def _ws_ranges(h):
    out = []
    for name in ("_proj_workspace", "_k_workspace", "_v_workspace"):
        t = getattr(h, name, None)
        if t is not None:
            out.append((name, int(t.data_ptr()), int(t.data_ptr()) + t.numel() * t.element_size()))
    return out


def _ws_where(ptr):
    for kind in ("captured", "stale"):
        for (name, lo, hi, cap) in _WS[kind]:
            if lo <= ptr < hi:
                return f"{kind}:{name}+{ptr - lo:#x}(cap {cap})"
    return "none"


def _ensure_ws_around(orig, self, total_ctx, dtype, *a, **k):
    before = _ws_ranges(self)
    cap0 = int(getattr(self, "_workspace_capacity", 0))
    out = orig(self, total_ctx, dtype, *a, **k)
    after = _ws_ranges(self)
    if before and before != after:
        _WS["regrow"] += 1
        cap_ranges = {(n, lo, hi) for (n, lo, hi, _c) in _WS["captured"]}
        hit = [r for r in before if r in cap_ranges]
        if hit:
            _WS["regrow_after_capture"] += 1
            _WS["stale"].extend((n, lo, hi, cap0) for (n, lo, hi) in hit)
        logger.warning("host2 auxws regrow (tp rank %s): cap %d -> %d rows=%d capturing=%s freed_captured=%s fix=%s %s",
                       _rank(), cap0, int(self._workspace_capacity), int(total_ctx), _capturing(),
                       [(n, hex(lo), hi - lo) for (n, lo, hi) in hit], _WSFIX,
                       {k2: v for k2, v in _WS.items() if not isinstance(v, list)})
    return out


def _capturing():
    try:
        import torch
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _materialize_around(orig, self, *a, **k):
    if not _capturing():
        return orig(self, *a, **k)
    if not _WSFIX:
        # unfixed: the graph captures the shared workspace; remember its ranges (a later regrow frees them)
        out = orig(self, *a, **k)
        cap = int(getattr(self, "_workspace_capacity", 0))
        _WS["captured"].extend((n, lo, hi, cap) for (n, lo, hi) in _ws_ranges(self))
        logger.warning("host2 auxws (tp rank %s): graph captured the SHARED workspace cap=%d %s", _rank(), cap,
                       [(n, hex(lo), hi - lo) for (n, lo, hi) in _ws_ranges(self)])
        return out
    # fixed: the captured call gets its own workspace, allocated inside the capture (the graph's private pool) and
    # held for the process lifetime; the eager path keeps (and may regrow) the shared one. Same kernels, same rows.
    names = ("_proj_workspace", "_k_workspace", "_v_workspace", "_workspace_capacity", "_workspace_dtype")
    saved = tuple(getattr(self, n, None) for n in names)
    self._proj_workspace = self._k_workspace = self._v_workspace = None
    self._workspace_capacity, self._workspace_dtype = 0, None
    try:
        out = orig(self, *a, **k)
        own = (self._proj_workspace, self._k_workspace, self._v_workspace)
        if not hasattr(self, "_h2_graph_ws"):
            self._h2_graph_ws = []
        self._h2_graph_ws.append(own)
        _WS["private"] += 1
        logger.warning("host2 auxws fix (tp rank %s): captured materialize on a graph-private workspace rows=%d %s",
                       _rank(), int(self._workspace_capacity), [(n, hex(lo), hi - lo) for (n, lo, hi) in
                                                                _ws_ranges(self)])
        return out
    finally:
        for n, v in zip(names, saved):
            setattr(self, n, v)


# ----------------------------------------------------------------------------------------- mode file
def _apply(line):
    for tok in line.split():
        key, _, val = tok.partition("=")
        on = val not in ("", "0")
        if key == "h2glue":
            _St.glue_on = on
        elif key == "h2skip":
            _St.skip_on = on
            _St.last_stage = None
        elif key == "fill":
            os.environ["SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"] = "1" if on else "0"
        elif key == "rs":
            for r in list(_St.runners):
                r._restage_skip = on
                r._staged_inputs = None
    logger.warning("host2 mode applied (tp rank %s): %s -> glue=%s skip=%s fill=%s rs=%s runners=%d draft_glued=%d",
                   _rank(), line, _St.glue_on, _St.skip_on, os.environ.get("SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"),
                   sorted({bool(r._restage_skip) for r in list(_St.runners)}), len(_St.runners),
                   len(_St.draft_runners))


def _iter_around(orig, self, *a, **k):
    now = time.monotonic()
    if _MODE_FILE and now - _St.mode_t >= 2.0:
        _St.mode_t = now
        try:
            line = open(_MODE_FILE).readline().strip()
        except OSError:
            line = ""
        if line and line != _St.mode:
            _St.mode = line
            _apply(line)
    return orig(self, *a, **k)


def _module_source(name):
    """p1207: the text of a module's source file without importing it ("" if unavailable)."""
    import importlib.util
    try:
        spec = importlib.util.find_spec(name)
        with open(spec.origin) as f:
            return f.read()
    except Exception:  # noqa: BLE001
        return ""


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    R, A = HookRegistry.register, HookType.AROUND
    DR = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner."
    R(DR + "__init__", _runner_init_around, A)
    R("sglang.srt.managers.scheduler.Scheduler.increment_scheduler_iterations", _iter_around, A)
    if _GLUE:
        R("sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend.glue_draft_metadata",
          _glue_draft_around, A)
        R(DR + "_init_replay_attn_metadata", _init_replay_attn_around, A)
    if _SKIP:
        # p1207: SGLang 1207 deleted _SelectorDraftSampler.stage_sampling_params: the selector draft graph now
        # resolves temperatures / greedy_mask in-graph from the slot-indexed SamplingParamsTable
        # (resolve_greedy_rows_by_slot), and prepare_step only sets a ForceGreedy flag. The host re-stage this lever
        # skipped no longer exists (no new hook point), so it yields there; still hooked on a build that has it.
        src = _module_source("sglang.srt.speculative.dflash_worker_v2")
        if "    def stage_sampling_params(" in src.split("class _SelectorDraftSampler", 1)[-1].split("\nclass ", 1)[0]:
            R("sglang.srt.speculative.dflash_worker_v2._SelectorDraftSampler.stage_sampling_params", _stage_around, A)
        else:
            logger.warning("host2 stage_skip: yields (1207 _SelectorDraftSampler stages no sampling params on the "
                           "host: in-graph resolve_greedy_rows_by_slot)")
    if _WATCH:
        W2 = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2."
        R(W2 + "_accept_block", _accept_watch_around, A)
        R(W2 + "forward_batch_generation", _fbg_watch_around, A)
        R("sglang.srt.managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor."
          "process_batch_result_decode", _proc_watch_around, A)
    if _WSFIX or _WSTRACE:
        FK = "sglang.kernels.ops.speculative.fused_kv_materialize.FusedKVMaterializeHelper."
        R(FK + "materialize", _materialize_around, A)
        R(FK + "_ensure_workspace", _ensure_ws_around, A)
    logger.warning("host2 plugin loaded: watch=%s auxws_fix=%s auxws_trace=%s", _WATCH, _WSFIX, _WSTRACE)
    logger.warning("host2 p1207: port for SGLang 1207 (stage_skip yields without stage_sampling_params; watch reads "
                   "BlockAccept)")
    logger.warning("host2 plugin loaded: draft_glue=%s check=%d stage_skip=%s skip_glued_view=%s mode_file=%s",
                   _GLUE, _CHECK, _SKIP, os.environ.get("SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW"), _MODE_FILE)
