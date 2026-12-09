# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""dtail2 (DTAIL-2, msfp): the TEP8 decode step's eager draft-prep glue.
Composes with dtail1 (both wrap DFlashWorkerV2.forward_batch_generation: allow_hook_overlap).

Levers (every decode / target-verify step):
  prep   one Triton kernel = _prepare_dflash_draft_block (block ids, positions, verify cache locs)
         + DFlashDraftKVRing.block_locs (paged ring, 5 torch / Triton ops) + the draft sampler's
         stage_sampling_params (clamp, top_k <= 1, copy): 9 dependent eager launches -> 1. Integer math and
         the same fp32 clamp constant / NaN rule: Q1.
  post   the verify runner's num_token_non_padded post-fill (localize: sub + clamp, then DtoD) -> one DtoD
         from a per-(global count, padded tokens) device constant computed once by the stock post-fill. Q1 (int).
Hooks:
  AROUND DFlashWorkerV2.forward_batch_generation   step context, the stats log; installs (once) an instance-level
                                                   post_fill wrapper on the target decode runner's
                                                   num_token_non_padded GraphSlot
  AROUND dflash._prepare_dflash_draft_block_unchecked   the fused prep kernel (decode draft block call only)
  AROUND DFlashDraftKVRing.block_locs                    returns the fused kernel's ring locs (same inputs only)
  AROUND _BoundRuntimeDraftSampler.prepare_step          skipped when the fused kernel staged this bs / sampling_info
Counters are logged every LOG_S seconds on TP0 ("dtail2 stats").
"""

from __future__ import annotations

import logging
import os
import threading
import time

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("dtail2")


def _pkg_md5():
    """md5 (8 hex) over the md5 of every file under dtail2_plugin/ (C-sorted), for the load line."""
    import hashlib

    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rel = sorted(
            os.path.relpath(os.path.join(r, f), d)
            for r, dn, fs in os.walk(d)
            if "__pycache__" not in r
            for f in fs
            if not f.endswith((".pyc", ".pyo"))
        )
        rows = "".join(
            "%s  ./dtail2_plugin/%s\n"
            % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
            for f in rel
        )
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]


LOG_S = 60.0  # stats log period (seconds)
_tls = threading.local()
_st = {"n": 0, "t_log": 0.0, "logged": set(), "cnt": {}, "why": {}, "kern": None}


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
    def _d2_prep_kernel(
        bonus_ptr,
        prefix_ptr,
        req_ptr,
        r2t_ptr,
        ids_ptr,
        pos_ptr,
        loc_ptr,
        ring_ptr,
        minpos_ptr,
        tin_ptr,
        topk_ptr,
        tout_ptr,
        greedy_ptr,
        bonus_s,
        prefix_s,
        req_s,
        r2t_row_s,
        ids_row_s,
        pos_row_s,
        loc_row_s,
        tin_s,
        topk_s,
        r2t_width,
        block_size,
        mask_token_id,
        rows_per_req,
        dcp_size,
        sink_add,
        RING: tl.constexpr,
        PAGED: tl.constexpr,
        STAGE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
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
            # test is on the bits (a float select would return NaN as 0x7fffffff, not the input 0x7fc00000)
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
    A bound runtime's sampler is wrapped in _BoundRuntimeDraftSampler, staged by its prepare_step (the max_bs gate,
    then runtime_sampler.stage_sampling_params); the stock _SelectorDraftSampler resolves temperatures / greedy rows
    inside the graph from the sampling-params table (no host staging: nothing to fuse)."""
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
    r2t, ids, pos, loc = (
        kw["req_to_token"],
        kw["block_ids_out"],
        kw["positions_out"],
        kw["cache_loc_out"],
    )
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
    if (
        block != int(w.block_size)
        or tuple(pos.shape) != (bs, block)
        or tuple(loc.shape) != (bs, block)
        or int(ids.shape[0]) != bs
        or prefix.numel() != bs
        or req.numel() != bs
    ):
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
    if (
        getattr(w, "selector", None) is not None
        or getattr(w, "lilicorr", None) is not None
    ):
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
                if not (
                    tin.is_floating_point() and tin.device == dev and topk.device == dev
                ):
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
    kern[(bs,)](
        bonus,
        prefix,
        req,
        r2t,
        ids,
        pos,
        loc,
        L,
        minpos,
        tin,
        topk,
        tout,
        greedy,
        bonus.stride(0),
        prefix.stride(0),
        req.stride(0),
        r2t.stride(0),
        ids.stride(0),
        pos.stride(0),
        loc.stride(0),
        tin_s,
        topk_s,
        int(r2t.shape[1]),
        block,
        int(kw["mask_token_id"]),
        rpr,
        dcp,
        sink_add,
        RING=RING,
        PAGED=PAGED,
        STAGE=STAGE,
        BLOCK_SIZE=BS,
        num_warps=1,
    )
    c["pend_loc"] = (pos.data_ptr(), bs * block, req.data_ptr(), L) if RING else None
    c["staged"] = (bs, si) if STAGE else None
    c["prep_bs"] = bs
    return None


def _prep_around(original, *args, **kwargs):
    c = getattr(_tls, "d2", None)
    if c is None or args:
        return original(*args, **kwargs)
    try:
        why = _prep_fused(c, kwargs)
    except (
        Exception
    ) as e:  # never raise into the worker (it would drop its Triton prepare for good)
        why = "exc"
        _log_once("prepexc", "dtail2: fused prep failed, stock path: %r", e)
    if why is not None:
        _why("prep_" + why)
        c["pend_loc"] = c["staged"] = None
        return original(*args, **kwargs)
    _inc("prep")
    return None


def _bloc_around(original, self, *args, **kwargs):
    c = getattr(_tls, "d2", None)
    p = c.get("pend_loc") if c is not None else None
    if p is not None and len(args) >= 2 and not kwargs:
        req, positions = args[0], args[1]
        if (
            self is c["w"].draft_kv_ring
            and positions.data_ptr() == p[0]
            and positions.numel() == p[1]
            and req.data_ptr() == p[2]
        ):
            c["pend_loc"] = None
            _inc("bloc")
            return p[3]
        _why("bloc_mismatch")
    return original(self, *args, **kwargs)


def _stage_around(original, self, *args, **kwargs):
    """AROUND _BoundRuntimeDraftSampler.prepare_step: skipped when the fused prep kernel already staged this bs /
    sampling_info into this worker's sampler."""
    c = getattr(_tls, "d2", None)
    s = c.get("staged") if c is not None else None
    if (
        s is not None
        and not args
        and kwargs.get("bs") == s[0]
        and kwargs.get("sampling_info") is s[1]
        and self is c["w"]._draft_sampler
    ):
        c["staged"] = None
        _inc("stage_skip")
        return None
    if s is not None:
        _why("stage_mismatch")
    return original(self, *args, **kwargs)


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
        if (
            c is None
            or fb.global_num_token_non_padded is None
            or type(g) is not int
            or torch.cuda.is_current_stream_capturing()
        ):
            return orig(buf, fb, ctx)
        key = (
            g,
            int(ctx.padded_num_tokens),
            buf.data_ptr(),
            tuple(buf.shape),
            buf.dtype,
        )
        k = cache.get(key)
        if k is None:
            k = torch.empty_like(buf)
            orig(k, fb, ctx)  # the stock localization, once per key
            cache[key] = k
            _inc("post_const")
        buf.copy_(k)
        _inc("post")
        return None

    slot.post_fill = pf
    _st["post_inst"] = slot
    _log_once(
        "postok",
        "dtail2: D2_POST post-fill wrapper installed on the target decode runner",
    )


# ----------------------------------------------------------------------------------------------- stats
def _stats():
    now = time.time()
    if now - _st["t_log"] < LOG_S:
        return
    _st["t_log"] = now
    if _st.get("rank0"):
        logger.warning(
            "dtail2 stats steps=%d cnt=%s why=%s",
            _st["n"],
            dict(sorted(_st["cnt"].items())),
            dict(sorted(_st["why"].items())),
        )


def _fbg_around(original, self, *args, **kwargs):
    batch = args[0] if args else kwargs.get("batch")
    prev = getattr(_tls, "d2", None)
    c = None
    try:
        if "rank0" not in _st:
            _st["rank0"] = int(getattr(self, "_target_tp_rank", 0) or 0) == 0
        fm = batch.forward_mode
        if fm.is_decode() or fm.is_target_verify():
            _st["n"] += 1
            c = {"w": self, "batch": batch, "pend_loc": None, "staged": None}
            if "post_inst" not in _st:
                _install_post(self)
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
    HookRegistry.register(
        "sglang.kernels.ops.speculative.dflash._prepare_dflash_draft_block_unchecked",
        _prep_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dflash_draft_ring.DFlashDraftKVRing.block_locs",
        _bloc_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dflash_worker_v2._BoundRuntimeDraftSampler.prepare_step",
        _stage_around,
        HookType.AROUND,
    )
    logger.warning("dtail2 plugin v0.4i loaded (md5 %s): hooks registered", _pkg_md5())
