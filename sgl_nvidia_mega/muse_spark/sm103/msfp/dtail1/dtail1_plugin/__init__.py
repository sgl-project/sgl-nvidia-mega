# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""dtail1 (DTAIL-1, msfp): the TEP8 decode step's DFlash verify tail and the verify -> draft glue.

Verify tail (every TP rank, per verify step), instead of the fp32 logits all-gather + full-vocab top-k + dense [M, V]
target probs + dense q scatter + 4096-tile chain sampler:
  local softcap + top-64 + argmax partials on the rank's shard -> small push all-gather -> exact merge (Q1)
  -> stock /T + softmax on [M, 64] (bitwise p) -> the stock two torch.rand draws -> one sparse chain kernel
     (accept_len Q1; bonus Q2: residual mass summed in a different order),
  all captured in ONE CUDA graph per shape (the fused tail graph), plus the commit (dflash_utils.block_accept_tokens's
  torch ops, bitwise) and one copy-out. Small M (M < flashinfer FilteredTopK rows: B1-6 at block 8) uses vts.py's
  multi-CTA merge order; large M (16 <= M <= ``_max_rows_l()`` and S > 16384) uses vtl.py's FilteredTopK merge order.
  When the verify forward replayed a CUDA graph (rank-uniform), the fused graph is captured on the verify graph's own
  logits shard, keyed on its pointer (at most 4 pointers per bs), instead of a staged copy.
  target_predict for simulated acceptance = the merged argmax (== stock sampling_argmax, Q1); the real sampler always
  runs and draws the stock coins.
Draft projection: draft_model.project_target_hidden (fc + column AR + hidden_norm) starts on a side stream right after
  the verify forward (same call, same inputs: bitwise). With AP3 (``_ap3``) the fc + zeros + column copy run on a
  green-context stream of AP3_SMS SMs and the side-stream custom AR + hidden_norm is issued after the fused tail graph's
  exchange (every rank: tail AG -> side AR -> draft embedding AR, never two at once); the aux graph (not the main
  stream) waits on it, and the main stream waits on it before its next custom AR (the draft block embedding entry, or
  any non-decode step's entry).

Slot ``dtail1`` (``msfp.slot_on``): every hook registers on GB300 and passes through unless the slot runs (its rule:
``runtime/slots.py``).

Hooks:
  AROUND DFlashWorkerV2.forward_batch_generation   step context and (once per worker) a per-instance override of
                                                   _selector_sampling_accept (msfp.instance_hooks, HookRegistry),
                                                   outside the class-level hooks on that method
  AROUND LogitsProcessor.finish_deferred_gather    eligible -> returns the shard (the tail runs at the accept)
  AROUND dflash_utils.apply_dflash_simulated_acceptance   on that shard: target_predict = merged argmax
  AROUND dflash_utils.block_accept_tokens          the commit already computed inside the fused graph
  AROUND TpModelWorker.forward_batch_generation    verify: launch the side projection
  AROUND DFlashWorkerV2._append_target_hidden_decode   take the side projection
  AROUND _NormalizedEmbedding.forward              AP3: the main stream waits on the side projection first
  per call DFlashDraftModel.project_target_hidden  the side projection's result (msfp.instance_hooks, one call)
Eligible step (else stock, counted): sampling batch, no grammar / logprobs, unadjusted logits, need_top_k and not
top_p, not seeded, draft_input.max_top_k == 64 (host int), selector draft, fp32 2D contiguous shard, W * S == V,
M % block == 0, the small- or large-M shape above, no FLASHINFER_TOPK_ALGO / SGLANG_SANITIZE_NAN_LOGITS, the TP group's
push all-gather serving the tail's gather (``GroupCoordinator.uses_push_all_gather``). A ragged (cutoff_verify_lens) or otherwise unexpected accept call after an engaged gather runs the
stock gather then (collective; rank-uniform conditions) and the stock accept (counted as "late_fallback").
SGLANG_OPT_DFLASH_SPARSE_VERIFY must stay off: the sparse verify accepts on the shard without finish_deferred_gather /
_selector_sampling_accept, so this plugin would never engage.

Settings (code values from the setup, ``msfp.facts()``):
  large-M row cap  ``_max_rows_l``: the widest verify step the decode graphs capture, at most MAX_ROWS_L (512 = 64
                   requests at block 8)
  AP3              ``_ap3``: on where the decode graphs capture verify steps wider than AP3_MIN_ROWS rows
Counters are logged every LOG_S seconds ("dtail1 stats" on TP0, "dtail1 d7 stats" per rank with AP3).
"""

from __future__ import annotations

import logging
import os
import threading
import time

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/memory/small_copy.py": ("try_small_copy",),
    "kernels/ops/sampling/topk.py": ("radix_topk",),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/distributed/parallel_state.py": ("uses_push_all_gather",),
    "srt/runtime_context.py": ("get_parallel",),
    "srt/speculative/dflash_utils.py": (
        "_DFLASH_CHAIN_VERIFY_BUFFERS",
        "_get_or_create_chain_verify_buffers",
    ),
    "srt/speculative/spec_tp_sync.py": ("SpecTpSyncSite",),
    "srt/speculative/spec_utils.py": ("draft_tp_context",),
}


logger = logging.getLogger("dtail1")

RELEASE = "v0.7-lmh2-d15a"
LOG_S = 60.0  # stats log period (seconds)
AP3_SMS = 64  # SMs of the AP3 green context
MAX_ROWS_L = 512  # the large-M path's row cap (B64 at block 8; its merge buffers are sized for it)
# AP3 (the draft fc on a green context during the verify tail): where the decode graphs capture verify
# steps wider than this (more than 4 requests at block 8). The fc then reads more target hidden rows than the tail
# hides on the plain side stream; at 4 requests and fewer the dev recipes run without it. A shape bound, not measured
# per width.
AP3_MIN_ROWS = 32
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("dtail1")


def _max_rows_l() -> int:
    if "max_rows_l" not in _st:
        from sgl_nvidia_mega.muse_spark.sm103 import msfp

        rows = msfp.facts().max_verify_rows
        _st["max_rows_l"] = MAX_ROWS_L if rows is None else min(MAX_ROWS_L, rows)
    return _st["max_rows_l"]


def _ap3() -> bool:
    if "ap3" not in _D7:
        from sgl_nvidia_mega.muse_spark.sm103 import msfp

        rows = msfp.facts().max_verify_rows
        _D7["ap3"] = rows is not None and rows > AP3_MIN_ROWS
    return _D7["ap3"]


def _pkg_md5():
    """md5 (8 hex) over the md5 of every dtail1_plugin/*.py (C-sorted), for the load line."""
    import hashlib

    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rows = "".join(
            "%s  ./dtail1_plugin/%s\n"
            % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
            for f in sorted(os.listdir(d))
            if f.endswith(".py")
        )
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]


# ---- sampling-info predicates
def _si_all_greedy(si):
    return bool(si.facts.all_greedy)


def _si_unadjusted(si):
    """No stage edits the logits (grammar / watermark / penalties / logit_bias / custom processor / sanitize) and no
    sampling-mask rows."""
    return not si.facts.edits_logits and si.sampling_mask_batch_indices is None


def _si_need_top_k(si):
    return bool(si.facts.need_top_k)


def _si_need_top_p(si):
    return bool(si.facts.need_top_p)


def _si_seeded(si):
    return si.sampling_seeds is not None


_tls = threading.local()
_st = {
    "bufs": {},
    "shard": None,
    "res": None,
    "full": None,
    "n_steps": 0,
    "n_on": 0,
    "n_stock": 0,
    "why": {},
    "t_log": 0.0,
    "logged": set(),
    "graphs": {},
    "late": 0,
    "inst": set(),  # the workers whose selector accept is overridden
}


def _env_on(name, default="0"):
    return os.environ.get(name, default).strip() not in ("", "0", "false", "False")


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


# ----------------------------------------------------------------------------------------------- eligibility
def _count(ok, why=None):
    if ok:
        _st["n_on"] += 1
    else:
        _st["n_stock"] += 1
        _st["why"][why] = _st["why"].get(why, 0) + 1
    now = time.time()
    if now - _st["t_log"] >= LOG_S:
        _st["t_log"] = now
        if _rank0():
            flag = (
                sum(int(b.flag.item()) for b in _st["bufs"].values())
                if _st["bufs"]
                else 0
            )
            logger.warning(
                "dtail1 stats steps=%d on=%d stock=%d late_fallback=%d why=%s graphs=%s pad_picks=%d "
                "auxpre=%d ap_unused=%d commit=%d vdirect=%d glue_chk ap=%d/%d",
                _st["n_steps"],
                _st["n_on"],
                _st["n_stock"],
                _st["late"],
                dict(sorted(_st["why"].items())),
                sorted(str(k)[:40] for k in _st["graphs"]),
                flag,
                _st.get("n_ap", 0),
                _st.get("ap_unused", 0),
                _st.get("n_commit", 0),
                _st.get("n_vd", 0),
                _st.get("ap_bad", 0),
                _st.get("ap_chk", 0),
            )


def _eligible(lp, logits):
    import torch

    ctx = getattr(_tls, "ctx", None)
    if ctx is None:
        return False, "no_ctx", 0
    worker, batch, di0, dec = ctx
    if not dec:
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
        return (
            False,
            f"max_top_k={ksel if isinstance(ksel, int) and ksel < (1 << 20) else 'ALL'}",
            0,
        )
    u = getattr(di, "uniform_top_k_value", None)
    if u is not None and not isinstance(u, int):
        return False, "utk", 0
    if (
        logits.dtype != torch.float32
        or logits.dim() != 2
        or not logits.is_contiguous()
        or not logits.is_cuda
    ):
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
    if large:
        # vtail-L: the local radix_topk on the padded shard must run FilteredTopK too (max_len > 16384, M >= 16)
        if S <= 16384 or M > _max_rows_l() or M < 16:
            return False, "large_shape", 0
    elif multicta_chunk(V) % S:
        return False, "chunk", 0
    if os.environ.get("FLASHINFER_TOPK_ALGO") or _env_on("SGLANG_SANITIZE_NAN_LOGITS"):
        return False, "env", 0
    # the fused tail graph's exchange (a collective inside a CUDA graph) must run on the TP group's push all-gather;
    # its buffers are the ones _fused captures with (same shape on every rank: the decision is rank-uniform)
    gath_in, gath_out = _bufs_for(logits, group.rank_in_group, W, V, large).views(M)[
        3:5
    ]
    if not group.uses_push_all_gather(gath_out, gath_in):
        return False, "no_push_ag", 0
    _st["large"] = large
    return True, None, ksel


def _bufs_for(logits, rank, world, V, large=False):
    """Small M: multi-CTA chunk C, pad ((r*S) % C) % 1024 (vts). Large M: C = V, pad (r*S) % 1024 (vtail-L)."""
    from .vts import VtsBuffers, multicta_chunk

    key = (logits.device.index, rank, world, logits.shape[1], large)
    b = _st["bufs"].get(key)
    if b is None:
        b = VtsBuffers(
            logits.device,
            logits.shape[1],
            rank,
            world,
            _max_rows_l() if large else 48,
            V if large else multicta_chunk(V),
        )
        _st["bufs"][key] = b
        _log_once(
            ("bufs", key),
            "dtail1: %s buffers rank %d/%d S %d C %d off %d",
            "vtl" if large else "vts",
            rank,
            world,
            logits.shape[1],
            b.C,
            b.off,
        )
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
        self.g, self.outs, self.static, self.calls, self.failed = (
            None,
            None,
            None,
            0,
            False,
        )


def _capture(fn, dev):
    """Warm fn on the capture stream, restore the RNG state, then capture it (the coins are drawn inside)."""
    import torch

    if _st.get("stream") is None:
        _st["stream"] = torch.cuda.Stream(device=dev)
        _st["pool"] = torch.cuda.graph_pool_handle()
    s = _st["stream"]
    main = torch.cuda.current_stream(dev)
    s.wait_stream(main)
    state = torch.cuda.get_rng_state(dev)
    with torch.cuda.stream(s):
        fn()  # warm on the capture stream (per-stream scratch)
    s.synchronize()
    torch.cuda.set_rng_state(state, dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(
        g, pool=_st["pool"], stream=s, capture_error_mode="thread_local"
    ):
        outs = fn()
    main.wait_stream(s)
    return g, outs


def _copy(dsts, srcs):
    from sglang.kernels.ops.memory.small_copy import try_small_copy

    if not try_small_copy(dsts, srcs):
        for d, s in zip(dsts, srcs):
            d.copy_(s)


# ----------------------------------------------------------------------------------------------- hooks
def _ssa_override(worker):
    """``worker``'s override of DFlashWorkerV2._selector_sampling_accept (``nxt``: the class's hooked method)."""

    def override(nxt, *args, **kw):
        if args:
            return nxt(*args, **kw)
        return _ssa(nxt, worker, **kw)

    return override


def _fbg_around(original, self, *args, **kwargs):
    if not _on():
        return original(self, *args, **kwargs)
    batch = args[0] if args else kwargs.get("batch")
    prev = getattr(_tls, "ctx", None)
    if (
        _st.get("ao_ev") is not None
    ):  # AP3: a non-decode step's collectives must follow the side projection's AR
        fm0 = getattr(batch, "forward_mode", None) if batch is not None else None
        if fm0 is None or not (fm0.is_decode() or fm0.is_target_verify()):
            _ao_wait("fbg")
    dec = False
    if batch is not None:
        try:
            fm = batch.forward_mode
            if fm.is_decode() or fm.is_target_verify():
                _st["n_steps"] += 1
                dec = True
        except Exception:
            pass
    if id(self) not in _st["inst"]:
        from sgl_nvidia_mega.muse_spark.sm103.msfp import instance_hooks

        instance_hooks.push(
            instance_hooks.DFLASH_SELECTOR_ACCEPT, self, _ssa_override(self)
        )
        _st["inst"].add(id(self))
        _log_once(
            "inst",
            "dtail1: instance override of _selector_sampling_accept installed (outer: %s)",
            "instance_hooks",
        )
    _tls.ctx = (
        self,
        batch,
        getattr(batch, "spec_info", None) if batch is not None else None,
        dec,
    )
    try:
        return original(self, *args, **kwargs)
    finally:
        _tls.ctx = prev
        _ap3_split_drop()
        ap = _st.get("auxpre")
        if (
            ap is not None
        ):  # not consumed (tail_done / other append path): order later collectives after it
            import torch

            torch.cuda.current_stream(ap[2].device).wait_event(ap[3])
            _st["auxpre"] = None
            _st["ap_unused"] = _st.get("ap_unused", 0) + 1
        _st["commit"] = None
        _st["vgraph"] = None
        _st["shard"] = None
        _st["res"] = None
        _st["full"] = None
        _st["meta"] = None


def _fdg_around(original, self, logits):
    if not _on():
        return original(self, logits)
    ok, why, ksel = _eligible(self, logits)
    if why != "mode_off":
        _count(ok, why)
    if not ok:
        return original(self, logits)
    _st["shard"] = logits
    _st["lp"] = (original, self)
    _st["res"] = None  # the tail runs inside the fused graph at the accept call (_ssa)
    _st["meta"] = (ksel, int(self.vocab_size))
    return logits


def _simacc_around(original, *args, **kwargs):
    nl = kwargs.get("next_token_logits")
    if nl is not None and nl is _st["shard"] and not args:
        if _st["res"] is not None:
            if kwargs.get("target_predict") is None:
                bs, block = kwargs["candidates"].shape
                kwargs["target_predict"] = _st["res"][2].view(bs, block)
        else:  # accept not engaged (late fallback): the stock gathered logits
            if _st["full"] is None:
                orig_fdg, lp = _st["lp"]
                _st["full"] = orig_fdg(lp, nl)
            kwargs["next_token_logits"] = _st["full"]
    return original(*args, **kwargs)


def _post_region(cand, cid, q, temps, topks, vals, ids, V, utk, chain, bonus, gamma):
    from .vts import sparse_accept, target_probs_sparse

    NS = cand.shape[1]
    probs = target_probs_sparse(vals, temps, topks, NS, V, vals.shape[1], utk)
    atn, bo = sparse_accept(cand, cid, q, probs, ids, V, chain, bonus, gamma)
    return atn, bo


def _ssa(nxt, worker, **kw):
    """The selector accept of an engaged step: the fused tail graph (``nxt``: the stock accept)."""
    nl = kw.get("next_token_logits")
    if nl is None or nl is not _st["shard"] or _st.get("meta") is None:
        return nxt(**kw)
    cand, cid, q = kw["candidates"], kw["candidate_ids"], kw["q_rows"]
    si, di = kw["sampling_info"], kw["draft_input"]
    if (
        kw.get("cutoff_verify_lens") is not None
        or cid.dim() != 3
        or cid.shape[-1] & (cid.shape[-1] - 1)
    ):
        # late fallback: the stock gather (collective, rank-uniform) + the stock accept
        _st["late"] += 1
        orig_fdg, lp = _st["lp"]
        full = _st["full"] if _st["full"] is not None else orig_fdg(lp, nl)
        _st["full"] = full
        kw["next_token_logits"] = full
        return nxt(**kw)
    return _fused(worker, cand, cid, q, si, di)


def _fused(worker, cand, cid, q, si, di):
    """ONE graph per shape = local stage (softcap / top-k / argmax) + push all-gather + merge + the post region (probs,
    the two stock coin draws, sparse chain) + the commit. Host per step: stage the shard (one D2D copy, none on the
    verify graph's own shard) and the small inputs (one small_copy), replay, copy out bonus + cap (+ the commit) (one
    small_copy). Collective inside: calls / capture are rank-uniform (same step count and shapes on every TP rank)."""
    import sglang.srt.speculative.dflash_utils as du
    import torch
    from sglang.kernels.ops.sampling.topk import radix_topk
    from sglang.srt.runtime_context import get_parallel

    from .vts import local_stage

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

    # _accept_block may overwrite accept_len / bonus in place (rank-0 broadcast) between this accept and the commit:
    # precompute the commit only when neither broadcast can run
    commit = True
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    tps = getattr(worker, "_tp_sync", None)
    if getattr(worker, "_megakernel_bcast", None) is not None:
        commit = False
        _st["why"]["cm_mk_bcast"] = _st["why"].get("cm_mk_bcast", 0) + 1
    elif tps is None or tps.enabled(SpecTpSyncSite.DFLASH_SELECTOR):
        commit = False
        _st["why"]["cm_tp_sync"] = _st["why"].get("cm_tp_sync", 0) + 1
    elif bool(getattr(worker, "_use_triton_accept_bonus", False)):
        # this worker commits with dflash_commit_block (one Triton launch into its own rotating buffers, + new_seq_lens),
        # not block_accept_tokens -> nothing to fold
        commit = False
        _st["why"]["cm_triton"] = _st["why"].get("cm_triton", 0) + 1

    def run(x, cand_, cid_, q_, temps_, topks_, bonus_, chain_):
        pay = local_stage(x, softcap, bufs, radix_topk)
        gath = bufs.views(M)[4]
        group.all_gather_into_tensor(gath, pay)
        vals, ids, am = _merge(gath, M, W, ksel, bufs, large)
        atn, bo = _post_region(
            cand_, cid_, q_, temps_, topks_, vals, ids, V, utk, chain_, bonus_, gamma
        )
        if not commit:
            return vals, ids, am, atn, bo
        # dflash_utils.block_accept_tokens on the same tensors (the stock torch ops, bitwise)
        acc = atn.to(torch.int32)
        ot = torch.empty_like(cand_, dtype=torch.int64)
        ot[:, :-1].copy_(cand_[:, 1:])
        ot[:, -1].fill_(0)
        ot.scatter_(1, acc.to(torch.int64)[:, None], bo.to(torch.int64)[:, None])
        cl = acc.to(torch.int32) + 1
        return vals, ids, am, atn, bo, ot, cl

    have = cached is not None and int(cached["cap_bs"]) >= bs
    # capture on the verify graph's own shard (pointer-stable per bs) instead of a staged copy when the verify forward
    # replayed a graph; keyed on the pointer (a recapture moves it), at most 4 pointers per bs, else staged
    vd = 0
    if _st.get("vgraph") is True:
        ptrs = _st.setdefault("vd_ptrs", {}).setdefault(bs, set())
        if shard.data_ptr() in ptrs or len(ptrs) < 4:
            ptrs.add(shard.data_ptr())
            vd = shard.data_ptr()
        else:
            _st["why"]["vd_ptr_cap"] = _st["why"].get("vd_ptr_cap", 0) + 1
    key = (
        "F",
        vd,
        large,
        commit,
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
        ksel,
        utk,
        cached["accept_token_num"].data_ptr() if have else 0,
    )
    ent = _st["graphs"].get(key)
    if ent is None:
        ent = _st["graphs"][key] = _Graph()
    ent.calls += 1
    if not have or (ent.g is None and (ent.failed or ent.calls <= 2)):
        if not have:
            ch = du._get_or_create_chain_verify_buffers(
                bs=bs, draft_token_num=block, device=dev
            )
            chain = (ch[0][:bs], ch[3], ch[4][:bs], ch[5][:bs])
        else:
            chain = (
                cached["retrieve_index"][:bs],
                cached["predicts"],
                cached["accept_index"][:bs],
                cached["accept_token_num"][:bs],
            )
        bonus = torch.empty(bs, dtype=torch.int64, device=dev)
        vals, ids, am, atn, bo = run(
            shard, cand, cid, q, si.temperatures, si.top_ks, bonus, chain
        )[:5]
        out = (atn, bo, torch.zeros_like(atn))
    else:
        chain = (
            cached["retrieve_index"][:bs],
            cached["predicts"],
            cached["accept_index"][:bs],
            cached["accept_token_num"][:bs],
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
                "zero": torch.zeros_like(chain[3]),
            }
            ent.static = st
            st["dsts"] = [
                st["cand"],
                st["cid"].view(-1, cid.shape[-1]),
                st["q"].view(-1, q.shape[-1]),
                st["temps"].view(-1),
                st["topks"].view(-1),
            ]
            if not vd:
                st["x"].copy_(shard)
            _copy(st["dsts"], srcs)
            try:
                ent.g, ent.outs = _capture(
                    lambda: run(
                        st["x"],
                        st["cand"],
                        st["cid"],
                        st["q"],
                        st["temps"],
                        st["topks"],
                        st["bonus"],
                        chain,
                    ),
                    dev,
                )
                if ent.outs[3].data_ptr() != cached["accept_token_num"].data_ptr():
                    raise RuntimeError(
                        "captured accept_len is not the chain buffer accept_token_num view"
                    )
                _log_once(
                    ("capF", bs),
                    "dtail1: captured fused graph bs=%d M=%d block=%d (tp rank %d)",
                    bs,
                    M,
                    block,
                    r,
                )
            except Exception as e:
                ent.failed, ent.g = True, None
                logger.warning("dtail1: fused capture failed (bs=%d): %r; eager", bs, e)
                torch.cuda.current_stream().wait_stream(_st["stream"])
                bonus = torch.empty(bs, dtype=torch.int64, device=dev)
                vals, ids, am, atn, bo = run(
                    shard, cand, cid, q, si.temperatures, si.top_ks, bonus, chain
                )[:5]
                out = (atn, bo, torch.zeros_like(atn))
        else:
            st = ent.static
            if vd:
                _st["n_vd"] = _st.get("n_vd", 0) + 1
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
                _copy(
                    [bo, cap, ot.view(-1), cl],
                    [bo_s, st["zero"], ent.outs[5].view(-1), ent.outs[6]],
                )
                _st["commit_pend"] = (ot, cl)
            else:
                _copy([bo, cap], [bo_s, st["zero"]])
            out = (atn, bo, cap)
    _st["res"] = (vals, ids, am, ksel, V)
    _ap3_split_ar("tail")
    ret = (out[0].to(torch.int32), out[1].to(torch.int64), out[2])
    cp = _st.pop("commit_pend", None)
    if cp is not None:
        _st["commit"] = (ret[0], ret[1], cp[0], cp[1])
    return ret


# ----------------------------------------------------------------------------------------------- glue
def _commit_around(original, *args, **kwargs):
    """dflash_utils.block_accept_tokens already ran inside the fused graph on these exact tensors -> its copied-out
    result."""
    c = _st.get("commit")
    if (
        c is not None
        and not kwargs
        and len(args) == 3
        and args[1] is c[0]
        and args[2] is c[1]
    ):
        _st["commit"] = None
        _st["n_commit"] = _st.get("n_commit", 0) + 1
        return c[2], c[3]
    return original(*args, **kwargs)


def _auxpre_launch(w, out, ap3=False):
    """Start draft_model.project_target_hidden (TP-split fc + column all-reduce + hidden_norm) on a side stream right
    after the verify forward returns, so it overlaps the verify tail instead of following the accept on the main
    stream. Same call, same inputs (the verify graph's static hidden buffer) -> bitwise the same projection. Every
    condition here is rank-uniform (the AR inside must be issued on every rank or none).
    _st["auxpre"] = (hidden ptr, hidden shape, projection, its event, side stream, AP3 path)."""
    import torch
    from sglang.srt.speculative.spec_utils import draft_tp_context

    lo = getattr(out, "logits_output", None)
    hid = getattr(lo, "hidden_states", None)
    if hid is None or not hid.is_cuda or hid.dim() < 2:
        return "no_hidden"
    dm = getattr(w, "draft_model", None)
    if (
        dm is None
        or getattr(dm, "fc_tp_columns", None) is None
        or not getattr(w, "_use_aux_graph", False)
    ):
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
    if ap3:
        g = _ap3_stream(dev)
        if g is None:
            _d7c("ap3_nogc")
        else:
            why = _ap3_project(w, dm, x, g, side, cur)
            if why is None:
                return None
            _d7c("ap3_fb_" + why)
    side.wait_stream(cur)
    with (
        torch.cuda.stream(side),
        torch.inference_mode(),
        draft_tp_context(w.draft_parallel_layout),
    ):
        pre = dm.project_target_hidden(x)
    ev = torch.cuda.Event()
    ev.record(side)
    pre.record_stream(cur)
    _st["auxpre"] = (x.data_ptr(), tuple(x.shape), pre, ev, side, False)
    return None


def _ap3_project(w, dm, x, g, side, cur):
    """AP3: the fc (nvjet splitK GEMM + splitKreduce, the DRAM-heavy part) + zeros + column copy of
    DFlashDraftModel._gather_fc_columns on the green stream g now; the custom all-reduce (2shot_push, num_push_blocks =
    num_sm lamport polls: it needs all its CTAs co-resident, so it never runs inside the SM partition) + hidden_norm on
    the plain side stream later (_ap3_split_ar, after the tail's exchange). Same ops in the same order as stock.
    Returns None when launched, else the fallback reason (plain side stream)."""
    import torch
    from sglang.srt.speculative.spec_utils import draft_tp_context

    if (
        getattr(dm, "quantizable", True)
        or getattr(dm, "fc_tp_columns", None) is None
        or not hasattr(dm, "_gather_fc_columns")
        or not hasattr(dm, "hidden_norm")
    ):
        return "shape"
    g.wait_stream(cur)
    with (
        torch.cuda.stream(g),
        torch.inference_mode(),
        draft_tp_context(w.draft_parallel_layout),
    ):
        loc = dm.fc(x)
        s0, s1 = dm.fc_tp_columns
        full = loc.new_zeros(loc.shape[0], int(dm.config.hidden_size))
        full[:, s0:s1] = loc
    eg = torch.cuda.Event()
    eg.record(g)
    x.record_stream(g)
    _st["ap3_pend"] = (
        dm,
        full,
        eg,
        side,
        x.data_ptr(),
        tuple(x.shape),
        w.draft_parallel_layout,
        int(x.shape[0]) // max(1, int(getattr(w, "block_size", 8))),
    )
    _d7c("ap3_launch")
    _log_once(
        ("ap3", int(x.shape[0])),
        "dtail1 d7: AP3 engaged sms=%s bs=%d rank=%s (fc on a green context "
        "stream; split: AR + norm after the tail exchange)",
        AP3_SMS,
        int(x.shape[0]) // max(1, int(getattr(w, "block_size", 8))),
        _tp_rank(),
    )
    return None


def _ap3_split_ar(where):
    """Issue the pending AP3 side AR + hidden_norm now (after the tail's exchange on the main stream): the side stream
    waits on the green fc and on everything enqueued on main so far. Call sites: after the fused tail graph, else at
    the aux append (stock-tail / late-fallback steps); rank-uniform."""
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
    _st["auxpre"] = (xp, xs, pre, ev, side, True)
    _d7c("ap3s_" + where)
    _log_once(
        ("ap3s", bs),
        "dtail1 d9: AP3-split engaged bs=%d rank=%s (fc on the green stream during the tail; AR + "
        "norm after the tail exchange, first launch at %s)",
        bs,
        _tp_rank(),
        where,
    )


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
    if not kwargs.get("is_verify") or not _on():
        return out
    _st["vgraph"] = bool(
        getattr(out, "can_run_cuda_graph", False)
    )  # fused graph on the verify shard (rank-uniform)
    ctx = getattr(_tls, "ctx", None)
    if ctx is None or not ctx[3]:
        return out
    import torch

    if torch.cuda.is_current_stream_capturing():
        return out
    why = _auxpre_launch(ctx[0], out, ap3=_ap3())
    if why is not None:
        _st["why"]["ap_" + why] = _st["why"].get("ap_" + why, 0) + 1
    return out


def _append_v2(w, pre, kw, side):
    """AP3 steady state of DFlashWorkerV2._append_target_hidden_decode (aux graph captured, overlapped aux replay):
    the 3 small inputs staged on the main stream exactly as stock, the projected hidden copied into the aux graph's
    static buffer on the side stream (ordered after the projection; the previous step's aux replay was joined before
    the draft graph, which precedes this step's tail graph, which the side stream waited on), then the aux stream
    waits on the side as well as on main. Returns None when done, else the fallback reason (stock order)."""
    import sys

    import torch

    if not getattr(w, "_use_aux_graph", False) or kw.get("swa_cache_loc") is not None:
        return "swa"
    if not getattr(w, "_aux_overlap", False) or getattr(w, "_aux_stream", None) is None:
        return "no_overlap"
    mka = getattr(w, "_megakernel_aux", None)
    if mka is not None and int(pre.shape[0]) in mka.draft_aux_rows:
        return "mk_aux"
    if (
        kw.get("corrector_locs") is not None
    ):  # LiLiCorr: the aux graph has a 5th static input
        return "corrector"
    c2 = kw.get("cache_loc_2d")
    ins = (pre, kw.get("cache_loc"), kw.get("positions"), kw.get("commit_lens"))
    if (
        c2 is None
        or any(t is None for t in ins)
        or set(kw)
        - {
            "target_hidden",
            "cache_loc",
            "positions",
            "cache_loc_2d",
            "commit_lens",
            "swa_cache_loc",
            "corrector_locs",
        }
    ):
        return "args"
    entry = w._aux_graphs.get((tuple(pre.shape), tuple(c2.shape)))
    if entry is None:
        return "no_entry"
    static = entry[0]
    if any(d.shape != t.shape or d.dtype != t.dtype for d, t in zip(static, ins)):
        return "meta"
    tsc = getattr(sys.modules.get(type(w).__module__), "try_small_copy", None)
    if not (
        getattr(w, "_batched_small_copy", False)
        and tsc is not None
        and tsc(list(static[1:]), list(ins[1:]))
    ):
        for dst, src in zip(static[1:], ins[1:]):
            dst.copy_(src)
    with torch.cuda.stream(side):
        static[0].copy_(pre)
    ev2 = torch.cuda.Event()
    ev2.record(side)
    w._aux_stream.wait_event(ev2)
    w._replay_aux_overlapped(entry[1])
    return None


def _append_around(original, self, *args, **kwargs):
    if not _on():
        return original(self, *args, **kwargs)
    if _ap3():
        _d7_log()
    _ap3_split_ar("append")
    ap = _st.get("auxpre")
    th = kwargs.get("target_hidden")
    if ap is None or th is None or th.data_ptr() != ap[0] or tuple(th.shape) != ap[1]:
        return original(self, *args, **kwargs)
    import torch

    _st["auxpre"] = None
    if ap[5] and _st.get("full") is None and not args:
        why = _append_v2(self, ap[2], kwargs, ap[4])
        if why is None:
            _st["n_ap"] = _st.get("n_ap", 0) + 1
            _st["ao_ev"] = ap[
                3
            ]  # the main stream waits on the projection before its next custom AR
            _d7c("ap3_ao")
            return None
        _d7c("ap3_fb_" + why)
    torch.cuda.current_stream(th.device).wait_event(ap[3])
    dm = self.draft_model
    pre = ap[2]
    if (
        _st.get("full") is not None
    ):  # late-fallback step (rank-uniform): the stock projection on main, compared
        from sglang.srt.speculative.spec_utils import draft_tp_context

        with torch.inference_mode(), draft_tp_context(self.draft_parallel_layout):
            ref = dm.project_target_hidden(th)
        _st["ap_bad"] = _st.get("ap_bad", 0) + int(not torch.equal(ref, pre))
        _st["ap_chk"] = _st.get("ap_chk", 0) + 1
    from sgl_nvidia_mega.muse_spark.sm103.msfp import instance_hooks

    def projected(nxt, *a, **k):  # this one call returns the side projection
        return pre

    instance_hooks.push(instance_hooks.DFLASH_PROJECT_TARGET_HIDDEN, dm, projected)
    try:
        return original(self, *args, **kwargs)
    finally:
        instance_hooks.pop(instance_hooks.DFLASH_PROJECT_TARGET_HIDDEN, dm, projected)
        _st["n_ap"] = _st.get("n_ap", 0) + 1


# ----------------------------------------------------------------------------------------------- AP3
_D7 = {"c": {}, "t_log": 0.0}  # "ap3": decided once (_ap3)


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
    if now - _D7["t_log"] >= LOG_S:
        _D7["t_log"] = now
        logger.warning(
            "dtail1 d7 stats rank=%s steps=%d %s",
            _tp_rank(),
            _st["n_steps"],
            dict(sorted(_D7["c"].items())),
        )


def _ap3_stream(dev):
    """The AP3 side stream: one green context of AP3_SMS SMs per process (None if unavailable; counted)."""
    s = _st.get("ap3_side")
    if s is None:
        try:
            import torch
            import torch.cuda.green_contexts as gcm

            torch.empty(
                1, device=dev
            )  # the driver context must exist before a green context is carved from it
            k = AP3_SMS
            g = gcm.GreenContext.create(
                num_sms=k, device_id=dev.index if dev.index is not None else 0
            )
            s = g.Stream()
            _st["ap3_gc"] = g  # keep the context alive with its stream
            logger.warning(
                "dtail1 d7: AP3 green context ready (%d SMs) rank=%s", k, _tp_rank()
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "dtail1 d7: AP3 green context unavailable (%r): plain side stream", e
            )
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
    """_NormalizedEmbedding.forward: order this call's custom AR after the AP3 side projection (none pending unless
    AP3 ran)."""
    if _st.get("ao_ev") is not None:
        _ao_wait("emb")
    return original(self, *args, **kwargs)


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    W2 = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2."
    HookRegistry.register(W2 + "forward_batch_generation", _fbg_around, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.layers.logits_processor.LogitsProcessor.finish_deferred_gather",
        _fdg_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dflash_utils.apply_dflash_simulated_acceptance",
        _simacc_around,
        HookType.AROUND,
    )
    # _accept_block calls block_accept_tokens when the worker does not commit with the Triton dflash_commit_block
    # (see _fused's cm_triton)
    HookRegistry.register(
        "sglang.srt.speculative.dflash_utils.block_accept_tokens",
        _commit_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.tp_worker.TpModelWorker.forward_batch_generation",
        _tpw_fbg_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        W2 + "_append_target_hidden_decode", _append_around, HookType.AROUND
    )
    # AP3's wait (a pass-through while no AP3 projection is pending)
    HookRegistry.register(
        "sglang.srt.models.muse_spark_omni._NormalizedEmbedding.forward",
        _emb_d7_around,
        HookType.AROUND,
    )
    HOOK_REFUSAL = ""
    logger.warning("dtail1 plugin %s loaded (md5 %s)", RELEASE, _pkg_md5())
    logger.warning(
        "dtail1 plugin v0.7-lmh2: hooks registered (large-M row cap and AP3 (sms %d) decided at the first step)",
        AP3_SMS,
    )
