# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""mintail3: vocab-parallel small-M DFlash verify tail + sparse rejection sampler (kernels and the exactness argument
in vts.py).

Scope: the TEP16 / TP8 decode tail at small M (M = bs * block below FlashInfer's FilteredTopK row threshold, where
stock top-k runs the multi-CTA radix path), the selector (DFlash2) sampling branch of DFlashWorkerV2._accept_block,
top-k 64 sampling. Per verify step, every TP rank, instead of the fp32 logits all-gather + full-vocab top-k + dense
[M, V] target probs + dense q scatter + 4096-tile chain sampler, one CUDA graph per shape runs:
  local softcap + top-64 + argmax partials on the rank's shard -> 4 KB/rank all-gather on the TP group -> exact merge
  -> stock /T + softmax on [M, 64] (bitwise p) -> the stock two torch.rand draws -> one sparse chain kernel
     (accept_len bit-exact; bonus differs only in the residual-mass summation order).
Synthetic acceptance: target_predict = the merged argmax (== stock sampling_argmax); the real sampler always runs and
draws the stock coins.

Slot ``mintail3`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``): every server that runs the
decode round on a power-of-two TP group; it yields to SGLang's own sparse verify and to the dtail1 slot (the same
tail). The hooks register on GB300 and pass through unless the slot runs.

Hooks:
  AROUND DFlashWorkerV2.forward_batch_generation   step context and counter
  AROUND DFlashWorkerV2._selector_sampling_accept  the fused accept
  AROUND LogitsProcessor.finish_deferred_gather    eligible -> keep the shard (the graph runs at the accept call)
  AROUND dflash_utils.apply_dflash_simulated_acceptance   on that shard: target_predict = merged argmax
Eligible step (else stock, counted): sampling batch, no grammar / logprobs, unadjusted logits, need_top_k and not
top_p / min_p, draft_input.max_top_k == 64 (host int), selector draft, fp32 2D contiguous shard, W * S == V, C % S == 0,
M < FlashInfer FilteredTopK rows, M % block == 0, no FLASHINFER_TOPK_ALGO / SGLANG_SANITIZE_NAN_LOGITS, no native
SGLang sparse verify on the worker.
A ragged (cutoff_verify_lens) or otherwise unexpected accept call after an engaged gather runs the stock gather then
(collective; rank-uniform conditions) and the stock accept (counted as "late_fallback").
Every LOG_PERIOD_S seconds TP0 logs counters ("mintail3 stats").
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
    "srt/runtime_context.py": ("get_parallel",),
    "srt/speculative/dflash_utils.py": (
        "_DFLASH_CHAIN_VERIFY_BUFFERS",
        "_get_or_create_chain_verify_buffers",
    ),
}


logger = logging.getLogger("mintail3")

LOG_PERIOD_S = 60.0
WARM_CALLS = 2  # eager calls per graph key before it is captured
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
}


# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    if not msfp.slot_on("mintail3"):
        return False
    if msfp.slot_on("dtail1"):
        # dtail1 hooks the same calls with the same tail (it carries this one's kernels); the rules already turn
        # mintail3 off where dtail1 runs (runtime/slots.py YIELDS)
        _log_once("dtail1", "mintail3: the dtail1 slot runs: vts yields")
        return False
    return True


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
    if now - _st["t_log"] >= LOG_PERIOD_S:
        _st["t_log"] = now
        if _rank0():
            flag = (
                sum(int(b.flag.item()) for b in _st["bufs"].values())
                if _st["bufs"]
                else 0
            )
            logger.warning(
                "mintail3 stats steps=%d on=%d stock=%d late_fallback=%d why=%s graphs=%s pad_picks=%d",
                _st["n_steps"],
                _st["n_on"],
                _st["n_stock"],
                _st["late"],
                dict(sorted(_st["why"].items())),
                sorted(str(k) for k in _st["graphs"]),
                flag,
            )


def _eligible(lp, logits):
    import torch

    ctx = getattr(_tls, "ctx", None)
    if ctx is None:
        return False, "no_ctx", 0
    worker, batch, di0, on = ctx
    if not on:
        return False, "mode_off", 0
    # SGLang has its own vocab-parallel sparse verify (DFlashSparseVerify, SGLANG_OPT_DFLASH_SPARSE_VERIFY): when the
    # worker built one, an eligible step never reaches finish_deferred_gather (sparse_on_shard), so vts yields to it.
    if getattr(worker, "_sparse_verify", None) is not None:
        _log_once(
            "native_sv",
            "mintail3: native sparse verify active (worker._sparse_verify): vts yields",
        )
        return False, "native_sparse_verify", 0
    si = getattr(batch, "sampling_info", None)
    facts = getattr(si, "facts", None)
    if si is None or facts is None or facts.all_greedy:
        return False, "greedy", 0
    if batch.has_grammar or batch.return_logprob:
        return False, "grammar_logprob", 0
    if getattr(worker, "_selector_sample", None) is None:
        return False, "no_selector", 0
    if bool(getattr(worker, "_block_verification", False)):
        return False, "block_verif", 0
    # "the shard is the model's logits": facts.edits_logits (grammar, watermark, penalties, logit bias, custom logit
    # processors, NaN sanitize) and no sampling-mask capture rows, the test DFlashSparseVerify.eligible uses.
    if (
        facts.edits_logits
        or getattr(si, "sampling_mask_batch_indices", None) is not None
        or getattr(si, "acc_linear_penalties", None) is not None
    ):
        return False, "adjusted", 0
    # min-p renormalises in the dense verify (min_p_renorm_prob); the sparse probs here do not.
    if not bool(facts.need_top_k) or bool(facts.need_top_p) or bool(facts.need_min_p):
        return False, "topk_topp", 0
    if getattr(si, "sampling_seeds", None) is not None:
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
    if multicta_chunk(V) % S:
        return False, "chunk", 0
    block = int(worker.block_size)
    if M != len(batch.reqs) * block:
        return False, "rows", 0
    if M >= filtered_topk_min_rows(V):
        return False, "large_m", 0
    # The exactness argument (vts.py) relies on FlashInfer's RadixTopKMultiCTA chunking and ShouldUseFilteredTopK
    # dispatch, which these two variables change.
    if os.environ.get("FLASHINFER_TOPK_ALGO") or _env_on("SGLANG_SANITIZE_NAN_LOGITS"):
        return False, "env", 0
    return True, None, ksel


def _bufs_for(logits, rank, world, V):
    from .vts import VtsBuffers, multicta_chunk

    key = (logits.device.index, rank, world, logits.shape[1])
    b = _st["bufs"].get(key)
    if b is None:
        b = VtsBuffers(
            logits.device, logits.shape[1], rank, world, 48, multicta_chunk(V)
        )
        _st["bufs"][key] = b
        _log_once(
            ("bufs", key),
            "mintail3: vts buffers rank %d/%d S %d C %d off %d",
            rank,
            world,
            logits.shape[1],
            b.C,
            b.off,
        )
    return b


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
    """Warm `fn` once on the capture stream (RNG state restored, so the warm draws are not consumed), then capture."""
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
def _fbg_around(original, self, *args, **kwargs):
    if not _on():
        return original(self, *args, **kwargs)
    batch = args[0] if args else kwargs.get("batch")
    prev = getattr(_tls, "ctx", None)
    on = False
    if batch is not None:
        try:
            fm = batch.forward_mode
            if fm.is_decode() or fm.is_target_verify():
                _st["n_steps"] += 1
                on = True
        except Exception:
            pass
    _tls.ctx = (
        self,
        batch,
        getattr(batch, "spec_info", None) if batch is not None else None,
        on,
    )
    try:
        return original(self, *args, **kwargs)
    finally:
        _tls.ctx = prev
        _st["shard"] = None
        _st["res"] = None
        _st["full"] = None
        _st["meta"] = None


def _fdg_around(original, self, logits):
    if not _on():
        return original(self, logits)
    ok, why, ksel = _eligible(self, logits)
    ctx = getattr(_tls, "ctx", None)
    if why != "mode_off" or (ctx is not None and ctx[3]):
        _count(ok, why)
    if not ok:
        return original(self, logits)
    _st["shard"] = logits
    _st["lp"] = (original, self)
    _st["res"] = None  # the merge runs inside the fused graph at the accept call (_ssa)
    _st["meta"] = (ksel, int(self.vocab_size))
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


def _post_region(cand, cid, q, temps, topks, vals, ids, V, utk, chain, bonus, gamma):
    from .vts import sparse_accept, target_probs_sparse

    NS = cand.shape[1]
    probs = target_probs_sparse(vals, temps, topks, NS, V, vals.shape[1], utk)
    atn, bo = sparse_accept(cand, cid, q, probs, ids, V, chain, bonus, gamma)
    return atn, bo


def _ssa_around(original, worker, *args, **kw):
    """AROUND DFlashWorkerV2._selector_sampling_accept (keyword calls only)."""
    if args:
        return original(worker, *args, **kw)
    return _ssa(original, worker, **kw)


def _ssa(cls_fn, worker, **kw):
    """The accept of a step whose gather kept the shard (else SGLang's accept, ``cls_fn``)."""
    nl = kw.get("next_token_logits")
    if nl is None or nl is not _st["shard"]:
        return cls_fn(worker, **kw)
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
        return cls_fn(worker, **kw)
    return _fused(worker, cand, cid, q, si, di)


def _fused(worker, cand, cid, q, si, di):
    """ONE graph per shape = stage A (local softcap / top-k / argmax + TP all-gather + merge) + the post region (probs,
    the two stock coin draws, sparse chain). Host per step: stage the shard (one D2D copy) and the small inputs (one
    small_copy), replay, copy out bonus + cap (one small_copy). Collective inside: calls / capture are rank-uniform
    (same step count and shapes on every TP rank). The first WARM_CALLS calls per key, and a batch the startup
    chain-verify buffers do not cover, run the same region eagerly."""
    import sglang.srt.speculative.dflash_utils as du
    import torch
    from sglang.kernels.ops.sampling.topk import radix_topk
    from sglang.srt.runtime_context import get_parallel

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

    def run(x, cand_, cid_, q_, temps_, topks_, bonus_, chain_):
        pay = local_stage(x, softcap, bufs, radix_topk)
        gath = bufs.views(M)[4]
        group.all_gather_into_tensor(gath, pay)
        vals, ids, am = merge_stage(gath, M, W, ksel, bufs.C, bufs.outs(M, ksel))
        atn, bo = _post_region(
            cand_, cid_, q_, temps_, topks_, vals, ids, V, utk, chain_, bonus_, gamma
        )
        return vals, ids, am, atn, bo

    have = cached is not None and int(cached["cap_bs"]) >= bs
    key = (
        "F",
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
    if not have or (ent.g is None and (ent.failed or ent.calls <= WARM_CALLS)):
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
        )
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
                "x": torch.empty_like(shard),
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
                    "mintail3: captured fused graph bs=%d M=%d block=%d (tp rank %d)",
                    bs,
                    M,
                    block,
                    r,
                )
            except Exception as e:
                ent.failed, ent.g = True, None
                logger.warning(
                    "mintail3: fused capture failed (bs=%d): %r; eager", bs, e
                )
                torch.cuda.current_stream().wait_stream(_st["stream"])
                bonus = torch.empty(bs, dtype=torch.int64, device=dev)
                vals, ids, am, atn, bo = run(
                    shard, cand, cid, q, si.temperatures, si.top_ks, bonus, chain
                )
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
    return out[0].to(torch.int32), out[1].to(torch.int64), out[2]


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    W2 = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2."
    HookRegistry.register(W2 + "forward_batch_generation", _fbg_around, HookType.AROUND)
    HookRegistry.register(
        W2 + "_selector_sampling_accept", _ssa_around, HookType.AROUND
    )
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
    HOOK_REFUSAL = ""
    logger.warning("mintail3 plugin v0.2: vts hooks registered (fused graph)")
    logger.warning(
        "mintail3: yields to native sparse verify (SGLANG_OPT_DFLASH_SPARSE_VERIFY=%s)",
        os.environ.get("SGLANG_OPT_DFLASH_SPARSE_VERIFY"),
    )
