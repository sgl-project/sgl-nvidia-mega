# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-5: the DFlash draft layer's attention on the TP8 decode as one fused kernel.

FlashAttentionBackend.forward_extend of the draft layer (sliding, non-causal, FA4, bf16 KV, no MLA / CP / local /
cascade / LSE / sinks / score_mod / rel_bias / image mask, 8 query rows per request, B <= ATTN_MAX) runs ONE kernel
(attn.attention_append, csrc/draft_attn_append.cuh) instead of store_kvcache + q.contiguous() + FA4 fwd + combine: q
is read in place from the qkv rows, the block's K / V are taken from the qkv rows and written into the cache at the
backend's own write slots (get_fused_kv_write_buffers, the stock store's KVWriteLoc). The kernel variant per B comes
from FUSE_BY_B. Anything ineligible runs the stock forward_extend.
Variant names: [s8]r<rows>p<parts>[pre][e] (rows 1|2 = row split, parts 2|4 = key parts, pre = KV preload before the
PDL wait, e = early PDL trigger; s8 = 8-CTA clusters).
Load time: every FUSE_BY_B variant of the fused kernel and every VARIANT_BY_B variant of the plain draft attention
kernel (csrc/draft_attn.cuh) are JIT-loaded, so no capture meets an unloaded kernel; a call first seen inside a
capture with no loaded kernel runs stock (logged once). The FA4 call hook (flash_attn_with_kvcache) passes every call
through, and the per-step hook on DFlashWorkerV2.forward_batch_generation returns the result unchanged.
Numerics: Q2 (same operand precisions as FA4: bf16 Q/K/V, fp32 scores and accumulation, bf16 probabilities; softmax /
output reduction order differs; error vs fp64 at most stock's). Draft side only (the target is verified by the stock
probabilistic rejection sampler).
"""

from __future__ import annotations

import logging
import os

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("draft5_plugin")
VERSION = "d5b1n"


def _pkg_md5():
    """md5 (8 hex) over the md5 of every file under draft5_plugin/ (kernels included, C-sorted), for the load line."""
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
            "%s  ./draft5_plugin/%s\n"
            % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
            for f in rel
        )
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]


QT = 8
GROUP = 8
# plain draft attention kernel variant per B (loaded at draft load)
VARIANT_BY_B = {
    1: "r2p4",
    2: "r2p4",
    3: "r2p4",
    4: "r1p2e",
    5: "r1p2e",
    6: "r1p2e",
    7: "r1p2e",
}
# fused kernel variant per B
FUSE_BY_B = {
    1: "r2p4",
    2: "r2p4",
    3: "r2p4",
    4: "r1p2e",
    5: "r1p2e",
    6: "r1p2e",
    7: "r1p2e",
    8: "r1p2e",
}
ATTN_MAX = 8  # largest B (requests) the fused kernel takes


class _S:
    loaded = set()
    logged = set()
    floaded = set()


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("d5: " + msg, *a)


def var_kw(v):
    kw = {"splits": 16, "rows": 1, "parts": 2, "pre": False, "early": False}
    if v.startswith("s8"):
        kw["splits"] = 8
        v = v[2:]
    kw["rows"] = int(v[1])
    kw["parts"] = int(v[3])
    rest = v[4:]
    kw["pre"] = "pre" in rest
    kw["early"] = rest.endswith("e")
    return kw


def _key(v):
    from . import attn

    kw = var_kw(v)
    return (
        QT,
        GROUP,
        kw["splits"],
        attn.use_pdl(),
        kw["early"],
        kw["pre"],
        kw["rows"],
        kw["parts"],
    )


def _load(v):
    from . import attn

    k = _key(v)
    if k not in _S.loaded:
        attn.module(*k)
        _S.loaded.add(k)
    return k


def _fa_around(original, self_, *args, ver=None, **kwargs):
    return original(self_, *args, ver=ver, **kwargs)


def _fvariant(bs):
    return FUSE_BY_B.get(bs)


def _fkey(v):
    from . import attn

    kw = var_kw(v)
    return (
        QT,
        GROUP,
        kw["splits"],
        attn.use_pdl(),
        kw["early"],
        kw["pre"],
        kw["rows"],
        kw["parts"],
    )


def _fload(v):
    from . import attn

    k = _fkey(v)
    if k not in _S.floaded:
        attn.module_append(*k)
        _S.floaded.add(k)
    return k


_FE_NAMES = (
    "q",
    "k",
    "v",
    "layer",
    "forward_batch",
    "save_kv_cache",
    "q_rope",
    "k_rope",
    "sinks",
    "q_descale",
    "k_descale",
    "v_descale",
    "score_mod",
    "aux_tensors",
    "rel_bias",
    "rel_bias_event",
    "return_lse",
)
_FE_DEFAULTS = {"save_kv_cache": True, "return_lse": False}


def _fe_bind(args, kwargs):
    a = dict(zip(_FE_NAMES, args))
    for n, x in kwargs.items():
        if n not in _FE_NAMES or n in a:
            return None
        a[n] = x
    for n in _FE_NAMES:
        a.setdefault(n, _FE_DEFAULTS.get(n))
    return a


def _fused_plan(be, a):
    """-> (why, plan): why is None when eligible."""
    import sys

    import torch

    q, k, v, layer, fb = a["q"], a["k"], a["v"], a["layer"], a["forward_batch"]
    if q is None or k is None or v is None or layer is None or fb is None:
        return "inputs", None
    if not a["save_kv_cache"] or a["return_lse"]:
        return "save_kv_cache / lse", None
    for n in (
        "q_rope",
        "k_rope",
        "sinks",
        "q_descale",
        "k_descale",
        "v_descale",
        "score_mod",
        "aux_tensors",
        "rel_bias",
        "rel_bias_event",
    ):
        if a[n] is not None:
            return f"{n} given", None
    mod = sys.modules[type(be).__module__]
    md = be.forward_metadata
    if md is None or getattr(md, "image_token_ranges", None) is not None:
        return "metadata / image", None
    if be.use_mla or be.fa_skip_kv_cache or mod.is_cp_active(fb):
        return "mla / skip-kv / cp", None
    if be._ver_for(layer, needs_fa4=False) != 4:
        return "not FA4", None
    if be.kv_cache_dtype != torch.bfloat16 or q.dtype != torch.bfloat16:
        return "dtype", None
    sw = layer.sliding_window_size
    if sw is None or sw < 0 or layer.is_cross_attention:
        return "not sliding / cross", None
    if layer.attn_type not in (
        mod.AttentionType.ENCODER_ONLY,
        mod.AttentionType.DECODER_BIDIRECTIONAL,
    ):
        return "causal", None
    if float(layer.logit_cap or 0.0) != 0.0:
        return "softcap", None
    if be.local_attn_builder is not None and be.local_attn_builder.applies(layer, md):
        return "local attn", None
    if (
        layer.head_dim != 128
        or layer.v_head_dim != 128
        or layer.tp_q_head_num != GROUP * layer.tp_k_head_num
    ):
        return "head shape", None
    qp, _, _, kd, vd = be.prepare_paged_mha_query(
        q,
        None,
        None,
        layer,
        logical_batch_size=fb.batch_size,
        kv_head_num=layer.tp_k_head_num,
        is_prefill=True,
        ver=4,
    )
    if kd is not None or vd is not None or qp is not q:
        return "descale / q cast", None
    if md.swa_spec_metadata is not None:
        sm = md.swa_spec_metadata
        pt, sl, mq = sm.page_table, sm.cache_seqlens_int32, sm.max_seq_len_q
    else:
        pt, sl, mq = md.page_table, md.cache_seqlens_int32, md.max_seq_len_q
        if be.use_sliding_window_kv_pool:
            if md.swa_page_table is None:
                return "swa page table translation", None
            pt = md.swa_page_table
    if not (
        isinstance(pt, torch.Tensor)
        and pt.dtype == torch.int32
        and pt.dim() == 2
        and pt.stride(1) == 1
    ):
        return "page table", None
    if not (isinstance(sl, torch.Tensor) and sl.dtype == torch.int32 and sl.dim() == 1):
        return "seqlens", None
    bs = sl.shape[0]
    T = QT * bs
    if mq != QT or q.shape[0] != T or k.shape[0] != T or v.shape[0] != T:
        return "query tokens", None
    if bs > ATTN_MAX:
        return "requests above max", None
    try:
        q3 = q.view(T, layer.tp_q_head_num, 128)
        k3 = k.view(T, layer.tp_k_head_num, 128)
        v3 = v.view(T, layer.tp_v_head_num, 128)
    except RuntimeError:
        return "q / k / v view", None
    if q3.stride(2) != 1 or k3.stride(2) != 1 or v3.stride(2) != 1:
        return "q / k / v layout", None
    wb = be.get_fused_kv_write_buffers(layer, fb)
    if wb is None:
        return "no fused write buffers", None
    kbuf, vbuf, loc = wb
    kc, vc = be.get_paged_mha_kv_cache(layer)
    ps = kc.shape[1]
    for buf, c in ((kbuf, kc), (vbuf, vc)):
        if (
            buf.dim() != 3
            or c.dim() != 4
            or buf.data_ptr() != c.data_ptr()
            or c.stride(1) != buf.stride(0)
            or c.stride(0) != ps * buf.stride(0)
            or c.stride(2) != buf.stride(1)
            or c.stride(3) != 1
        ):
            return "cache buffer / paged view mismatch", None
    if not (
        isinstance(loc, torch.Tensor)
        and loc.dim() == 1
        and loc.shape[0] >= T
        and loc.stride(0) == 1
        and loc.dtype in (torch.int32, torch.int64)
    ):
        return "write slots", None
    fo = getattr(fb, "_attn_output", None)
    out = fo.view(-1, layer.tp_q_head_num, layer.v_head_dim) if fo is not None else None
    if out is not None and (out.shape != q3.shape or out.stride(2) != 1):
        return "out layout", None
    return None, dict(
        q=q3,
        k=k3,
        v=v3,
        kc=kc,
        vc=vc,
        pt=pt,
        sl=sl,
        kbuf=kbuf,
        vbuf=vbuf,
        loc=loc[:T],
        out=out,
        bs=bs,
        window=(int(sw), int(sw)),
        scale=float(layer.scaling),
        H=layer.tp_q_head_num,
    )


def _fe_around(original, self_, *args, **kwargs):
    import torch

    a = _fe_bind(args, kwargs)
    why, plan = ("args", None) if a is None else _fused_plan(self_, a)
    v = None
    if why is None:
        v = _fvariant(plan["bs"])
        if v is None:
            why = f"B {plan['bs']} untabled"
    cap = torch.cuda.is_current_stream_capturing()
    if why is None and _fkey(v) not in _S.floaded:
        if cap:
            _log_once(
                ("fnocomp", plan["bs"], v),
                "fused B %d %s first seen inside graph capture, not loaded, stock path",
                plan["bs"],
                v,
            )
            why = "not loaded"
        else:
            _fload(v)
    if why is not None:
        _log_once(("fstock", why), "fused stock: %s", why)
        return original(self_, *args, **kwargs)
    from . import attn

    _log_once(
        ("fuse", plan["bs"], v, cap),
        "fused B %d engaged %s (%s)",
        plan["bs"],
        v,
        "capture" if cap else "eager",
    )
    o = attn.attention_append(
        plan["q"],
        plan["kc"],
        plan["vc"],
        plan["pt"],
        plan["sl"],
        plan["k"],
        plan["v"],
        plan["kbuf"],
        plan["vbuf"],
        plan["loc"],
        plan["scale"],
        plan["window"],
        QT,
        out=plan["out"],
        **var_kw(v),
    )
    return o.view(-1, plan["H"] * 128)


def _step_after(result, self_, *args, **kwargs):
    return result


def _load_after(result, self_, *args, **kwargs):
    import torch

    try:
        model = getattr(self_, "model", None)
        if (
            model is not None
            and getattr(self_, "is_draft_worker", False)
            and "DFlash" in type(model).__name__
        ):
            vs = set(VARIANT_BY_B.values())
            for v in sorted(vs):
                _load(v)
            fvs = set(FUSE_BY_B.values())
            for v in sorted(fvs):
                _fload(v)
            from . import attn

            attn.err_buffer(torch.device("cuda", torch.cuda.current_device()))
            logger.warning(
                "d5 %s: draft attn kernels loaded: %s; fused: %s",
                VERSION,
                sorted(vs),
                sorted(fvs),
            )
    except Exception:  # noqa: BLE001
        logger.exception("d5: draft attn preload failed")
        raise
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend."
        "flash_attn_with_kvcache",
        _fa_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.load_model",
        _load_after,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend.forward_extend",
        _fe_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.forward_batch_generation",
        _step_after,
        HookType.AFTER,
    )
    logger.warning(
        "draft5 plugin %s loaded (md5 %s): draft attn hooks", VERSION, _pkg_md5()
    )
