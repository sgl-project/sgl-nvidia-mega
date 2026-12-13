# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-5: the DFlash draft layer's attention on the TP8 decode as one fused kernel.

FlashAttentionBackend.fused_store_and_attend (asked by forward_extend for a plain call: KV saved, no LSE / rope / sinks /
descales / score_mod / rel_bias) of the draft layer (sliding, non-causal, FA4, bf16 KV, no MLA / CP / local / image
mask / anchored window / explicit output dtype, 8 query rows per request, B <= ATTN_MAX) runs ONE kernel
(attn.attention_append, csrc/draft_attn_append.cuh) instead of store_kvcache + q.contiguous() + FA4 fwd + combine: q
is read in place from the qkv rows, the block's K / V are taken from the qkv rows and written into the cache at the
backend's own write slots (get_fused_kv_write_buffers, the stock store's KVWriteLoc), over the paged KV view the
stock attention reads (extend_attention_view). The kernel variant per B comes from FUSE_BY_B. Anything ineligible
returns None, and forward_extend runs its stock store and attention.
Variant names: [s8]r<rows>p<parts>[pre][e] (rows 1|2 = row split, parts 2|4 = key parts, pre = KV preload before the
PDL wait, e = early PDL trigger; s8 = 8-CTA clusters).
Load time: every FUSE_BY_B variant of the fused kernel is JIT-loaded when the draft's weights load
(DFlashDraftModel.post_load_weights); a call whose variant did not load runs stock (logged once), so no step loads.
Numerics: Q2 (same operand precisions as FA4: bf16 Q/K/V, fp32 scores and accumulation, bf16 probabilities; softmax /
output reduction order differs; error vs fp64 at most stock's). Draft side only (the target is verified by the stock
probabilistic rejection sampler).
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/layers/attention/flashattention_backend.py": (
        "FlashAttentionBackend",
        "extend_attention_view",
        "forward_metadata",
        "fused_store_and_attend",
        "get_fused_kv_write_buffers",
        "get_paged_mha_kv_cache",
        "kv_cache_dtype",
        "local_attn_builder",
        "prepare_paged_mha_query",
        "use_mla",
        "fa_skip_kv_cache",
        "use_sliding_window_kv_pool",
        # ExtendAttnView
        "ver",
        "page_table",
        "cache_seqlens",
        "max_seqlen_q",
        "out",
        # FlashAttentionMetadata
        "image_token_ranges",
        "swa_spec_metadata",
        "swa_page_table",
    ),
    "srt/layers/cp/utils.py": ("is_cp_active",),
    "srt/layers/radix_attention.py": (
        "AttentionType",
        "ENCODER_ONLY",
        "DECODER_BIDIRECTIONAL",
        "attn_type",
        "head_dim",
        "is_cross_attention",
        "logit_cap",
        "out_dtype",
        "scaling",
        "sliding_window_size",
        "tp_k_head_num",
        "tp_q_head_num",
        "tp_v_head_num",
        "v_head_dim",
        "window_anchor_at_start",
    ),
    "srt/models/dflash.py": ("DFlashDraftModel", "post_load_weights"),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("draft5_plugin")
VERSION = "d5b1n"


QT = 8
GROUP = 8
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


def _on() -> bool:
    """Slot ``draft5`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``). The hooks register on GB300
    and pass through when it does not run."""
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("draft5")


class _S:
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


def _fused_plan(be, q, k, v, layer, fb):
    """-> (why, plan): why is None when eligible."""
    import torch
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.radix_attention import AttentionType

    md = be.forward_metadata
    if md is None or md.image_token_ranges is not None:
        return "metadata / image", None
    if be.use_mla or be.fa_skip_kv_cache or is_cp_active(fb):
        return "mla / skip-kv / cp", None
    if be.kv_cache_dtype != torch.bfloat16 or q.dtype != torch.bfloat16:
        return "dtype", None
    sw = layer.sliding_window_size
    if sw is None or sw < 0 or layer.is_cross_attention:
        return "not sliding / cross", None
    if layer.attn_type not in (
        AttentionType.ENCODER_ONLY,
        AttentionType.DECODER_BIDIRECTIONAL,
    ):
        return "causal", None
    if float(layer.logit_cap or 0.0) != 0.0:
        return "softcap", None
    if layer.window_anchor_at_start or layer.out_dtype is not None:
        return "anchored window / output dtype", None
    if be.local_attn_builder is not None and be.local_attn_builder.applies(layer, md):
        return "local attn", None
    if (
        layer.head_dim != 128
        or layer.v_head_dim != 128
        or layer.tp_q_head_num != GROUP * layer.tp_k_head_num
    ):
        return "head shape", None
    if (
        md.swa_spec_metadata is None
        and be.use_sliding_window_kv_pool
        and md.swa_page_table is None
    ):
        # the stock path translates the page table per call; this path takes only a planned one
        return "swa page table translation", None
    view = be.extend_attention_view(layer, fb)
    if view.ver != 4:
        return "not FA4", None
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
    pt, sl, mq = view.page_table, view.cache_seqlens, view.max_seqlen_q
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
    out = view.out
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


def _fused_around(original, self_, *, q, k, v, layer, forward_batch):
    import torch

    if not _on():
        return original(self_, q=q, k=k, v=v, layer=layer, forward_batch=forward_batch)
    why, plan = _fused_plan(self_, q, k, v, layer, forward_batch)
    var = None
    if why is None:
        var = _fvariant(plan["bs"])
        if var is None:
            why = f"B {plan['bs']} untabled"
        elif _fkey(var) not in _S.floaded:
            why = "variant not loaded at load"
    if why is not None:
        _log_once(("fstock", why), "fused stock: %s", why)
        return original(self_, q=q, k=k, v=v, layer=layer, forward_batch=forward_batch)
    from . import attn

    cap = torch.cuda.is_current_stream_capturing()
    _log_once(
        ("fuse", plan["bs"], var, cap),
        "fused B %d engaged %s (%s)",
        plan["bs"],
        var,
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
        **var_kw(var),
    )
    return o.view(-1, plan["H"] * 128)


def _post_load_after(result, model, *args, **kwargs):
    """Load every FUSE_BY_B variant once the DFlash draft's weights load (before any capture)."""
    import torch

    if not _on():
        return result
    try:
        fvs = set(FUSE_BY_B.values())
        for var in sorted(fvs):
            _fload(var)
        from . import attn

        attn.err_buffer(torch.device("cuda", torch.cuda.current_device()))
        _log_once(
            ("loaded",), "%s: fused draft attn kernels loaded: %s", VERSION, sorted(fvs)
        )
    except Exception:  # noqa: BLE001
        logger.exception("d5: draft attn preload failed")
        raise
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.dflash.DFlashDraftModel.post_load_weights",
        _post_load_after,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend.fused_store_and_attend",
        _fused_around,
        HookType.AROUND,
    )
    logger.warning("draft5 plugin %s loaded: draft attn hooks", VERSION)
