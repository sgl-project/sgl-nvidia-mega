"""DRAFT-5 SGLang general plugin (SGLang 1119 / mega m45d1 tree): DFlash draft attention on the TP8 decode.

Lever (read at CALL time, so mab twins A/B it in one server):
  D5_ATTN=1  the draft layer's FA4 call (FlashAttentionBackend.flash_attn_with_kvcache from forward_extend: the
             draft block's 8 query tokens per request, non-causal, window (2047, 2047), paged bf16 draft-KV ring)
             runs the vendored mega cluster kernel (attn.py / csrc/draft_attn.cuh: one 16-CTA cluster per
             (request, KV head), split-KV partials merged through DSMEM, no separate combine launch) instead of
             FA4 flash_fwd + combine. Eligible only for: ver 4, bf16, head_dim 128, 8 q heads per KV head, exactly 8
             query rows per request, no causal / softcap / sinks / descales / score or mask mods / LSE output,
             num_splits auto, B <= D5_ATTN_MAX (default 8). Every other call runs stock.
  D5_ATTN_V=<variant>  force one kernel variant at every B (else the per-B table VARIANT_BY_B); variant names as in
             d5_lab.py: [s8]r<rows>p<parts>[pre][e] (rows 1|2 = row split, parts 2|4 = key parts, pre = KV preload
             before the PDL wait, e = early PDL trigger; s8 = 8-CTA clusters).
  D5_FUSE=1  rung 1b (read at call time, takes precedence over D5_ATTN for the calls it takes): the draft layer's
             FlashAttentionBackend.forward_extend (sliding, non-causal, FA4, bf16 KV, no MLA / CP / local / cascade /
             LSE / sinks / score_mod / rel_bias / image mask, 8 query rows per request) runs ONE kernel
             (attn.attention_append, csrc/draft_attn_append.cuh) instead of store_kvcache + q.contiguous() + FA4 fwd +
             combine: q read in place from the qkv rows, the block's K / V taken from the qkv rows and written into the
             cache at the backend's own write slots (get_fused_kv_write_buffers, the stock store's KVWriteLoc).
             Variant per B from FUSE_BY_B (D5_FUSE_V forces one). Anything ineligible runs the stock forward_extend.
  D5_FCHECK=1 (read at capture) the fused kernel also counts block keys whose write slot differs from the page-table
             address it reads back (sink page excluded); logged every D5_FCHECK_EVERY (4000) draft steps (one sync).
Install / load-time:
  D5=1       install the hooks (else the plugin does nothing)
  D5_PRE=1   (default) JIT-load every tabled variant at load time, so no capture meets an unloaded kernel; a call
             first seen inside a capture with no loaded kernel runs stock (logged once).
Numerics: Q2 (same operand precisions as FA4: bf16 Q/K/V, fp32 scores and accumulation, bf16 probabilities; softmax /
output reduction order differs; error vs fp64 at most stock's, d5_lab.py exact). Draft side only (Q10 kept: the
target is verified by the stock probabilistic rejection sampler).
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("draft5_plugin")
VERSION = "d5b1n"  # MEGA-14 12-04: d5b1 + release-identity load line + C++ namespace muse_vr -> d5vr (mega_vmk symbol collision)


def _pkg_md5():
    """md5 of this package's MD5SUMS rows (every file under draft5_plugin/, kernels included, C-sorted):
    grep "  ./draft5_plugin/" <rel>/MD5SUMS | md5sum | cut -c1-8. Read from the mounted files at load."""
    import hashlib

    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rel = sorted(os.path.relpath(os.path.join(r, f), d) for r, dn, fs in os.walk(d)
                     if "__pycache__" not in r for f in fs if not f.endswith((".pyc", ".pyo")))
        rows = "".join("%s  ./draft5_plugin/%s\n" % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
                       for f in rel)
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]
QT = 8
GROUP = 8
# rung 1a per-B variant, from the in-server read d5w1 (B2 / 3 r2p4, B4 r1p2e; B5-7 r1p2e unmeasured; B8 two waves -> stock)
VARIANT_BY_B = {1: "r2p4", 2: "r2p4", 3: "r2p4", 4: "r1p2e", 5: "r1p2e", 6: "r1p2e", 7: "r1p2e"}
# rung 1b per-B variant, from the rung-1a in-server read (d5w1: B2 / 3 r2p4, B4 r1p2e, B8 two waves -> stock)
# (B7-8 r1p2e: two waves, but the lab chain is still -22.7 at B8 once the store / q copy are gone; in-server read)
FUSE_BY_B = {1: "r2p4", 2: "r2p4", 3: "r2p4", 4: "r1p2e", 5: "r1p2e", 6: "r1p2e", 7: "r1p2e", 8: "r1p2e"}

_MUST_BE_NONE = ("k", "v", "qv", "rotary_cos", "rotary_sin", "cache_batch_idx", "cache_leftpad", "rotary_seqlens",
                 "q_descale", "k_descale", "v_descale", "attention_chunk", "scheduler_metadata", "sinks", "score_mod",
                 "aux_tensors", "sfq", "sfk", "sfv", "rel_bias", "rel_bias_prep_cache", "mask_mod", "pack_gqa")


def _on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) not in ("", "0")


class _S:
    loaded = set()
    logged = set()
    floaded = set()
    check_seen = False
    steps = 0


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


def _variant(bs):
    v = os.environ.get("D5_ATTN_V", "").strip()
    return v or VARIANT_BY_B.get(bs)


def _key(v):
    from . import attn

    kw = var_kw(v)
    return (QT, GROUP, kw["splits"], attn.use_pdl(), kw["early"], kw["pre"], kw["rows"], kw["parts"])


def _load(v):
    from . import attn

    k = _key(v)
    if k not in _S.loaded:
        attn.module(*k)
        _S.loaded.add(k)
    return k


def _ineligible(kw, ver):
    import torch

    if ver != 4:
        return "not FA4"
    for n in _MUST_BE_NONE:
        if kw.get(n) is not None:
            return f"{n} given"
    if kw.get("causal") or float(kw.get("softcap") or 0.0) != 0.0 or kw.get("return_softmax_lse"):
        return "causal/softcap/lse"
    if kw.get("num_splits") not in (None, 0):
        return "num_splits"
    q, kc, vc = kw.get("q"), kw.get("k_cache"), kw.get("v_cache")
    pt, sl = kw.get("page_table"), kw.get("cache_seqlens")
    if not all(isinstance(t, torch.Tensor) and t.is_cuda for t in (q, kc, vc, pt, sl)):
        return "inputs"
    if q.dtype != torch.bfloat16 or kc.dtype != torch.bfloat16 or vc.dtype != torch.bfloat16:
        return "dtype"
    if q.dim() != 3 or q.shape[2] != 128 or kc.dim() != 4 or vc.dim() != 4 or kc.shape[3] != 128:
        return "layout"
    if q.stride(2) != 1 or kc.stride(3) != 1 or vc.stride(3) != 1 or kc.shape[:3] != vc.shape[:3]:
        return "layout"
    if pt.dtype != torch.int32 or pt.dim() != 2 or pt.stride(1) != 1 or sl.dtype != torch.int32 or sl.dim() != 1:
        return "metadata"
    if q.shape[1] != GROUP * kc.shape[2]:
        return "group size"
    bs = sl.shape[0]
    if kw.get("max_seqlen_q") != QT or q.shape[0] != QT * bs:
        return "query tokens"
    if bs > int(os.environ.get("D5_ATTN_MAX", "8")):
        return "requests above max"
    out = kw.get("out")
    if out is not None and (out.shape != q.shape or out.dtype != q.dtype or out.stride(2) != 1):
        return "out layout"
    win = kw.get("window_size") or (-1, -1)
    if len(win) != 2:
        return "window"
    return None


def _fa_around(original, self_, *args, ver=None, **kwargs):
    import torch

    if args or not _on("D5_ATTN"):
        return original(self_, *args, ver=ver, **kwargs)
    why = _ineligible(kwargs, ver)
    bs = kwargs["cache_seqlens"].shape[0] if why is None else 0
    v = _variant(bs) if why is None else None
    if why is None and v is None:
        why = "B untabled"
    if why is None:
        cap = torch.cuda.is_current_stream_capturing()
        k = _key(v)
        if k not in _S.loaded:
            if cap:
                _log_once(("nocomp", bs, v), "attn B %d %s first seen inside graph capture, not loaded, stock path",
                          bs, v)
                why = "not loaded"
            else:
                _load(v)
    if why is not None:
        _log_once(("stock", why), "attn stock: %s", why)
        return original(self_, *args, ver=ver, **kwargs)
    from . import attn

    q = kwargs["q"]
    scale = kwargs.get("softmax_scale")
    if scale is None:
        scale = q.shape[-1] ** -0.5
    win = kwargs.get("window_size") or (-1, -1)
    cap = torch.cuda.is_current_stream_capturing()
    _log_once(("use", bs, v, cap), "attn B %d engaged %s (%s)", bs, v, "capture" if cap else "eager")
    return attn.attention(q, kwargs["k_cache"], kwargs["v_cache"], kwargs["page_table"], kwargs["cache_seqlens"],
                          float(scale), (int(win[0]), int(win[1])), QT, out=kwargs.get("out"), **var_kw(v))


def _fvariant(bs):
    v = os.environ.get("D5_FUSE_V", "").strip()
    return v or FUSE_BY_B.get(bs)


def _fkey(v):
    from . import attn

    kw = var_kw(v)
    return (QT, GROUP, kw["splits"], attn.use_pdl(), kw["early"], kw["pre"], kw["rows"], kw["parts"])


def _fload(v):
    from . import attn

    k = _fkey(v)
    if k not in _S.floaded:
        attn.module_append(*k)
        _S.floaded.add(k)
    return k


_FE_NAMES = ("q", "k", "v", "layer", "forward_batch", "save_kv_cache", "q_rope", "k_rope", "sinks", "q_descale",
             "k_descale", "v_descale", "score_mod", "aux_tensors", "rel_bias", "rel_bias_event", "return_lse")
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
    for n in ("q_rope", "k_rope", "sinks", "q_descale", "k_descale", "v_descale", "score_mod", "aux_tensors",
              "rel_bias", "rel_bias_event"):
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
    if layer.attn_type not in (mod.AttentionType.ENCODER_ONLY, mod.AttentionType.DECODER_BIDIRECTIONAL):
        return "causal", None
    if float(layer.logit_cap or 0.0) != 0.0:
        return "softcap", None
    if be.local_attn_builder is not None and be.local_attn_builder.applies(layer, md):
        return "local attn", None
    if layer.head_dim != 128 or layer.v_head_dim != 128 or layer.tp_q_head_num != GROUP * layer.tp_k_head_num:
        return "head shape", None
    qp, _, _, kd, vd = be.prepare_paged_mha_query(q, None, None, layer, logical_batch_size=fb.batch_size,
                                                  kv_head_num=layer.tp_k_head_num, is_prefill=True, ver=4)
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
    if not (isinstance(pt, torch.Tensor) and pt.dtype == torch.int32 and pt.dim() == 2 and pt.stride(1) == 1):
        return "page table", None
    if not (isinstance(sl, torch.Tensor) and sl.dtype == torch.int32 and sl.dim() == 1):
        return "seqlens", None
    bs = sl.shape[0]
    T = QT * bs
    if mq != QT or q.shape[0] != T or k.shape[0] != T or v.shape[0] != T:
        return "query tokens", None
    if bs > int(os.environ.get("D5_ATTN_MAX", "8")):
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
        if buf.dim() != 3 or c.dim() != 4 or buf.data_ptr() != c.data_ptr() or c.stride(1) != buf.stride(0) or \
                c.stride(0) != ps * buf.stride(0) or c.stride(2) != buf.stride(1) or c.stride(3) != 1:
            return "cache buffer / paged view mismatch", None
    if not (isinstance(loc, torch.Tensor) and loc.dim() == 1 and loc.shape[0] >= T and loc.stride(0) == 1 and
            loc.dtype in (torch.int32, torch.int64)):
        return "write slots", None
    fo = getattr(fb, "_attn_output", None)
    out = fo.view(-1, layer.tp_q_head_num, layer.v_head_dim) if fo is not None else None
    if out is not None and (out.shape != q3.shape or out.stride(2) != 1):
        return "out layout", None
    return None, dict(q=q3, k=k3, v=v3, kc=kc, vc=vc, pt=pt, sl=sl, kbuf=kbuf, vbuf=vbuf, loc=loc[:T], out=out, bs=bs,
                      window=(int(sw), int(sw)), scale=float(layer.scaling), H=layer.tp_q_head_num)


def _fe_around(original, self_, *args, **kwargs):
    import torch

    if not _on("D5_FUSE"):
        return original(self_, *args, **kwargs)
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
            _log_once(("fnocomp", plan["bs"], v), "fused B %d %s first seen inside graph capture, not loaded, stock path",
                      plan["bs"], v)
            why = "not loaded"
        else:
            _fload(v)
    if why is not None:
        _log_once(("fstock", why), "fused stock: %s", why)
        return original(self_, *args, **kwargs)
    from . import attn

    check = _on("D5_FCHECK")
    if check:
        _S.check_seen = True
    _log_once(("fuse", plan["bs"], v, cap, check), "fused B %d engaged %s (%s)%s", plan["bs"], v,
              "capture" if cap else "eager", " check" if check else "")
    o = attn.attention_append(plan["q"], plan["kc"], plan["vc"], plan["pt"], plan["sl"], plan["k"], plan["v"],
                              plan["kbuf"], plan["vbuf"], plan["loc"], plan["scale"], plan["window"], QT,
                              out=plan["out"], check=check, **var_kw(v))
    return o.view(-1, plan["H"] * 128)


def _step_after(result, self_, *args, **kwargs):
    try:
        _S.steps += 1
        if _S.check_seen and _S.steps % int(os.environ.get("D5_FCHECK_EVERY", "4000")) == 0:
            from . import attn

            for dev, buf in attn._ERR.items():
                c, m = buf.tolist()
                logger.warning("d5 %s: fcheck dev %s steps %d checked %d mismatched %d", VERSION, dev, _S.steps, c, m)
    except Exception:  # noqa: BLE001
        logger.exception("d5: fcheck readout failed")
    return result


def _load_after(result, self_, *args, **kwargs):
    import torch

    try:
        model = getattr(self_, "model", None)
        if model is not None and getattr(self_, "is_draft_worker", False) and "DFlash" in type(model).__name__ \
                and _on("D5_PRE", "1"):
            vs = set(VARIANT_BY_B.values())
            if os.environ.get("D5_ATTN_V", "").strip():
                vs.add(os.environ["D5_ATTN_V"].strip())
            for extra in os.environ.get("D5_ATTN_PRELOAD", "").replace(";", " ").replace(",", " ").split():
                vs.add(extra)
            for v in sorted(vs):
                _load(v)
            fvs = set(FUSE_BY_B.values())
            if os.environ.get("D5_FUSE_V", "").strip():
                fvs.add(os.environ["D5_FUSE_V"].strip())
            for v in sorted(fvs):
                _fload(v)
            from . import attn

            attn.err_buffer(torch.device("cuda", torch.cuda.current_device()))
            logger.warning("d5 %s: draft attn kernels loaded: %s; fused: %s", VERSION, sorted(vs), sorted(fvs))
    except Exception:  # noqa: BLE001
        logger.exception("d5: draft attn preload failed")
        raise
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if not _on("D5"):
        logger.warning("draft5 plugin %s loaded (md5 %s): nothing (D5 unset)", VERSION, _pkg_md5())
        return
    HookRegistry.register("sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend."
                          "flash_attn_with_kvcache", _fa_around, HookType.AROUND)
    HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.load_model", _load_after,
                          HookType.AFTER)
    HookRegistry.register("sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend.forward_extend",
                          _fe_around, HookType.AROUND)
    HookRegistry.register("sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.forward_batch_generation",
                          _step_after, HookType.AFTER)
    logger.warning("draft5 plugin %s loaded (md5 %s): draft attn hooks (D5_ATTN=%s D5_ATTN_V=%s D5_FUSE=%s D5_FUSE_V=%s "
                   "D5_PRE=%s)", VERSION, _pkg_md5(), os.environ.get("D5_ATTN", "0"), os.environ.get("D5_ATTN_V", ""),
                   os.environ.get("D5_FUSE", "0"), os.environ.get("D5_FUSE_V", ""), os.environ.get("D5_PRE", "1"))
