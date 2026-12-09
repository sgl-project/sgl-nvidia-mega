"""dswa (DATTN-2 L1, msfp): the Muse Spark SWA-layer target-verify attention segment as ONE kernel launch.

Served TP8 D verify per sliding-window layer (46 of 62): qkv GEMM -> FusedQKNorm Triton `_qk_rms_norm_fwd_kernel`
(per-head q/k RMS norm + rope + e4m3 Q + FP8 K/V store) -> trtllm-gen FMHA (window 2047, q_len 8) -> norm_gate JIT
-> o_proj.  With DSWA=1 the three middle kernels run as the vendored mega `swa_verify_attn` (m45r, md5 cuh 58d17e49,
py f8d39752; JIT name renamed dswa3_swa_verify_attn in v0.3: early trigger un-gated from PDL) with its qkv= prologue (bitwise = the Triton kernel for the row
count under Triton 3.8.0 fused) and gate= epilogue (bitwise = SGLang norm_gate, weightless); attention arithmetic =
e4m3 P like trtllm-gen, fp32 accumulation order differs (Q2).  KV rows stored by the prologue == Triton's (bitwise).
Engages only when: DSWA=1, SWA rope layer with qk-norm + weightless o-norm + o-gate, target-verify, non-ragged q_len 8,
TRTLLMHAAttnBackend FP8 pool (read buffers == store buffers), DSWA_MIN <= requests <= DSWA_MAX, module preloaded
before any graph capture.  Anything else runs the original forward.  qkv_proj / o_proj calls are the original modules
(m11's dense dispatch hook still applies to both).
Env: DSWA=1 (registers the hook); DSWA_ON (1; read per call: 0 = served path, for mab twins); DSWA_MIN (2) /
     DSWA_MAX (8) requests; per-request-count knob lists (",": request counts):
     DSWA_STAGE (default "1,2,3,4,5,6,7,8"), DSWA_PDL (v0.2 default "1,2,3,4,5": PDL / stage / early trigger at
     B2-5, plain launch at B6-8, from the in-server mab A/Bs d2a1_bkA1 + d2a2_bkA2; "all" = every count),
     DSWA_ET (early trigger under PDL, default "3,4,5,6,7"), DSWA_ETNP (v0.3: early trigger at plain-launch counts,
     default "" = none; the kernel triggers griddepcontrol.launch_dependents right where the dependency wait would be,
     so the PDL-launched o_proj streams its weights under the attention; outputs bitwise = without), DSWA_KVSIDE
     (default "1,2"), DSWA_CFG ("chunk,split,rg" for all).
     DSWA_REF=<n> (read per call; LPG-1 reference arm, numerics only): the SAME eligible calls run the served path with
     the trtllm-gen SWA call under SGLang's SM-count scope _trtllm_decode_sm_count(n) (a different multi-CTA KV split
     of the served kernel = a vetted Q2 reorder); takes precedence over DSWA_ON.
Full layers (v0.4, DATTN-2 L2d; MEGA-12 ng0 contract): DFULL_GATE=1 (read per call; default 0 = v0.3 behaviour, the
     Full-layer forward untouched) runs MuseSpark1xAttention.forward statement for statement on full-attention layers of
     target-verify calls with DFULL_MIN..DFULL_MAX (2..8) requests, arming the fawx module's gate slot (attn1_fawx
     arm_gate: o_gate slice of qkv + the layer's norm_gate eps) right before self.attn; when fawx took it (take_gate) the
     attention output is already y = norm_gate(x, g) (kGate merge, bitwise target) and FusedRMSNormGate is skipped,
     otherwise (tgen16 path / fawx ineligible / kGate not built before capture) the stock norm_gate runs. Needs a fawx
     module with the slot (rel/fawxm_v2c+) and FAWX_PRELOAD_GATE including FAWX_GATE_VEC (e.g. 0,8).
     DFULL_GATE_CHECK=<n> (numerics only, eager calls): the first n calls per request count also run the stock path
     (attention + FusedRMSNormGate) and the kGate path at widths 8 and 16 on the same inputs, plus the kGate fawx call
     replayed from a private CUDA graph; logs "dswa v0.4 full-gate check ..." with bitwise results per width
     (needs FAWX_PRELOAD_GATE=0,8,16).
Logs: "dswa v0.2: hooks registered ...", "dswa v0.2: engaged ..." (first engaged call per process + every 20000),
      "dswa v0.2: reference arm ..." (first DSWA_REF call).
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("dswa")
_VER = "0.4"
TOK = 8


def _env(k, d):
    return os.environ.get(k, d).strip()


def _set(k, d):
    raw = _env(k, d)
    if raw.lower() == "all":
        return None
    return frozenset(int(v) for v in raw.replace("/", ",").split(",") if v.strip())


_st = {"calls": 0, "skip": {}, "preloaded": set()}


def _cfg():
    """Read at every (eager / capture-time) call: mab twins switch os.environ around each capture."""
    c = _env("DSWA_CFG", "")
    return dict(on=_env("DSWA_ON", "1") not in ("", "0", "false", "False"), ref=int(_env("DSWA_REF", "0") or 0),
                mn=int(_env("DSWA_MIN", "2")), mx=int(_env("DSWA_MAX", "8")),
                stage=_set("DSWA_STAGE", "1,2,3,4,5,6,7,8"), pdl=_set("DSWA_PDL", "1,2,3,4,5"),
                et=_set("DSWA_ET", "3,4,5,6,7"), etnp=_set("DSWA_ETNP", ""), kvside=_set("DSWA_KVSIDE", "1,2"),
                config=tuple(int(x) for x in c.split(",")) if c else None)


def _in(s, n):
    return s is None or n in s


def _skip(why):
    _st["skip"][why] = _st["skip"].get(why, 0) + 1
    if _st["skip"][why] == 1:
        logger.info("dswa v%s: call kept on the served path (%s)", _VER, why)


def _knobs(reqs):
    c = _cfg()
    pdl = _in(c["pdl"], reqs)
    et = (_in(c["et"], reqs) and pdl) or (not pdl and c["etnp"] is not None and reqs in c["etnp"])
    return dict(stage=_in(c["stage"], reqs) and pdl, use_pdl=pdl, early_trigger=et,
                kv_side=_in(c["kvside"], reqs), config=c["config"])


def _keys(op, reqs, wl, hq, hkv):
    k = _knobs(reqs)
    qk = op.qk_class(reqs * TOK, hq, hkv)
    c, ks, r = k["config"] or op.cfg(reqs)
    return (c, ks, r, op.cluster_size(wl, c), k["use_pdl"], False, True, qk, True, bool(k["stage"]),
            bool(k["early_trigger"]), False, op.qk_unfused(qk), bool(qk) and bool(k["kv_side"]))


def _preload(op, wl, hq, hkv, device):
    """Build + launch once every module DSWA_MIN..DSWA_MAX uses under the current env (outside any capture)."""
    import torch

    c = _cfg()
    key0 = tuple(_keys(op, n, wl, hq, hkv) for n in range(c["mn"], c["mx"] + 1))
    if key0 in _st["preloaded"] or all(k in op._loaded for k in key0):
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    page = 64
    for reqs in range(c["mn"], c["mx"] + 1):
        m = reqs * TOK
        q = torch.zeros(m, hq, 64, dtype=torch.float8_e4m3fn, device=device)
        pool = torch.zeros(2 * page, hkv * 64, dtype=torch.float8_e4m3fn, device=device)
        table = torch.zeros(reqs, 2, dtype=torch.int32, device=device)
        lens = torch.full((reqs,), TOK, dtype=torch.int32, device=device)
        out = torch.empty(m, hq, 64, dtype=torch.bfloat16, device=device)
        qkv = torch.zeros(m, (2 * hq + 2 * hkv) * 64, dtype=torch.bfloat16, device=device)
        gate = qkv[:, (hq + 2 * hkv) * 64:]
        pos = torch.zeros(m, dtype=torch.int64, device=device)
        cos_sin = torch.zeros(1, 64, dtype=torch.float32, device=device)
        loc = torch.zeros(m, dtype=torch.int64, device=device)  # 0: no store
        op.swa_verify_attn(None, pool, pool, table, lens, wl, page, 1.0, 1.0, out=out, gate=gate, norm_eps=1e-6,
                           qkv=qkv, positions=pos, cos_sin=cos_sin, cache_loc=loc, qk_eps=1e-6, num_q_heads=hq,
                           **_knobs(reqs))
    torch.cuda.current_stream(device).synchronize()
    _st["preloaded"].add(key0)
    logger.info("dswa v%s: preloaded requests %d..%d (wl %d, hq %d, hkv %d)", _VER, c["mn"], c["mx"], wl, hq, hkv)
    return True


_fg = {"calls": 0, "stock": 0, "skip": {}, "check": {}}


def _fg_cfg():
    return dict(on=_env("DFULL_GATE", "0") not in ("", "0", "false", "False"), mn=int(_env("DFULL_MIN", "2")),
                mx=int(_env("DFULL_MAX", "8")), check=int(_env("DFULL_GATE_CHECK", "0") or 0))


def _fg_skip(why):
    _fg["skip"][why] = _fg["skip"].get(why, 0) + 1
    if _fg["skip"][why] == 1:
        logger.info("dswa v%s: full-gate kept the stock norm_gate (%s)", _VER, why)


def _fg_check(self, mod, q, k, v, o_gate, eps, forward_batch, save, reqs, gated):
    """Numerics only (eager): stock (attention + FusedRMSNormGate) vs kGate at widths 8 / 16 on the same inputs, and the
    kGate fawx call replayed from a CUDA graph vs eager."""
    import torch

    raw = self.attn(q, k, v, forward_batch, save_kv_cache=save)
    ref = self._fused_o_norm_gate(raw.clone(), o_gate)
    res = {"default": bool(torch.equal(gated.view_as(ref), ref))}
    for w in (8, 16):
        mod.arm_gate(o_gate, eps, ng_vec=w, record=True)
        o_w = self.attn(q, k, v, forward_batch, save_kv_cache=save)
        if not mod.take_gate():
            res[f"w{w}"] = None
            continue
        res[f"w{w}"] = bool(torch.equal(o_w.view_as(ref), ref))
        res[f"w{w}_maxdiff"] = float((o_w.view_as(ref).float() - ref.float()).abs().max())
        last = mod._GATE.get("last")
        if last is not None and w == mod.gate_vec():
            buf = torch.empty_like(o_w.view(q.shape[0], -1, 64))
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                mod.full_attn_wide(gate=o_gate, norm_eps=eps, ng_vec=w, out=buf, **last)
            torch.cuda.current_stream().wait_stream(s)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, capture_error_mode="thread_local"):
                mod.full_attn_wide(gate=o_gate, norm_eps=eps, ng_vec=w, out=buf, **last)
            buf.zero_()
            gr.replay()
            torch.cuda.current_stream().synchronize()
            res["graph_eq_eager"] = bool(torch.equal(buf.view_as(o_w), o_w))
            del gr
    n = _fg["check"].setdefault(reqs, [0, 0])
    n[0] += 1
    n[1] += int(bool(res["default"]))
    logger.info("dswa v%s full-gate check reqs=%d layer=%d #%d: %s (default width %d; ok %d/%d at this count)", _VER,
                reqs, self.attn.layer_id, n[0], res, mod.gate_vec(), n[1], n[0])


def _fg_fwd(orig, self, positions, hidden_states, forward_batch, fg):
    """L2d on a full-attention layer: the stock forward with the fawx gate slot armed; None = not ours (caller runs on)."""
    import sys
    import torch

    layer = getattr(self, "attn", None)
    if layer is None or not (getattr(layer, "sliding_window_size", -1) is None or layer.sliding_window_size < 0):
        return None  # SWA layer: DSWA's (or the served path)
    m = hidden_states.shape[0]
    if m == 0 or not forward_batch.forward_mode.is_target_verify():
        return None
    reqs = m // TOK
    if m % TOK or reqs < fg["mn"] or reqs > fg["mx"]:
        return None
    mod = sys.modules.get("attn1_fawx")
    if mod is None or not hasattr(mod, "arm_gate"):
        _fg_skip("fawx module absent or without the gate slot"); return None
    if not self.use_o_gate:
        _fg_skip("no o-gate"); return None
    on = self._o_norm_module
    if on is None or getattr(on, "has_weight", True):
        _fg_skip("o-norm absent or weighted"); return None
    eps = float(self._fused_o_norm_gate._eps)
    # MuseSpark1xAttention.forward (muse_spark.py, pinned revisions), statement for statement, gate slot armed
    qkv, _ = self.qkv_proj(hidden_states)
    split_sizes = [self.q_size, self.kv_size, self.kv_size]
    q, k, v, o_gate = qkv.split(split_sizes + [self.q_size], dim=-1)
    fuse_rope = self._fused_qk_norm is not None and self.rotary_emb is not None
    kv_store = (
        self._fused_kv_store(forward_batch)
        if self._fused_qk_norm is not None and (self.rotary_emb is None or fuse_rope)
        else None
    )
    if fuse_rope:
        q, k = self._fused_qk_norm(qkv, positions, self.rotary_emb.cos_sin_cache, kv_store=kv_store)
    elif self._fused_qk_norm is not None:
        q, k = self._fused_qk_norm(qkv, kv_store=kv_store)
    if self.rotary_emb is not None and not fuse_rope:
        q, k = self.rotary_emb(positions, q, k)
    mod.arm_gate(o_gate, eps)
    output = self.attn(q, k, v, forward_batch, save_kv_cache=kv_store is None)
    gated = mod.take_gate()
    if gated:
        _fg["calls"] += 1
        if _fg["calls"] == 1 or _fg["calls"] % 20000 == 0:
            logger.info("dswa v%s: full-gate engaged %d calls (reqs=%d layer=%d capturing=%s width %d), stock %d, "
                        "skips %s", _VER, _fg["calls"], reqs, layer.layer_id, torch.cuda.is_current_stream_capturing(),
                        mod.gate_vec(), _fg["stock"], _fg["skip"])
        if fg["check"] and not torch.cuda.is_current_stream_capturing() and \
                _fg["check"].get(reqs, [0])[0] < fg["check"]:
            try:
                _fg_check(self, mod, q, k, v, o_gate, eps, forward_batch, kv_store is None, reqs, output)
            except Exception as e:  # noqa: BLE001 - a check failure must not take the server down
                logger.warning("dswa v%s full-gate check error %s: %s", _VER, type(e).__name__, str(e)[:200])
    else:
        _fg["stock"] += 1
        output = self._fused_o_norm_gate(output, o_gate)
    output, _ = self.o_proj(output)
    return output


def _fwd_around(orig, self, positions, hidden_states, forward_batch, *args, **kwargs):
    # SGLang 1207: MuseSpark1xAttention.forward(positions, hidden_states, forward_batch, rows=None) (rows: last-layer
    # row select) and, ahead of the 1119 body, glue.run_attention (the Hopper FA3 path; None on the TRT-LLM MHA
    # backend these hooks require). rows None and no other argument = the 1119 call: the 1119 body below; anything
    # else runs the stock 1207 forward.
    rows = args[0] if args else kwargs.get("rows")
    if rows is not None or len(args) > 1 or set(kwargs) - {"rows"}:
        return orig(self, positions, hidden_states, forward_batch, *args, **kwargs)
    return _fwd_around_1119(orig, self, positions, hidden_states, forward_batch)


def _fwd_around_1119(orig, self, positions, hidden_states, forward_batch):
    import torch

    fg = _fg_cfg()
    if fg["on"]:
        try:
            r = _fg_fwd(orig, self, positions, hidden_states, forward_batch, fg)
        except Exception as e:  # noqa: BLE001
            mod = __import__("sys").modules.get("attn1_fawx")
            if mod is not None and hasattr(mod, "take_gate"):
                mod.take_gate()
            _fg_skip(f"error {type(e).__name__}: {str(e)[:120]}")
            r = None
        if r is not None:
            return r
    try:
        ok = _eligible(self, positions, hidden_states, forward_batch)
    except Exception as e:  # noqa: BLE001 - any surprise keeps the served path
        _skip(f"eligibility error {type(e).__name__}: {str(e)[:120]}")
        ok = None
    if ok is None:
        return orig(self, positions, hidden_states, forward_batch)
    backend, kv_store, reqs, eps, qk_eps = ok
    from .ops import swa_verify_attn as op

    layer = self.attn
    hq, d = layer.tp_q_head_num, layer.head_dim
    hkv = kv_store[0].shape[1] // 64
    wl = int(layer.sliding_window_size)
    if not _preload(op, wl, hq, hkv, hidden_states.device):
        _skip("not preloaded before capture")
        return orig(self, positions, hidden_states, forward_batch)
    c = _cfg()
    if c["ref"] > 0:
        from sglang.srt.layers.attention.trtllm_mha_backend import _trtllm_decode_sm_count

        _st["ref"] = _st.get("ref", 0) + 1
        if _st["ref"] == 1:
            logger.info("dswa v%s: reference arm (served path, trtllm-gen SM count %d; reqs=%d layer=%d capturing=%s)",
                        _VER, c["ref"], reqs, self.attn.layer_id, torch.cuda.is_current_stream_capturing())
        with _trtllm_decode_sm_count(c["ref"]):
            return orig(self, positions, hidden_states, forward_batch)
    if not c["on"]:
        return orig(self, positions, hidden_states, forward_batch)
    qkv, _ = self.qkv_proj(hidden_states)
    m = qkv.shape[0]
    if op.qk_class(m, hq, hkv) is None or qkv.stride(-1) != 1 or qkv.data_ptr() % 16 != 0 or qkv.stride(0) % 8 != 0:
        _skip("qkv layout / row count")
        o = qkv  # recompute nothing: fall back by finishing the stock way on this qkv
        return _stock_tail(self, positions, o, forward_batch)
    bmm1, bmm2 = backend._get_bmm_scales(layer)
    md = backend.forward_metadata
    out = torch.empty(m, hq * d, dtype=torch.bfloat16, device=qkv.device)
    loc = kv_store[2][:m]
    if not loc.is_contiguous():
        loc = loc.contiguous()
    gate = qkv[:, (hq + 2 * hkv) * d:]
    op.swa_verify_attn(None, kv_store[0], kv_store[1], backend._get_layer_page_table(layer, forward_batch),
                       md.cache_seqlens_int32[:reqs], wl, backend.page_size, bmm1, bmm2, out=out.view(m, hq, d),
                       gate=gate, norm_eps=eps, qkv=qkv, positions=positions, cos_sin=self.rotary_emb.cos_sin_cache,
                       cache_loc=loc, qk_eps=qk_eps, num_q_heads=hq, **_knobs(reqs))
    _st["calls"] += 1
    if _st["calls"] == 1 or _st["calls"] % 20000 == 0:
        logger.info("dswa v%s: engaged %d calls (reqs=%d layer=%d capturing=%s knobs=%s), skips %s", _VER,
                    _st["calls"], reqs, layer.layer_id, torch.cuda.is_current_stream_capturing(), _knobs(reqs),
                    _st["skip"])
    output, _ = self.o_proj(out)
    return output


def _stock_tail(self, positions, qkv, forward_batch):
    """The original forward from the qkv projection output on (same calls as MuseSpark1xAttention.forward)."""
    split_sizes = [self.q_size, self.kv_size, self.kv_size]
    q, k, v, o_gate = qkv.split(split_sizes + [self.q_size], dim=-1)
    kv_store = self._fused_kv_store(forward_batch)
    q, k = self._fused_qk_norm(qkv, positions, self.rotary_emb.cos_sin_cache, kv_store=kv_store)
    output = self.attn(q, k, v, forward_batch, save_kv_cache=kv_store is None)
    output = self._fused_o_norm_gate(output, o_gate)
    output, _ = self.o_proj(output)
    return output


def _eligible(self, positions, hidden_states, forward_batch):
    """(backend, kv_store, reqs, norm_gate eps, qk eps) when the fused segment takes this call, else None."""
    import torch
    from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
    from sglang.srt.model_executor.forward_context import get_attn_backend

    c = _cfg()
    layer = getattr(self, "attn", None)
    if layer is None or getattr(layer, "sliding_window_size", -1) is None or layer.sliding_window_size < 0:
        return None  # full-attention layer: not ours (silently)
    fm = forward_batch.forward_mode
    if not fm.is_target_verify():
        return None
    m = hidden_states.shape[0]
    if m == 0 or m % TOK:
        _skip("rows not a multiple of 8"); return None
    reqs = m // TOK
    if reqs < c["mn"] or reqs > c["mx"]:
        if reqs > c["mx"]:
            _skip(f"requests {reqs} above DSWA_MAX {c['mx']}")
        return None
    if self.rotary_emb is None or self._fused_qk_norm is None or not self.use_o_gate:
        _skip("layer without rope / qk-norm / o-gate"); return None
    on = self._o_norm_module
    if on is None or getattr(on, "has_weight", True):
        _skip("o-norm absent or weighted"); return None
    backend = get_attn_backend()
    if not isinstance(backend, TRTLLMHAAttnBackend):
        _skip("backend"); return None
    md = backend.forward_metadata
    if getattr(md, "is_ragged_verify", False) or getattr(md, "max_seq_len_q", TOK) != TOK:
        _skip("ragged / q_len != 8 verify"); return None
    kv_store = self._fused_kv_store(forward_batch)
    if kv_store is None or kv_store[0].dtype != torch.float8_e4m3fn:
        _skip("no fused FP8 kv store"); return None
    k_read, v_read = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    if k_read.data_ptr() != kv_store[0].data_ptr() or v_read.data_ptr() != kv_store[1].data_ptr():
        _skip("read buffers != store buffers"); return None
    if not (kv_store[0].is_contiguous() and kv_store[1].is_contiguous() and kv_store[2].dtype == torch.int64
            and kv_store[2].shape[0] >= m):
        _skip("pool / cache_loc layout"); return None
    cs = self.rotary_emb.cos_sin_cache
    if not (positions is not None and positions.dtype == torch.int64 and positions.is_contiguous()
            and positions.shape[0] == m and cs.dtype == torch.float32 and cs.is_contiguous() and cs.shape[-1] == 64
            and cs.data_ptr() % 16 == 0):
        _skip("positions / cos_sin"); return None
    if layer.head_dim != 64 or layer.tp_q_head_num != 8 * (kv_store[0].shape[1] // 64):
        _skip("head shape"); return None
    from .ops import swa_verify_attn as op

    if op.qk_arith() is None:
        _skip("Triton release not validated for the bitwise prologue"); return None
    if not op.supported(layer.tp_q_head_num, kv_store[0].shape[1] // 64, 64, int(layer.sliding_window_size)):
        _skip("op unsupported shape"); return None
    if backend.data_type != torch.float8_e4m3fn:
        _skip("backend dtype"); return None
    eps = float(self._fused_o_norm_gate._eps)
    qk_eps = float(self._fused_qk_norm._eps)
    return backend, kv_store, reqs, eps, qk_eps


def register():
    if _env("DSWA", "0") in ("", "0", "false", "False"):
        logger.info("dswa plugin v%s: DSWA=0, inert", _VER)
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register("sglang.srt.models.muse_spark.MuseSpark1xAttention.forward", _fwd_around, HookType.AROUND)
    logger.info("dswa plugin v%s: hooks registered (%s; full-gate %s)", _VER, _cfg(), _fg_cfg())
