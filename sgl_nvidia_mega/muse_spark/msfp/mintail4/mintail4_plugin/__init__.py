"""mintail4 (MINTAIL-4, msfp): two small-M BF16 GEMM routing levers for the TEP16 B1 DFLASH step, as an SGLang general
plugin (``sglang.srt.plugins`` entry point mintail4). Both act only while a CUDA graph is being captured (or warmed up
inside the capture scope), on M <= 16 rows, so eager / prefill / extend paths are untouched.

D1  draft GEMM tactic pin (MT4_D1=1). AROUND unquant._bf16_low_m_autotune: under capture, the stock path sends every
    bias-free M <= 16 BF16 GEMM to flashinfer mm_bf16(backend="cute-dsl") with the autotuner's pick (in-server the
    DFlash2 draft layers run 42.7 us/layer there vs 31.9 at the warp split-K default tactics, MINTAIL-3 s12.4). For
    the (n, k) in MT4_D1_SHAPES (default: the five TEP16 draft layer shapes) the hook runs
    flashinfer warp split-K run_warp_splitk_dense with WS.default_tactic(m, n, k) instead. Draft-only (the target's
    linear layers are NVFP4 or inside verify_mk), Q2 at worst (different split-K order, same BF16 in / FP32 acc / BF16
    out); rejection sampling keeps the target distribution whatever the draft computes.
D4  target LM head (MT4_D4=1). AROUND LogitsProcessor._compute_lm_head: the stock plain-weight path is
    torch.matmul (cuBLAS, 54-55 us at (8, 12628, 8192) in-server). Under capture with M <= 16, a BF16 weight, BF16
    hidden states, no bias / LoRA / quant head / fp32 head flags, it calls unquant._bf16_low_m_autotune(h, W, None,
    out) = the kernel the DFLASH draft candidate head already runs on the same shard (33.5 us in-server). Same dtypes
    (BF16 in, FP32 accumulate, BF16 logits, later cast to FP32 by the stock softcap gather): Q2 (accumulation order).
    In autotune (tuning) mode it lets that function profile the shape, then returns the stock result.

MT4_SPAN=1 (dev; in-server device spans, both arms alike): timing events (external, captured into the graph) around
    the target LM head call and around DFlashDraftModel.forward (the 5 draft layers, where D1's GEMMs run); one sample
    per step when the events have completed; TP0 logs "mintail4 span <name> n=.. med=.. p10=.. p90=.. mean=.." (us)
    every MT4_SPAN_EVERY (400) samples. Adds 2 event nodes per region to the graphs (same in every arm).
MT4_CHECK=1 (dev; numerics on captured real inputs): every hooked call ALSO runs the stock kernel into a scratch output
    inside the same graph, the SERVED output is the stock one, and device counters accumulate per class
    (d1:<n>x<k>, d4): elements compared, elements whose BF16 bits differ, max |diff|, max |ref|. TP0 logs
    "mintail4 check ..." every MT4_LOG_S (60) s (one D2H read per log).
Logs: "mintail4 plugin v0.2: hooks registered (...)" at load; once per key and rank at capture:
    "mintail4 d1: pinned m=8 n=.. k=.. tactic=.. (tp rank r)" and "mintail4 d4: lm head m=8 n=.. k=.. -> cute-dsl
    (tp rank r)"; TP0 "mintail4 stats d1_calls=.. d4_calls=.. fallbacks=.." with the check line.
Fallbacks (counted, stock path): not compiled yet while stream-capturing (warp split-K JIT never runs inside a
    capture), a tactic error, non-contiguous / non-BF16 operands, bias.
"""
from __future__ import annotations

import logging
import os
import threading
import time

logger = logging.getLogger("mintail4")

_DEF_SHAPES = "2048x8192,768x8192,8192x512,3584x8192,8192x1792"
_st = {"tac": {}, "compiled": set(), "bad": set(), "logged": set(), "n_d1": 0, "n_d4": 0, "fb": {}, "chk": {}, "t_log": 0.0,
       "lock": threading.Lock(), "spans": {}}


def _env(name, default="0"):
    return os.environ.get(name, default).strip()


def _on(name, default="0"):
    return _env(name, default) not in ("", "0", "false", "False")


def _shapes():
    out = set()
    for s in _env("MT4_D1_SHAPES", _DEF_SHAPES).split(","):
        if s.strip():
            n, k = s.lower().split("x")
            out.add((int(n), int(k)))
    return out


_D1 = _on("MT4_D1")
_D4 = _on("MT4_D4")
_CHECK = _on("MT4_CHECK")
_SPAN = _on("MT4_SPAN")
_PIN = _shapes()
_MAXM = 16
_D4_FP32 = _env("MT4_D4_FP32", "sk32") or None  # FP32-output head kernel for Muse (FP32 logits); '' = none
_D4_TAC = {8: _env("MT4_D4_TAC8", "128,8,4,6"), 16: _env("MT4_D4_TAC16", "64,16,4,6")}  # cluster split-K 4: more accurate than stock vs FP64 (lab)


def _rank():
    try:
        from sglang.srt.runtime_context import get_parallel
        return get_parallel().tp_group.rank_in_group
    except Exception:
        return 0


def _log_once(key, msg, *a):
    if key not in _st["logged"]:
        _st["logged"].add(key)
        logger.warning(msg, *a)


def _fb(why):
    _st["fb"][why] = _st["fb"].get(why, 0) + 1


def _capturing():
    import torch
    return torch.cuda.is_current_stream_capturing()


def _in_capture_scope(x):
    import torch
    from sglang.srt.layers.quantization import unquant as U
    return (torch.compiler.is_compiling() or U.get_is_capture_mode() or U.is_in_prefill_graph_scope()
            or (x.is_cuda and torch.cuda.is_current_stream_capturing()))


# ------------------------------------------------------------------------------------------------ check counters
def _chk_buf(cls, dev):
    import torch
    b = _st["chk"].get(cls)
    if b is None:
        # [compared, bits_differ] int64 ; [max_abs_diff, max_abs_ref] fp32
        b = (torch.zeros(2, dtype=torch.int64, device=dev), torch.zeros(2, dtype=torch.float32, device=dev))
        _st["chk"][cls] = b
    return b


def _check(cls, ref, alt):
    import torch
    cnt, mx = _chk_buf(cls, ref.device)
    r, a = ref.reshape(-1), alt.reshape(-1)
    iv = torch.int32 if r.dtype == torch.float32 else torch.int16
    cnt[0].add_(r.numel())
    cnt[1].add_((r.view(iv) != a.view(iv)).sum())
    d = (r.float() - a.float()).abs().max()
    mx[0].copy_(torch.maximum(mx[0], d))
    mx[1].copy_(torch.maximum(mx[1], r.float().abs().max()))


def _maybe_log():
    now = time.time()
    if now - _st["t_log"] < float(_env("MT4_LOG_S", "60")):
        return
    _st["t_log"] = now
    if _rank() != 0:
        return
    chk = []
    for cls, (cnt, mx) in sorted(_st["chk"].items()):
        c, m = cnt.tolist(), mx.tolist()
        chk.append(f"{cls}:n={c[0]} diff={c[1]} maxd={m[0]:.4g} maxref={m[1]:.4g}")
    sp = " ".join(f"{n}:armed={int(v.armed)},rows={len(v.rows)},nq={getattr(v, 'nq', 0)},ne={getattr(v, 'ne', 0)}"
                  for n, v in sorted(_st["spans"].items()))
    logger.warning("mintail4 stats d1_calls=%d d4_calls=%d fallbacks=%s%s%s", _st["n_d1"], _st["n_d4"],
                   dict(sorted(_st["fb"].items())), (" check " + " ".join(chk)) if chk else "",
                   (" spans " + sp) if sp else "")


# ------------------------------------------------------------------------------------------------ device spans
class _Span:
    def __init__(self, name):
        import torch
        self.name = name
        self.e0 = torch.cuda.Event(enable_timing=True, external=True)
        self.e1 = torch.cuda.Event(enable_timing=True, external=True)
        self.rows = []
        self.armed = False


def _span(name):
    sp = _st["spans"].get(name)
    if sp is None:
        sp = _st["spans"][name] = _Span(name)
    return sp


def _span_poll():
    every = int(_env("MT4_SPAN_EVERY", "400"))
    for sp in _st["spans"].values():
        if not sp.armed:
            continue
        try:
            if not sp.e1.query():
                sp.nq = getattr(sp, "nq", 0) + 1
                continue
            sp.rows.append(sp.e0.elapsed_time(sp.e1) * 1e3)
        except Exception as e:  # noqa: BLE001  (an event re-recorded by a replay in flight)
            sp.ne = getattr(sp, "ne", 0) + 1
            _log_once(("spanerr", sp.name), "mintail4 span %s: poll error %r (logged once)", sp.name, e)
            continue
        if len(sp.rows) >= every:
            v = sorted(sp.rows)
            sp.rows = []
            if _rank() == 0:
                q = lambda f: v[min(len(v) - 1, int(f * len(v)))]
                logger.warning("mintail4 span %s n=%d med=%.2f p10=%.2f p90=%.2f mean=%.2f t=%.3f", sp.name, len(v),
                               q(0.5), q(0.1), q(0.9), sum(v) / len(v), time.time())


def _spanned(name, fn):
    if not (_SPAN and _capturing()):
        return fn()
    sp = _span(name)
    sp.e0.record()
    r = fn()
    sp.e1.record()
    sp.armed = True
    return r


def _draft_fwd_around(original, *args, **kwargs):
    return _spanned("draft_fwd", lambda: original(*args, **kwargs))


# ------------------------------------------------------------------------------------------------ D1 tactic pin
def _ws():
    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as WS
    return WS


def _tactic(m, n, k):
    key = (m, n, k)
    t = _st["tac"].get(key)
    if t is None:
        t = _ws().default_tactic(m, n, k)
        _st["tac"][key] = t
    return t


def _run_ws(x2, weight, out, m, n, k):
    _ws().run_warp_splitk_dense(x2, weight.T, out, True, _tactic(m, n, k), None)


def _compile(x2, weight, m, n, k):
    import torch
    key = (m, n, k)
    if key in _st["bad"]:
        return False
    try:
        scratch = torch.empty((m, n), dtype=torch.bfloat16, device=x2.device)
        _run_ws(x2, weight, scratch, m, n, k)
        torch.cuda.synchronize()
        _st["compiled"].add(key)
        return True
    except Exception as e:  # noqa: BLE001
        _st["bad"].add(key)
        _fb("tactic_error")
        _log_once(("d1err", key), "mintail4 d1: warp split-K failed for m=%d n=%d k=%d: %r; stock", m, n, k, e)
        return False


def _lowm_around(original, x, weight, bias=None, out=None, *args, **kwargs):
    if not _D1 or args or kwargs or bias is not None:
        return original(x, weight, bias, out, *args, **kwargs)
    import torch
    k = x.shape[-1]
    m = x.numel() // k if k else 0
    n = weight.shape[0] if weight.dim() == 2 else -1
    if (n, k) not in _PIN or not 0 < m <= _MAXM:
        return original(x, weight, bias, out)
    if not _in_capture_scope(x):  # eager (warmup / autotune passes): JIT the pinned kernel once, serve stock
        if (m, n, k) not in _st["compiled"] and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() \
                and weight.dtype == torch.bfloat16 and weight.is_contiguous():
            _compile(x.view(m, k), weight, m, n, k)
        return original(x, weight, bias, out)
    if not (x.is_cuda and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16 and x.is_contiguous()
            and weight.is_contiguous() and weight.shape[1] == k
            and (out is None or (out.dtype == torch.bfloat16 and out.is_contiguous() and out.numel() == m * n))):
        _fb("layout")
        return original(x, weight, bias, out)
    key = (m, n, k)
    x2 = x.view(m, k)
    if key not in _st["compiled"]:
        if _capturing():  # never JIT inside a stream capture: stock for this call
            _fb("uncompiled_in_capture")
            return original(x, weight, bias, out)
        if not _compile(x2, weight, m, n, k):
            return original(x, weight, bias, out)
    if _CHECK:
        ref = original(x, weight, bias, out)
        if ref is None:
            _fb("d1_check_ref_none")
            return None
        alt = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _run_ws(x2, weight, alt, m, n, k)
        _check(f"d1:{n}x{k}", ref.reshape(m, n), alt)
        _st["n_d1"] += 1
        return ref
    o = out.view(m, n) if out is not None else torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _run_ws(x2, weight, o, m, n, k)
    _st["n_d1"] += 1
    if _capturing():
        _log_once(("d1", key), "mintail4 d1: pinned m=%d n=%d k=%d tactic=%s (tp rank %d)", m, n, k,
                  _tactic(m, n, k), _rank())
    return o.view(*x.shape[:-1], n)


# ------------------------------------------------------------------------------------------------ D4 LM head
def _lmh_around(original, self, hidden_states, lm_head, embedding_bias=None, *args, **kwargs):
    m = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    if _SPAN and 0 < m <= _MAXM:
        return _spanned("lmh", lambda: _lmh(original, self, hidden_states, lm_head, embedding_bias, *args, **kwargs))
    return _lmh(original, self, hidden_states, lm_head, embedding_bias, *args, **kwargs)


def _lmh(original, self, hidden_states, lm_head, embedding_bias=None, *args, **kwargs):
    if not _D4 or args or set(kwargs) - {"out"}:
        return original(self, hidden_states, lm_head, embedding_bias, *args, **kwargs)
    import torch
    from sglang.srt.layers import logits_processor as LP
    from sglang.srt.layers.quantization import unquant as U
    out = kwargs.get("out")
    h = hidden_states
    w = getattr(lm_head, "weight", None)
    if (w is not None and w.dtype == torch.bfloat16 and h.dtype in (torch.float32, torch.float16) and h.dim() == 2
            and 0 < h.shape[0] <= _MAXM):
        h = h.to(torch.bfloat16)  # = the stock path's lhs = hidden_states.to(lm_head.weight.dtype)
    ok = (embedding_bias is None and w is not None and h.is_cuda and h.dim() == 2 and 0 < h.shape[0] <= _MAXM
          and h.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and w.dim() == 2 and h.shape[1] == w.shape[1]
          and h.is_contiguous() and w.is_contiguous()
          and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
          and not LP.should_apply_lm_head_quant_method(lm_head, getattr(lm_head, "quant_method", None))
          and not getattr(self, "use_fp32_lm_head", False) and not getattr(self, "use_fp32_lm_head_output", False)
          and getattr(self, "rl_on_policy_target", None) is None
          # p1207: MuseSpark1xLogitsProcessor may fold logit_scale into its GEMM (lm_scale as the addmm alpha, and
          # logit_scale set to None) when SGLANG_MUSE_SPARK_HOPPER_KERNELS runs on Hopper; this head computes no
          # scale, so keep the stock path there (None on Blackwell).
          and getattr(self, "lm_scale", None) is None)
    if _env("MT4_DEBUG", "1") != "0" and h.dim() == 2 and h.shape[0] <= 64:
        _log_once(("d4dbg", h.shape[0], bool(ok), _capturing()), "mintail4 d4 dbg: m=%d ok=%s capturing=%s scope=%s h=%s/%s "
                  "w=%s/%s bias=%s lora=%s quant=%s fp32=%s/%s rl=%s mm=%s out=%s (tp rank %d)", h.shape[0], ok,
                  _capturing(), _in_capture_scope(h) if h.is_cuda else None, hidden_states.dtype, h.is_contiguous(),
                  None if w is None else (w.dtype, tuple(w.shape)), None if w is None else w.is_contiguous(),
                  embedding_bias is not None, hasattr(lm_head, "set_lora"),
                  type(getattr(lm_head, "quant_method", None)).__name__, getattr(self, "use_fp32_lm_head", None),
                  getattr(self, "use_fp32_lm_head_output", None), getattr(self, "rl_on_policy_target", None),
                  U._mm_bf16 is not None, None if out is None else (out.dtype, tuple(out.shape)), _rank())
    if ok and getattr(self, "use_fp32_output", False):
        if _D4_FP32 is None:
            _fb("d4_fp32_out_no_kernel")  # Muse: torch.mm(..., out_dtype=fp32); a BF16-out head would cut precision
            ok = False
        else:
            return _lmh32(original, self, hidden_states, lm_head, embedding_bias, h, w, kwargs)
    if not ok or U._mm_bf16 is None:
        return original(self, hidden_states, lm_head, embedding_bias, **kwargs)
    m, n, k = h.shape[0], w.shape[0], w.shape[1]
    tuning = U._flashinfer_autotuner is not None and U._flashinfer_autotuner.is_tuning_mode
    if not _in_capture_scope(h):
        if tuning:  # let the autotuner profile this shape (returns None outside capture), then stock
            U._bf16_low_m_autotune(h, w, None)
        return original(self, hidden_states, lm_head, embedding_bias, **kwargs)
    o = out if (out is not None and out.dtype == torch.bfloat16 and out.is_contiguous()
                and tuple(out.shape) == (m, n)) else None
    if _CHECK:
        ref = original(self, hidden_states, lm_head, embedding_bias, **kwargs)
        alt = U._bf16_low_m_autotune(h, w, None, out=torch.empty((m, n), dtype=torch.bfloat16, device=h.device))
        if alt is None or ref.dtype != torch.bfloat16:
            _fb("d4_check_skip")
            return ref
        _check("d4", ref.reshape(m, n), alt.reshape(m, n))
        _st["n_d4"] += 1
        return ref
    r = U._bf16_low_m_autotune(h, w, None, out=o)
    if r is None:
        _fb("d4_not_taken")
        return original(self, hidden_states, lm_head, embedding_bias, **kwargs)
    _st["n_d4"] += 1
    if _capturing():
        _log_once(("d4", m, n, k), "mintail4 d4: lm head m=%d n=%d k=%d -> cute-dsl (tp rank %d)", m, n, k, _rank())
    return r


def _sk32_tac(m):
    from sgl_nvidia_mega.muse_spark.msfp.mintail4.mt4lib import sk32
    return sk32.tactic(_D4_TAC[8] if m <= 8 else _D4_TAC[16])


def _lmh32(original, self, hidden_states, lm_head, embedding_bias, h, w, kwargs):
    """D4' (Muse FP32 logits): the sm100 cluster split-K BF16 GEMM compiled with an FP32 C (mt4lib.sk32), same FP32
    output dtype as the stock torch.mm(h.bf16, W.T, out_dtype=fp32). Eager calls compile it once and serve stock."""
    import torch
    from sgl_nvidia_mega.muse_spark.msfp.mintail4.mt4lib import sk32
    out = kwargs.get("out")
    m, n, k = h.shape[0], w.shape[0], w.shape[1]
    key = ("d4f", m, n, k)
    if key not in _st["compiled"] and key not in _st["bad"] and not _capturing():
        # eager (warmup, inside or outside the capture scope): JIT sk32 once; never inside a stream capture
        try:
            scratch = torch.empty((m, n), dtype=torch.float32, device=h.device)
            sk32.run(h, w.T, scratch, True, _sk32_tac(m))
            torch.cuda.synchronize()
            _st["compiled"].add(key)
        except Exception as e:  # noqa: BLE001
            _st["bad"].add(key)
            _fb("d4f_error")
            _log_once(("d4ferr", key), "mintail4 d4f: sk32 failed m=%d n=%d k=%d: %r; stock", m, n, k, e)
    if not _in_capture_scope(h):
        return original(self, hidden_states, lm_head, embedding_bias, **kwargs)
    if key not in _st["compiled"]:
        _fb("d4f_uncompiled_in_capture")
        return original(self, hidden_states, lm_head, embedding_bias, **kwargs)
    o = out if (out is not None and out.dtype == torch.float32 and out.is_contiguous()
                and tuple(out.shape) == (m, n)) else None
    if _CHECK:
        ref = original(self, hidden_states, lm_head, embedding_bias, **kwargs)
        alt = torch.empty((m, n), dtype=torch.float32, device=h.device)
        sk32.run(h, w.T, alt, True, _sk32_tac(m), validate=False)
        if ref.dtype != torch.float32:
            _fb("d4f_check_skip")
            return ref
        _check("d4f", ref.reshape(m, n), alt)
        _st["n_d4"] += 1
        return ref
    if o is None:
        o = torch.empty((m, n), dtype=torch.float32, device=h.device)
    sk32.run(h, w.T, o, True, _sk32_tac(m), validate=False)
    _st["n_d4"] += 1
    if _capturing():
        _log_once(("d4f", m, n, k), "mintail4 d4f: lm head m=%d n=%d k=%d -> sk32 fp32-out tactic %s (tp rank %d)",
                  m, n, k, _sk32_tac(m), _rank())
    if embedding_bias is not None:
        return o + embedding_bias
    return o


def _fbg_around(original, *args, **kwargs):
    if _SPAN:
        _span_poll()
    res = original(*args, **kwargs)
    try:
        if _SPAN:
            _span_poll()
        _maybe_log()
    except Exception as e:  # noqa: BLE001
        _log_once("logerr", "mintail4: stats log failed: %r", e)
    return res


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    if _D1:
        HookRegistry.register("sglang.srt.layers.quantization.unquant._bf16_low_m_autotune", _lowm_around,
                              HookType.AROUND)
    if _D4 or _SPAN:
        # Muse Spark overrides _compute_lm_head (MuseSpark1xLogitsProcessor: torch.mm(h.bf16, W.T, out_dtype=fp32)),
        # so the base-class hook never fires for this model; hook both.
        for tgt in ("sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head",
                    "sglang.srt.models.muse_spark.MuseSpark1xLogitsProcessor._compute_lm_head"):
            HookRegistry.register(tgt, _lmh_around, HookType.AROUND)
    if _SPAN:
        HookRegistry.register("sglang.srt.models.dflash.DFlashDraftModel.forward", _draft_fwd_around, HookType.AROUND)
    if _D1 or _D4 or _SPAN:
        HookRegistry.register("sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.forward_batch_generation",
                              _fbg_around, HookType.AROUND)
    logger.warning("mintail4 plugin v0.3: hooks registered (MT4_D1=%s MT4_D4=%s MT4_D4_FP32=%s MT4_CHECK=%s MT4_SPAN=%s shapes=%s)",
                   int(_D1), int(_D4), _D4_FP32, int(_CHECK), int(_SPAN), sorted(_PIN) if _D1 else "-")
    logger.warning("mintail4 p1207: stock head whenever the processor carries an lm_scale (1207 Hopper path)")
