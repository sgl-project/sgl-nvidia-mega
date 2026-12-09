"""DMOE-6 SGLang general plugin (SGLang 1119 / 6b374a55): TP8 D routed-MoE stage, lever E1-R v2e (in-kernel routing
and early start of the persistent NVFP4 expert kernel, package ``dmoe6_pe``).

Where it acts. On a verify_mk D with RWP serving the step (``MUSE_VR_RWP=1``, mode 1, no check) and m9's RK-TC router with
RK-PUB ready words (``M9_RK=tc M9_RK_PUB=1``, rel/m9v8), for ``DMOE6_E1R_ROWS`` rows (16..32, B2-B4) it wraps
``MuseSpark1xMoE._forward_experts`` (AROUND) and runs the layer's routed-MoE stage as:

    main: router input (the caller's, else an fp32 copy) | fork | expert input (gemm_ag, as stock)
          fp4 quant (``dmoe6_pe.fp4_gate``: stock norm_fp4_quant bytes; PDL trigger moved to right after its wait, plus
          one gate CTA that holds the trigger until the router has completed: RK-PUB ready words == ctl[0])
          -> persistent experts, PDL dependent (``logits_call(route=3)``: polls route_pub's tagged ids, places on the
             RWP two-window ring in-kernel (mode 1, bitwise rwp.place_), FC1 + SwiGLU/quant + FC2)
    side: RK-TC router logits (m9, publishes ready words) -> route_pub (PDL dependent: route_warp's top-8 bitwise,
          BF16 weights + tagged ids, small CTAs that co-reside with the expert kernel)
    main: join | SGLang's fused finalize + AR (``_finalize_deferred_output``), unchanged.

It replaces route_warp, RWP's place_ (and its census atomics), m9's side populate and the trtllm-gen / dmoe5 expert call
for those layers. Without RK-PUB words at this (layer, T) (``m9_plugin.pub.engaged``) the gate waits on the tagged ids
instead (mode 1: safe, slower). Every other call (other rows, RWP off, prefill, SP, split2 router, experts capturer, no
window) goes to the original.

Numerics: Q1. Ids, weights and FC2 rows bitwise the served chain (lab chain_test on INSITU-1 live routing, B2/B3/B4, with
and without padded rows; graph == eager); the fp4 bytes are the stock kernel's. ``DMOE6_E1R_CHECK=1`` re-checks eager
calls in-server against the original path (output bitwise).

Env (read at call time, so mab twins can A/B it):
  DMOE6_E1R=1            engage (default 0)
  DMOE6_E1R_ROWS=lo,hi   rows served (default 16,32)
  DMOE6_E1R_FETCH=<n>    interleaved fetch k-blocks (default 1, as dmoe5 pe_v1)
  DMOE6_E1R_PRE=1        compile on eligible eager calls even when not engaged (mab arms: nothing compiles under capture)
  DMOE6_E1R_CHECK=1      eager engaged calls also run the original path and compare the output bitwise (not timed)
  DMOE6_E1R_GATE=2|1     gate mode when RK-PUB is engaged (default 2: router done; 1: ids published)
Timeouts: the expert kernel's tag poll and the gate are bounded (2 ms) and counted per device (ready / tag / gate);
a daemon thread copies the counters on its own stream every DMOE6_E1R_LOG_S seconds [30] (no sync of the serving
stream) and logs them with the call count; eager calls log them too.
"""
from __future__ import annotations

import logging
import math
import os
import struct
import sys
import threading
import time

logger = logging.getLogger("dmoe6_plugin")

TOP_K, WINDOW, H, EXPERTS = 8, 64, 4096, 256
VERSION = "e1r_v3w"
_RWP_MOD = "sgl_nvidia_mega.muse_spark.sm103.verify_mk.rwp"


def _on(name, default="0"):
    return os.environ.get(name, default) not in ("", "0")


class _State:
    def __init__(self):
        self.pe = None
        self.ready = set()  # (device, fetch)
        self.logged = set()
        self.lock = threading.Lock()
        self.n_e1r = 0
        self.n_ok = 0
        self.n_bad = 0
        self.last_log = 0.0
        self.pub = None


_S = _State()


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("dmoe6: " + msg, *a)


def _rows():
    lo, _, hi = (os.environ.get("DMOE6_E1R_ROWS", "") or "16,32").partition(",")
    return max(int(lo), 9), min(int(hi), 32)


def _fetch():
    return int(os.environ.get("DMOE6_E1R_FETCH", "1") or 0)


def _f32(v):
    return struct.pack("f", float(v))


def _pub():
    if _S.pub is None:
        try:
            from sgl_nvidia_mega.muse_spark.msfp.m9.m9_plugin import pub

            _S.pub = pub
        except Exception:  # noqa: BLE001
            _S.pub = False
    return _S.pub or None


def _win(ex):
    """RWP's window namespace (w13 / sf13 / w2 / sf2 / alpha1 / scale_c / alpha2 / in_quant) of this layer's experts."""
    win = getattr(ex, "_dmoe6_win", None)
    if win is not None:
        return win
    for c in getattr(getattr(ex, "forward", None), "__closure__", None) or ():
        try:
            v = c.cell_contents
        except ValueError:
            continue
        if type(v).__name__ == "SimpleNamespace" and all(hasattr(v, k) for k in ("w13", "sf13", "w2", "sf2", "alpha1",
                                                                                 "scale_c", "alpha2", "in_quant")):
            if v.w13.shape[0] == WINDOW:
                ex._dmoe6_win = v
                return v
    return None


def _refuse(why, t):
    _log_once(("refuse", why, t), "E1-R not engaged at T=%s: %s (original path)", t, why)
    return None


def _eligible(self, hidden_states, router_input, kw):
    """(T, win, base routing op, rwp STATE) when E1-R can serve this call, else None (the original runs).

    ``router_input`` is the caller's router input (the verify_mk attention boundary's fused norm-residual passes it);
    E1-R feeds it to the router exactly as the stock path does (None: the stock fallback, ``hidden_states.float()``)."""
    import torch

    if not isinstance(hidden_states, torch.Tensor) or hidden_states.dim() != 2:
        return None
    t = hidden_states.shape[0]
    lo, hi = _rows()
    if not (lo <= t <= hi):
        return None
    if set(kw) - {"ar_workspace"}:
        return _refuse(f"unexpected kwargs {sorted(set(kw) - {'ar_workspace'})}", t)
    if router_input is not None and (not isinstance(router_input, torch.Tensor) or router_input.dim() != 2
                                     or router_input.shape[0] != t or not router_input.is_contiguous()):
        return _refuse(f"router_input {getattr(router_input, 'shape', None)} not a contiguous [T, H] tensor", t)
    rwp = sys.modules.get(_RWP_MOD)
    st = getattr(rwp, "STATE", None)
    if st is None or not getattr(st, "installed", False):
        return _refuse("no installed verify_mk rwp STATE", t)
    if not getattr(st, "on", False):
        return None  # RWP does not serve this forward (e.g. not a target-verify forward of its rows)
    if int(getattr(st, "mode_host", -1)) != 1 or getattr(st, "check", False):
        _log_once(("rwpmode", getattr(st, "mode_host", None)), "RWP mode %s / check %s: E1-R not engaged",
                  getattr(st, "mode_host", None), getattr(st, "check", None))
        return None
    ms = sys.modules.get("sglang.srt.models.muse_spark")
    if ms is None or ms._is_cpu or not torch.cuda.is_available():
        return _refuse("no muse_spark module / cpu", t)
    if not getattr(self, "nvfp4_checkpoint", False) or getattr(self.experts, "use_marlin", False):
        return _refuse("not an NVFP4 (non-marlin) layer", t)
    if getattr(ms.get_forward(), "sp_active", False):
        return None  # SP forward: stock
    if ms.get_global_experts_capturer() is not None:
        return _refuse("experts capturer active", t)
    if (self.router_in_fp32 and ms._use_split_bf16_router(t) and self.gate.weight.dtype == torch.float32
            and hidden_states.dtype in (torch.bfloat16, torch.float16)):
        return _refuse("split2 bf16 router", t)
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous() or self.pre_expert_norm is None:
        return _refuse(f"hidden_states {hidden_states.dtype} contiguous {hidden_states.is_contiguous()} / no "
                       "pre_expert_norm", t)
    ex = self.experts
    win = _win(ex)
    if win is None:
        _log_once(("nowin",), "no RWP window on the experts (forward closure); E1-R not engaged")
        return None
    op = self._routing_op()
    base = getattr(op, "op", op)  # RWP's _Placed wraps the fused op
    bias, nv = getattr(base, "expert_bias", None), getattr(base, "num_valid_tokens", None)
    mult = getattr(base, "router_output_multiplier", None)
    scale = getattr(base, "route_scale", None)
    if (getattr(base, "local_expert_mapping", None) is not None or getattr(base, "sol_topk_out", None) is not None
            or not isinstance(scale, (int, float)) or not math.isfinite(scale)
            or (mult is not None and (not isinstance(mult, (int, float)) or not math.isfinite(mult)))
            or getattr(base, "router_score_division_eps", None) is None
            or _f32(base.router_score_division_eps) != _f32(1e-15)
            or bias is None or bias.dtype != torch.float32 or bias.numel() != EXPERTS or not bias.is_contiguous()
            or (nv is not None and (nv.dtype != torch.int32 or nv.numel() < 1))):
        _log_once(("routing",), "routing op not covered (scale %s mult %s eps %s map %s sol %s bias %s nv %s)",
                  getattr(base, "route_scale", None), mult, getattr(base, "router_score_division_eps", None),
                  getattr(base, "local_expert_mapping", None) is not None,
                  getattr(base, "sol_topk_out", None) is not None, getattr(bias, "dtype", None),
                  getattr(nv, "dtype", None))
        return None
    if int(ex.top_k if hasattr(ex, "top_k") else TOP_K) != TOP_K or self.top_k != TOP_K:
        return None
    return t, win, base, st


def _route_params(base):
    """route_warp's route_scale and router_output_multiplier of this routing op (None -> 1.0), for route_pub."""
    mult = getattr(base, "router_output_multiplier", None)
    return dict(scale=float(base.route_scale), logit_scale=1.0 if mult is None else float(mult))


def _prepare(self, win, base, st, fetch, device):
    """Compile the E1-R builds (expert kernel ntok 16 / 32, route_pub, gated fp4) eagerly; False under capture."""
    import torch

    rp = _route_params(base)
    key = (device.index, fetch, rp["scale"], rp["logit_scale"])
    if key in _S.ready:
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    with _S.lock:
        if key in _S.ready:
            return True
        from sgl_nvidia_mega.muse_spark.msfp.dmoe6.dmoe6_pe import fp4_gate
        from sgl_nvidia_mega.muse_spark.msfp.dmoe6.dmoe6_pe import persistent_experts as pem

        t0 = time.time()
        if _S.pe is None:
            _S.pe = pem.PersistentExperts()
        _S.pe.prepare_logits(win.w13, win.sf13, win.w2, win.sf2, int(st.rank), batch_rows=32, fetch_kb=fetch, route=3)
        pn = self.pre_expert_norm
        x = torch.zeros(16, H, dtype=torch.bfloat16, device=device)
        fp4_gate.quant(x, self.experts._pre_norm_weight(pn), pn.eps, win.in_quant)
        lg = torch.zeros(32, EXPERTS, dtype=torch.float32, device=device)
        for rows in (16, 32):
            _S.pe.route_publish(lg[:rows], base.expert_bias, None, rows, pdl=1, **_route_params(base))
            torch.cuda.synchronize(device)
            # the warm-up publish tagged this workspace's next epoch: clear it, so no real launch can read these ids
            pem.gate_buffers(device, rows)[0].zero_()
        torch.cuda.synchronize(device)
        _S.ready.add(key)
        threading.Thread(target=_watch, args=(device,), name="dmoe6-watch", daemon=True).start()
        logger.warning("dmoe6: E1-R compiled on cuda:%d in %.1f s (expert ntok 16/32 route 3 fetch_kb %d rank %d, "
                       "route_pub pdl route_scale %r logit_scale %r, gated fp4)", device.index, time.time() - t0, fetch,
                       int(st.rank), rp["scale"], rp["logit_scale"])
    return True


def _expert_input(self, ms, hidden_states):
    """The stock pre_expert_proj branch of ``_forward_experts`` (verbatim conditions)."""
    import torch

    if self.pre_expert_proj is None:
        return hidden_states
    comm = ms.muse_workspace()
    cap = torch.cuda.get_device_capability(hidden_states.device)
    if (self.tp_size in (4, 8) and (cap == (10, 3) or (self.tp_size == 8 and cap == (10, 0)))
            and ms.gemm_ag_supported(comm, hidden_states, self.pre_expert_proj.weight)):
        return ms.gemm_ag(comm, hidden_states, self.pre_expert_proj.weight)
    return ms.bf16_gemm_dispatch(hidden_states, self.pre_expert_proj.weight, None)


def _counters(device):
    from sgl_nvidia_mega.muse_spark.msfp.dmoe6.dmoe6_pe import persistent_experts as pem

    return pem.route_error_counts(device)


def _e1r(self, hidden_states, router_input, ar_workspace, t, win, base, st, fetch):
    import torch
    from sgl_nvidia_mega.muse_spark.msfp.dmoe6.dmoe6_pe import fp4_gate
    from sgl_nvidia_mega.muse_spark.msfp.dmoe6.dmoe6_pe import persistent_experts as pem
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import FlashInferTrtllmDeferredFinalizeOutput

    ms = sys.modules["sglang.srt.models.muse_spark"]
    dev = hidden_states.device
    capturing = torch.cuda.is_current_stream_capturing()
    ex, pn = self.experts, self.pre_expert_norm
    caller_ri = router_input is not None
    if router_input is None:  # the stock fallback (non-split2)
        router_input = hidden_states.float() if self.router_in_fp32 else hidden_states
    main = torch.cuda.current_stream()
    side = self._side_stream()
    side.wait_stream(main)
    expert_input = _expert_input(self, ms, hidden_states)
    assert expert_input.shape == (t, H) and expert_input.dtype == torch.bfloat16, tuple(expert_input.shape)
    nv = base.num_valid_tokens
    with torch.cuda.stream(side):
        logits = self.gate(router_input)
        assert logits.dtype == torch.float32 and logits.is_contiguous() and tuple(logits.shape) == (t, EXPERTS)
        w = _S.pe.route_publish(logits, base.expert_bias, nv, t, pdl=1, **_route_params(base))
    layer = getattr(self.gate, "_m9_layer", None)
    pub = _pub()
    gate_mode = int(os.environ.get("DMOE6_E1R_GATE", "2") or 2)
    if gate_mode == 2 and not (pub is not None and layer is not None and pub.engaged(layer, t)):
        _log_once(("nopub", t), "no RK-PUB ready words at T=%d (layer %s): gate on the tagged ids (mode 1)", t, layer)
        gate_mode = 1
    if not capturing:
        # eager (warm-up): run the producers first, so no first-launch module load can sit behind a spinning kernel
        main.wait_stream(side)
    if gate_mode == 2:
        xq, xsf = fp4_gate.quant(expert_input, ex._pre_norm_weight(pn), pn.eps, win.in_quant,
                                 gate=pub.row(layer, dev), mode=2)
    else:
        tags, ep = pem.gate_buffers(dev, t)
        xq, xsf = fp4_gate.quant(expert_input, ex._pre_norm_weight(pn), pn.eps, win.in_quant, gate=tags, epoch=ep,
                                 mode=1)
    rows, w, idx = _S.pe.logits_call(
        xq, xsf.view(torch.float8_e4m3fn), None, None, None, nv, win.w13, win.sf13, win.w2, win.sf2, win.scale_c,
        win.alpha1, win.alpha2, rank=int(st.rank), fetch_kb=fetch, route=3, w_out=w)
    main.wait_stream(side)
    if not capturing:
        logits.record_stream(main)
        w.record_stream(main)
    out = ex._finalize_deferred_output(
        FlashInferTrtllmDeferredFinalizeOutput(gemm2_out=rows, expert_weights=w,
                                               expanded_idx_to_permuted_idx=idx.view(-1), top_k=TOP_K),
        num_tokens=t,
        post_expert_norm=self.experts.post_expert_norm,
        out_dtype=expert_input.dtype,
        ar_workspace=ar_workspace,
    )
    _log_once(("use", t, gate_mode, capturing), "E1-R engaged at T=%d (gate mode %d, fetch_kb %d%s, router_input %s)",
              t, gate_mode, fetch, ", capture" if capturing else "", "caller" if caller_ri else "stock fallback")
    return out


def _check(original, self, hidden_states, router_input, kw, out):
    import torch

    try:
        ref = original(self, hidden_states, router_input, **kw)
        ok = ref.shape == out.shape and torch.equal(ref.view(torch.int16), out.view(torch.int16))
    except Exception as ex:  # noqa: BLE001
        logger.warning("dmoe6: check could not compare: %r", ex)
        ok = False
    if ok:
        _S.n_ok += 1
    else:
        _S.n_bad += 1
    if (not ok and _S.n_bad == 1) or (_S.n_ok + _S.n_bad) % 50 == 1:
        logger.warning("dmoe6: check ok %d bad %d (T=%d)", _S.n_ok, _S.n_bad, hidden_states.shape[0])


def _log_counters(r, g, q, where):
    logger.warning("dmoe6: E1-R host calls %d (%s); timeouts ready %d tag %d gate %d; check ok %d bad %d",
                   _S.n_e1r, where, r, g, q, _S.n_ok, _S.n_bad)


def _maybe_log(device):
    now = time.time()
    if now - _S.last_log < 5.0:
        return
    _S.last_log = now
    try:
        r, g, q = _counters(device)
    except Exception:  # noqa: BLE001
        return
    _log_counters(r, g, q, "eager")


def _watch(device):
    """Copy the device's timeout counters on a private stream every DMOE6_E1R_LOG_S s; log when they move (and every
    10 min). Never synchronizes the serving streams."""
    import torch

    from sgl_nvidia_mega.muse_spark.msfp.dmoe6.dmoe6_pe import persistent_experts as pem

    # DMOE-7 12-04 (MEGA-13 m13_drvLPT startup failure): this thread's CUDA calls must not touch the engine's
    # global-mode graph captures on other threads. In the default (global) interaction mode a tick that lands inside a
    # capture is refused and invalidates that capture (server start fails). Relaxed mode on this thread only: its calls
    # are allowed and leave other threads' captures intact (lab capwatch_test.py: none 51 / 200 captures invalidated,
    # relaxed 0 / 200 over 1002 ticks). No relaxed mode -> no watch.
    try:
        from cuda.bindings import runtime as rt

        rc, _old = rt.cudaThreadExchangeStreamCaptureMode(rt.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed)
        relaxed = rc == rt.cudaError_t.cudaSuccess
    except Exception as ex:  # noqa: BLE001
        relaxed, rc = False, ex
    if not relaxed:
        logger.warning("dmoe6: counter watch off (relaxed capture mode unavailable: %r)", rc)
        return
    torch.cuda.set_device(device)
    err = pem._route_errors(device)
    host = torch.zeros(4, dtype=torch.int32).pin_memory()
    stream = torch.cuda.Stream(device)
    every = float(os.environ.get("DMOE6_E1R_LOG_S", "30") or 30)
    last, last_t = None, 0.0
    while True:
        time.sleep(every)
        try:
            with torch.cuda.stream(stream):
                host.copy_(err, non_blocking=True)
            stream.synchronize()
            cur = tuple(int(v) for v in host[:3].tolist())
        except Exception as ex:  # noqa: BLE001
            logger.warning("dmoe6: counter watch stopped: %r", ex)
            return
        if cur != last or time.time() - last_t > 600:
            _log_counters(*cur, "watch")
            last, last_t = cur, time.time()


def _forward_experts_around(original, self, hidden_states, router_input=None, **kw):
    engage = _on("DMOE6_E1R")
    if not (engage or _on("DMOE6_E1R_PRE")):
        return original(self, hidden_states, router_input, **kw)
    el = _eligible(self, hidden_states, router_input, kw)
    if el is None:
        return original(self, hidden_states, router_input, **kw)
    t, win, base, st = el
    fetch = _fetch()
    try:
        ready = _prepare(self, win, base, st, fetch, hidden_states.device)
    except Exception as ex:  # noqa: BLE001
        _log_once(("prepfail", fetch), "E1-R compile failed (%r); original path kept", ex)
        ready = False
    if not engage or not ready:
        if engage:
            _log_once(("noready", t), "E1-R not compiled before capture at T=%d; original path", t)
        return original(self, hidden_states, router_input, **kw)
    import torch

    capturing = torch.cuda.is_current_stream_capturing()
    out = _e1r(self, hidden_states, router_input, kw.get("ar_workspace"), t, win, base, st, fetch)
    _S.n_e1r += 1
    if not capturing:
        if _on("DMOE6_E1R_CHECK"):
            _check(original, self, hidden_states, router_input, kw, out)
        _maybe_log(hidden_states.device)
    return out


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register("sglang.srt.models.muse_spark.MuseSpark1xMoE._forward_experts", _forward_experts_around,
                          HookType.AROUND)
    logger.warning("dmoe6 plugin %s loaded: E1-R v2e around _forward_experts (E1R %s rows %s fetch %d pre %d check %d "
                   "gate %s)", VERSION, os.environ.get("DMOE6_E1R", "0"), _rows(), _fetch(), int(_on("DMOE6_E1R_PRE")),
                   int(_on("DMOE6_E1R_CHECK")), os.environ.get("DMOE6_E1R_GATE", "2"))
