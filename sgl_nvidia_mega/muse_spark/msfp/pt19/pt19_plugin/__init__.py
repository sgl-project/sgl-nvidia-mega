"""DMOE-19 PT19 SGLang general plugin v0.1 (SGLang 1119 / 6b374a55; fx-T TP8 = EP8 D, with or without skew2 RWP):
fx-T row 1, prologue-window L2 pre-touch of the first-served experts' FC1 weight + SF (DMOE-18 rung 2 j3 shape).

What it does (nothing unless PT19=1 at load; PT19_ON is read per call, so mab twins A/B it and captured graphs keep the
mode they were captured with):
* AROUND ``MuseSpark1xMoE._forward_experts``: tracks the MoE layer; at MoE end (after the expert call returns, on the
  stream that called it) joins the PT stream: ``current.wait_stream(pt)``. Never joined before FC1.
* AROUND ``FusedMuseSparkRouting.forward_jit`` (the router side stream): after the routing returns, forks the PT
  stream from the current (router side) stream and launches the CuTe DSL kernel (kern.py) on it. The kernel reads
  ``topk_ids`` (res[1], global int32 ids), NOT the packed ids: RWP / skew2 pp2 rewrite the packed ids in place on the
  router side stream right after this call, so reading them from another stream would race. Local own block =
  ``[rank * 32, rank * 32 + 32)``; RWP moves the highest-local-index present experts to r + 1, so the lowest present
  own experts stay first-served (window ids 0..31 ascending), as in the stock EP8 call (offset rank * 32, 32 local).
* Weights: the layer experts' ``w3_w1_weight`` / ``w3_w1_weight_scale`` (skew2: the own-window view of the stack),
  dim 0 = expert, stride(0) per expert.
* Graph-only by default (PT19_EAGER=1 also launches on eager calls). Eager calls with T in [PT19_TMIN, PT19_TMAX]
  compile once and run a one-time check per T: ids == packed >> 16 (before placement) and device picks == host picks.

Env: PT19_ON=1 (per call; registration is unconditional), PT19_NPICK [3], PT19_TMIN [1], PT19_TMAX [512], PT19_EAGER [0],
PT19_CHECK [1]. Numerics: Q1 (L2 prefetch hints only; every output is untouched).
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("pt19_plugin")

VERSION = "0.1"
LOCAL = 32
ROUTE = "sglang.kernels.ops.moe.muse_spark_routing.FusedMuseSparkRouting.forward_jit"
EXPERTS = "sglang.srt.models.muse_spark.MuseSpark1xMoE._forward_experts"
W_NAMES = ("w3_w1_weight", "gate_up_proj", "w13_weight")
S_NAMES = ("w3_w1_weight_scale", "gate_up_proj_weight_scale", "w13_weight_scale")


def _on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip() not in ("", "0", "false", "False")


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except ValueError:
        return default


class _St:
    def __init__(self):
        self.layer = None
        self.pending = None
        self.stream = None
        self.pt = None
        self.rank = None
        self.w = {}
        self.checked = set()
        self.logged = set()
        self.dead = None
        self.n_launch = 0


_S = _St()


def _log_once(key, msg, *a):
    if key in _S.logged:
        return
    _S.logged.add(key)
    logger.warning(msg, *a)


def _capturing() -> bool:
    import torch

    return torch.cuda.is_current_stream_capturing()


def _rank() -> int:
    if _S.rank is None:
        from sglang.srt.distributed.parallel_state import get_tp_group

        _S.rank = int(get_tp_group().rank_in_group)
    return _S.rank


def _weights(layer):
    """(w13, sf13) of the layer's FP4 experts, or None."""
    import torch

    for holder in (getattr(layer, "sgl_experts", None), getattr(layer, "experts", None)):
        if holder is None:
            continue
        w = next((getattr(holder, n) for n in W_NAMES if isinstance(getattr(holder, n, None), torch.Tensor)), None)
        s = next((getattr(holder, n) for n in S_NAMES if isinstance(getattr(holder, n, None), torch.Tensor)), None)
        if w is not None and s is not None and w.dim() >= 2 and s.dim() >= 1 and w.shape[0] >= LOCAL \
                and s.shape[0] == w.shape[0]:
            return w, s, type(holder).__name__
    return None


def _layer_args(layer):
    key = id(layer)
    if key in _S.w:
        return _S.w[key]
    got = _weights(layer)
    if got is None:
        _S.w[key] = None
        _log_once(("noweights", type(layer).__name__), "PT19 refused: no FP4 expert weights on %s (layer %s)",
                  type(layer).__name__, getattr(layer, "layer_idx", "?"))
        return None
    from .kern import Pt

    w, s, kind = got
    wa = Pt.wargs(w, s)
    _S.w[key] = wa
    _log_once(("weights", tuple(w.shape), tuple(s.shape)),
              "PT19 weights %s: w13 %s %s stride0 %d B, sf13 %s %s stride0 %d B (rank %d, lo %d)", kind, tuple(w.shape),
              w.dtype, w.stride(0) * w.element_size(), tuple(s.shape), s.dtype, s.stride(0) * s.element_size(),
              _rank(), _rank() * LOCAL)
    return wa


def _check(ids, packed, npick, lo, wa, stream):
    """Eager, once per T: ids == packed >> 16 (placement has not run yet) and device picks == host picks."""
    import torch

    t = int(ids.shape[0])
    if t in _S.checked or not _on("PT19_CHECK", "1"):
        return
    _S.checked.add(t)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _S.pt.dbg.fill_(-2)
        _S.pt.launch(ids, 0, lo, LOCAL, npick, wa, stream.cuda_stream)
    stream.synchronize()
    torch.cuda.current_stream().synchronize()
    same = None
    if isinstance(packed, torch.Tensor) and packed.shape == ids.shape:
        same = bool(torch.equal((packed.to(torch.int64) >> 16) & 0xFFFF, ids.to(torch.int64)))
    loc = sorted({int(e) - lo for e in ids.reshape(-1).tolist() if lo <= int(e) < lo + LOCAL})
    host = (loc[:npick] + [-1] * 8)[:8]
    dev = [int(x) for x in _S.pt.dbg.tolist()]
    ok = dev == host and same is not False
    logger.warning("PT19 check T=%d rank %d: ids==packed>>16 %s, picks dev %s host %s, touched own %d -> %s", t,
                   _rank(), same, dev[:npick], host[:npick], len(loc), "ok" if ok else "MISMATCH")


def _route_around(original, self, *args, **kwargs):
    res = original(self, *args, **kwargs)
    if _S.dead is not None:
        return res
    on = _on("PT19_ON")
    if not on and (_capturing() or (_S.pt is not None and _S.pt.fn is not None)):
        return res
    try:
        _launch(res, on)  # off + eager + not compiled yet: compile only (mab B twins may capture without a warmup)
    except Exception as ex:  # noqa: BLE001 (perf hint only: never break the forward)
        _S.dead = repr(ex)
        logger.warning("PT19 error (disabled for this process): %r", ex)
    return res


def _launch(res, on=True):
    import torch

    layer = _S.layer
    if layer is None or not isinstance(res, tuple) or len(res) != 3:
        return
    ids = res[1]
    if not isinstance(ids, torch.Tensor) or ids.dtype != torch.int32 or not ids.is_contiguous() or ids.dim() != 2:
        _log_once(("ids", None if not isinstance(ids, torch.Tensor) else (ids.dtype, ids.dim())),
                  "PT19 refused: topk_ids %s (want contiguous 2-D int32)",
                  None if not isinstance(ids, torch.Tensor) else (ids.dtype, tuple(ids.shape)))
        return
    t = int(ids.shape[0])
    if t < _int("PT19_TMIN", 1) or t > _int("PT19_TMAX", 512):
        return
    wa = _layer_args(layer)
    if wa is None:
        return
    npick = max(1, min(8, _int("PT19_NPICK", 3)))
    lo = _rank() * LOCAL
    cap = _capturing()
    cur = torch.cuda.current_stream()
    if _S.pt is None:
        if cap:
            _log_once("cap0", "PT19 skipped: first call is inside a capture (not compiled)")
            return
        from .kern import Pt

        _S.pt = Pt(ids.device)
        _S.stream = torch.cuda.Stream(device=ids.device)
    if _S.pt.fn is None:
        if cap:
            _log_once("cap1", "PT19 skipped: not compiled before capture")
            return
        _S.pt.compile(ids, 0, lo, LOCAL, npick, wa, _S.stream.cuda_stream)
        logger.warning("PT19 compiled (grid %d x 512, prefetch.global.L2 line normal) rank %d", _S.pt.nsm, _rank())
    if not on:
        return
    if not cap:
        _check(ids, res[2], npick, lo, wa, _S.stream)
        if not _on("PT19_EAGER"):
            return
    s = _S.stream
    s.wait_stream(cur)
    with torch.cuda.stream(s):
        _S.pt.launch(ids, 0, lo, LOCAL, npick, wa, s.cuda_stream)
    if not cap:
        ids.record_stream(s)
    _S.pending = s
    _S.n_launch += 1
    _log_once(("eng", t, cap), "PT19 engaged at T=%d (capture=%s) rank %d lo %d nloc %d npick %d grid %d (v%s)", t, cap,
              _rank(), lo, LOCAL, npick, _S.pt.nsm, VERSION)


def _experts_around(original, self, *args, **kwargs):
    prev, prev_p = _S.layer, _S.pending
    _S.layer, _S.pending = self, None
    try:
        return original(self, *args, **kwargs)
    finally:
        s = _S.pending
        _S.layer, _S.pending = prev, prev_p
        if s is not None:
            import torch

            torch.cuda.current_stream().wait_stream(s)


def register():
    # unconditional (as fxt4): the plugin is only mounted where wanted, and every launch is gated per call on PT19_ON.
    # (run 1204-1522 / 1529: with an env gate here the plugin never logged a loaded line, PT19=1 in plugin or role env)
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(EXPERTS, _experts_around, HookType.AROUND)
    HookRegistry.register(ROUTE, _route_around, HookType.AROUND)
    logger.warning("pt19 plugin v%s loaded: fx-T prologue L2 pre-touch (PT19_ON %s, npick %d, T %d..%d, eager %s)",
                   VERSION, os.environ.get("PT19_ON", "0"), _int("PT19_NPICK", 3), _int("PT19_TMIN", 1),
                   _int("PT19_TMAX", 512), os.environ.get("PT19_EAGER", "0"))
