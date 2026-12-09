"""HOP-3 hop3s1_plugin (SGLang 1119 / 6b374a55): S1, the post GEMM epilogue publishes into the AG-norm Lamport slot.

At TP8, for M = rows in HOP3_S1_SET where (a) the served bf16 dispatch runs sgl-tgv for the post_expert_proj slice
([1024, 4096] per rank) and (b) the stock AG-norm launch is cluster 1, the deferred FFN boundary
  gemm_local (sgl-tgv, C store) -> all_gather_norm_residual (push local slice -> poll all slices -> norm)
becomes
  S1 GEMM (hop3s1.s1_tgv: the served TgvGemmCuteExtKernel, generated; the epilogue multimem-stores its tile into the
  AG-norm push slot at the stock bytes / addresses / phase; no C store; PDL trigger right after DMA_B's wait)
  -> skip-push AG-norm consumer (hop3s1.s1_cons: the served row kernel at the stock virtual width, push pass removed).
Only the two module-level names in sglang.srt.models.muse_spark are rebound (at post_load_weights, wrapping whatever
is there then); every other caller of gemm_local (gemm_ag for pre / qkv) is untouched.

Numerics: Q1. Bitwise vs served at every engaged M (TP2 lab 12-04 08:2x: all arms 0 differing words, graph = eager;
TP8 lab rung 0 s1tp8a). Comm pattern: new producer on the stock plane -> TP8 fuzz in the lab before serving.
Safety: each S1 GEMM must be consumed by the very next all_gather_norm_residual call on the same tensor; anything
else raises (a pushed-but-unconsumed slot would poison the next collective on that half).

Env:
  HOP3_PLG=1           load: wrap at post_load_weights; precompile HOP3_S1_PRE_SET (nothing compiles inside capture:
                       a variant first needed inside capture falls back to stock, both kernels)
  HOP3_S1=1            engage (read at call time, so mab twins A/B it in one server)
  HOP3_S1_SET=96:304   M ranges (inclusive rows; fx-T M = 8 x B)
  HOP3_S1_PRE_SET      ranges precompiled (default HOP3_S1_SET at load)
  HOP3_S1_TAB=<tab>    per-M config "lo:hi=nt.mb.wmode.cap.early.taw;..." (default DEFAULT_TAB = AGN-v1 from the TP8 lab
                       s1tp8a/b: M96-191 1024.1.1 cap0 early2 taw; M192-304 512.2.2 1-row/CTA early0 stock trigger;
                       M305-512 1024.1.2); nt is capped at the stock virtual width; cap -1 = grid M (1 row / CTA)
  HOP3_S1_MODE=s1      s1 (S1 publish + skip-push consumer) | cons (served GEMM + own-push consumer at the table config:
                       the consumer-config share alone; Q1 too). Call time, so mab twins split the two.
  HOP3_LOG=1           engage lines (per M and capture flag) on every rank
"""
from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger("hop3s1_plugin")
_HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = "hop3s1_v2"  # v2 12-04 09:1x: AGN-v1 per-M table + cons mode
H, NL, KL, WORLD = 8192, 1024, 4096, 8


def _pkg_md5():
    import hashlib

    rows = ""
    for d in (_HERE, os.path.join(os.path.dirname(_HERE), "hop3s1"), os.path.join(os.path.dirname(_HERE), "hop3s1",
                                                                                    "csrc")):
        try:
            rows += "".join("%s  %s\n" % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
                            for f in sorted(os.listdir(d)) if f.endswith((".py", ".cuh")))
        except OSError:
            rows += "missing %s\n" % d
    return hashlib.md5(rows.encode()).hexdigest()[:8]


def _on(name, default="0"):
    return os.environ.get(name, default).strip() not in ("", "0")


def _ranges(s):
    out = []
    for part in (s or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition(":")
        out.append((int(lo), int(hi or lo)))
    return out


def _in(M, rs):
    return any(lo <= M <= hi for lo, hi in rs)


# AGN-v1 table (s1tp8a/b, TP8 lab 12-04 09:0x, served A = sgl-tgv + db16 preset 2): lo:hi=nt.mb.wmode.cap.early.taw
DEFAULT_TAB = "96:191=1024.1.1.0.2.1;192:304=512.2.2.-1.0.0;305:512=1024.1.2.0.0.0"


class _State:
    ok = False
    lease = None
    plane = None
    layout = None
    kw_flags = None
    eligible = {}  # M -> (tactic or None, vt): cluster-1 / slot checks passed (tactic None: S1 not eligible)
    gemm_keys = set()
    cons = {}  # (vt, nt, mb, wmode, early, skip_push) -> module
    pending = None  # (data_ptr, M) of the last S1 output not yet consumed
    seen = set()
    n_gemm = 0
    n_cons = 0
    orig_gemm = None
    orig_agn = None
    S = None
    C = None


_S = _State()


def _tab():
    out = []
    for part in os.environ.get("HOP3_S1_TAB", DEFAULT_TAB).replace(",", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        rng, _, cfg = part.partition("=")
        lo, _, hi = rng.partition(":")
        nt, mb, wm, cap, early, taw = (int(v) for v in cfg.split("."))
        out.append((int(lo), int(hi or lo), nt, mb, wm, cap, early, taw))
    return out


def _ent(M):
    for lo, hi, *cfg in _tab():
        if lo <= M <= hi:
            return tuple(cfg)
    return None


def _mode():
    """s1: S1 GEMM publish + skip-push consumer; cons: served GEMM + own-push consumer (the consumer-config share)."""
    m = os.environ.get("HOP3_S1_MODE", "s1").strip()
    return m if m in ("s1", "cons") else "s1"


def _cons_key(vt, ent, skip):
    nt, mb, wm, cap, early, taw = ent
    return (vt, min(nt, vt), mb, wm, early if skip else 0, bool(skip))


def _cons_mod(key, compile_ok):
    mod = _S.cons.get(key)
    if mod is None and compile_ok:
        vt, nt, mb, wm, early, skip = key
        isc, hpw, hg = _S.kw_flags
        mod = _S.C.module(H, WORLD, vt, nt, mb, skip, early, wm, isc, hpw, hg)
        _S.cons[key] = mod
    return mod


def _gemm_ready(tac, taw, compile_ok):
    k = (tuple(tac), bool(taw))
    if k not in _S.gemm_keys:
        if not compile_ok:
            return False
        _S.S.compiled_for(tac, _S.layout, s1=True, keep_c=False, trigger_after_wait=k[1], lean=True)
        _S.gemm_keys.add(k)
    return True


def _served_tgv(U, m):
    """The served bf16_gemm_dispatch takes the sgl-tgv (cutedsl) branch for the [m, 4096] x [1024, 4096]^T slice."""
    if m <= U._BF16_LOW_M_AUTOTUNE_MAX_M:
        return False
    if U._enable_bf16_splitk_gemm and U.use_bf16_splitk_gemm(m, NL, KL):
        return False
    if getattr(U, "_use_hopper_bf16_tiny_gemv", None) is not None and U._use_hopper_bf16_tiny_gemv(m, NL, KL):
        return False
    if U._use_hopper_bf16_gemv is not None and U._use_hopper_bf16_gemv(m, NL, KL):
        return False
    return U._use_cutedsl_bf16_gemm is not None and bool(U._use_cutedsl_bf16_gemm(m, NL, KL))


def _post_load_after(result, self, *args, **kwargs):
    try:
        _setup(self)
    except Exception:
        logger.exception("hop3s1: setup failed; S1 disabled")
        _S.ok = False
    return result


def _setup(model):
    import torch
    import sglang.srt.models.muse_spark as MS
    import sglang.srt.layers.quantization.unquant as U
    from sglang.srt.layers.communication.muse_spark_gemm_ag import muse_workspace
    from sglang.kernels.ops.communication.muse_spark_all_gather import MAX_TOKENS
    from sglang.kernels.ops.communication import muse_spark_all_gather_norm_residual as AGN
    from sglang.kernels.ops.gemm import cutedsl_bf16_gemm as SRV

    if os.path.dirname(_HERE) not in sys.path:
        sys.path.insert(0, os.path.dirname(_HERE))
    from sgl_nvidia_mega.muse_spark.msfp.hop3s1.hop3s1 import s1_cons as C
    from sgl_nvidia_mega.muse_spark.msfp.hop3s1.hop3s1 import s1_tgv as S

    _S.S, _S.C = S, C
    lease = muse_workspace()
    if lease is None or int(lease.world_size) != WORLD:
        logger.warning("hop3s1: lease %s world %s: S1 needs the TP8 muse_spark lease; disabled", type(lease).__name__,
                       getattr(lease, "world_size", None))
        return
    plane = S.S1Plane(lease)
    if plane.ws_mc == 0:
        logger.warning("hop3s1: no multicast push plane on the lease; disabled")
        return
    inner = getattr(model, "model", model)
    inner = getattr(inner, "language_model", inner)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise RuntimeError("no .model.language_model.layers on %s" % type(model).__name__)
    flags = set()
    for layer in layers:
        b = getattr(layer, "_fused_ffn_boundary", None)
        if b is None:
            continue
        kw = b.jit_kernel_kwargs()
        flags.add((bool(kw["post_norm_is_input_scale"]), kw["post_weight"] is not None, kw["alpha"] is not None))
    if len(flags) != 1:
        logger.warning("hop3s1: FFN boundary flag sets %s (need exactly one); disabled", sorted(flags))
        return
    _core(lease, plane, flags.pop(), lambda m: _served_tgv(U, m), MS)


def _core(lease, plane, kw_flags, served_tgv, MS):
    """Precompile + rebind MS.gemm_local / MS.all_gather_norm_residual (the lab calls this with its own lease)."""
    import torch
    from sglang.kernels.ops.communication.muse_spark_all_gather import MAX_TOKENS
    from sglang.kernels.ops.communication import muse_spark_all_gather_norm_residual as AGN
    from sglang.kernels.ops.gemm import cutedsl_bf16_gemm as SRV

    S = _S.S
    _S.kw_flags = kw_flags
    dev = torch.device("cuda", torch.cuda.current_device())
    x = torch.zeros(128, KL, dtype=torch.bfloat16, device=dev)
    w = torch.zeros(NL, KL, dtype=torch.bfloat16, device=dev)
    _S.layout = SRV._to_cute_swap(x, w.t(), torch.empty(128, NL, dtype=torch.bfloat16, device=dev), None)[4]
    slot_rows = plane.slot_bytes // (H * 2)
    pre = _ranges(os.environ.get("HOP3_S1_PRE_SET", os.environ.get("HOP3_S1_SET", "96:304")))
    lim = min(MAX_TOKENS, slot_rows)
    for lo, hi in pre:
        for m in range(max(lo, 1), min(hi, lim) + 1):
            # the AG-norm module's binding: served stacks wrap it (db16_plugin DB16_AG=2 on W3 fx-T: M>=96 1024 thr)
            cl, nt, _ = AGN.norm_residual_launch_config(hidden_size=H, num_tokens=m)
            if cl != 1 or _ent(m) is None:
                continue
            _S.eligible[m] = (S.tactic_of(m, NL, KL) if served_tgv(m) else None, nt)
    keys_g, keys_c = set(), set()
    for m, (tac, vt) in _S.eligible.items():
        ent = _ent(m)
        keys_c.add(_cons_key(vt, ent, False))
        if tac is not None:
            keys_g.add((tuple(tac), bool(ent[5])))
            keys_c.add(_cons_key(vt, ent, True))
    for t, taw in sorted(keys_g):
        _gemm_ready(t, taw, True)
    for k in sorted(keys_c):
        _cons_mod(k, True)
    torch.cuda.synchronize()
    _S.lease, _S.plane = lease, plane
    _S.orig_gemm, _S.orig_agn = MS.gemm_local, MS.all_gather_norm_residual
    MS.gemm_local, MS.all_gather_norm_residual = _gemm_local, _agn
    _S.ok = True
    em = sorted(_S.eligible)
    es = sorted(m for m, (t, _) in _S.eligible.items() if t is not None)
    logger.warning("hop3s1: ready: rank %d/%d, slot %d B (%d rows), eligible cons M %s (%d), s1 M %s (%d), gemm %s, "
                   "cons %s, tab %s, mode %s at load, flags %s, orig gemm_local %s / agn %s", plane.rank, plane.world,
                   plane.slot_bytes, slot_rows, _span(em), len(em), _span(es), len(es), sorted(keys_g), sorted(keys_c),
                   os.environ.get("HOP3_S1_TAB", DEFAULT_TAB), _mode(), _S.kw_flags,
                   getattr(_S.orig_gemm, "__module__", "?"), getattr(_S.orig_agn, "__module__", "?"))


def _span(ms):
    if not ms:
        return "[]"
    out, lo, prev = [], ms[0], ms[0]
    for m in ms[1:] + [None]:
        if m is not None and m == prev + 1:
            prev = m
            continue
        out.append("%d:%d" % (lo, prev) if lo != prev else "%d" % lo)
        if m is not None:
            lo = prev = m
    return ",".join(out)


def _active(M):
    return (_S.ok and _on("HOP3_S1") and M in _S.eligible
            and _in(M, _ranges(os.environ.get("HOP3_S1_SET", "96:304"))))


def _gemm_local(comm, x, weight):
    import torch

    if _S.pending is not None:
        raise RuntimeError("hop3s1: S1 push (M=%d) not consumed before the next gemm_local" % _S.pending[1])
    M = x.shape[0]
    if not (_active(M) and _mode() == "s1" and comm is _S.lease and _S.eligible[M][0] is not None
            and tuple(weight.shape) == (H, KL) and x.dim() == 2 and x.shape[1] == KL):
        return _S.orig_gemm(comm, x, weight)
    cap = torch.cuda.is_current_stream_capturing()
    tac, vt = _S.eligible[M]
    ent = _ent(M)
    ck = _cons_key(vt, ent, True)
    if not _gemm_ready(tac, ent[5], not cap) or _cons_mod(ck, not cap) is None:
        if (M, cap, "fb") not in _S.seen:
            _S.seen.add((M, cap, "fb"))
            logger.warning("hop3s1: fallback M=%d (capture=%s): variant not precompiled", M, cap)
        return _S.orig_gemm(comm, x, weight)
    r = _S.plane.rank
    w_slice = weight[r * NL:(r + 1) * NL]
    out = torch.empty(M, NL, dtype=torch.bfloat16, device=x.device)
    _S.S.run(x.contiguous(), w_slice, out, _S.plane, tac, s1=True, keep_c=False, trigger_after_wait=bool(ent[5]),
             lean=True)
    _S.pending = (out.data_ptr(), M)
    _S.n_gemm += 1
    if _on("HOP3_LOG") and (M, cap, "s1") not in _S.seen:
        _S.seen.add((M, cap, "s1"))
        logger.warning("hop3s1: engaged M=%d (capture=%s) mode s1 tactic %s vt %d cons %s cap %d taw %d", M, cap, tac, vt,
                       ck, ent[3], ent[5])
    return out


def _norm_kw(args, kw):
    for n, v in zip(("post_eps", "pre_eps"), args):
        kw[n] = v
    return (bool(kw.get("post_norm_is_input_scale", False)), kw.get("post_weight") is not None,
            kw.get("alpha") is not None)


def _run_cons(mod, comm, local, stream, kw, cap_rows):
    import torch

    M = stream.shape[0]
    output = torch.empty(M, H, dtype=torch.bfloat16, device=stream.device)
    new_stream = torch.empty_like(stream)
    _S.C.run(mod, comm, local, stream, output, new_stream, kw.get("post_weight"), kw.get("pre_weight"), kw.get("alpha"),
             kw.get("beta"), kw["post_eps"], kw["pre_eps"], cap_rows)
    _S.n_cons += 1
    return output, new_stream


def _agn(comm, local, stream, *args, **kw):
    import torch

    p = _S.pending
    if p is None:
        M = stream.shape[0]
        if not (_active(M) and _mode() == "cons" and comm is _S.lease and local.shape == (M, NL)):
            return _S.orig_agn(comm, local, stream, *args, **kw)
        if _norm_kw(args, kw) != _S.kw_flags:
            return _S.orig_agn(comm, local, stream, **kw)
        cap = torch.cuda.is_current_stream_capturing()
        ent = _ent(M)
        ck = _cons_key(_S.eligible[M][1], ent, False)
        mod = _cons_mod(ck, not cap)
        if mod is None:
            if (M, cap, "fbc") not in _S.seen:
                _S.seen.add((M, cap, "fbc"))
                logger.warning("hop3s1: fallback M=%d (capture=%s): cons variant not precompiled", M, cap)
            return _S.orig_agn(comm, local, stream, **kw)
        if _on("HOP3_LOG") and (M, cap, "cons") not in _S.seen:
            _S.seen.add((M, cap, "cons"))
            logger.warning("hop3s1: engaged M=%d (capture=%s) mode cons cons %s cap %d", M, cap, ck, ent[3])
        return _run_cons(mod, comm, local.contiguous(), stream, kw, M if ent[3] < 0 else ent[3])
    _S.pending = None
    if local.data_ptr() != p[0] or comm is not _S.lease or local.shape[0] != p[1]:
        raise RuntimeError("hop3s1: all_gather_norm_residual got a tensor other than the pushed S1 output (M=%d)" % p[1])
    flags = _norm_kw(args, kw)
    if flags != _S.kw_flags:
        raise RuntimeError("hop3s1: boundary flags %s != setup %s after an S1 push" % (flags, _S.kw_flags))
    M = stream.shape[0]
    ent = _ent(M)
    mod = _cons_mod(_cons_key(_S.eligible[M][1], ent, True), False)
    return _run_cons(mod, comm, local, stream, kw, M if ent[3] < 0 else ent[3])


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if not _on("HOP3_PLG"):
        logger.warning("hop3s1 plugin %s loaded (md5 %s): nothing (HOP3_PLG unset)", RELEASE, _pkg_md5())
        return
    HookRegistry.register("sglang.srt.models.muse_spark.MuseSparkTextForCausalLM.post_load_weights", _post_load_after,
                          HookType.AFTER)
    logger.warning("hop3s1 plugin %s loaded (md5 %s): S1 post GEMM -> AG-norm publish (HOP3_S1=%s HOP3_S1_SET=%s at "
                   "load)", RELEASE, _pkg_md5(), os.environ.get("HOP3_S1", "0"),
                   os.environ.get("HOP3_S1_SET", "96:304"))
