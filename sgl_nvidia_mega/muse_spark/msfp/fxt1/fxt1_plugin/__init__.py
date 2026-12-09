"""FXT-1 R1a (SGLang 1119 / 6b374a55): TP8 verify MoE-entry pair, the pre_expert GEMM slice and the router logits at
T = 8B for B9-B32 (T 72-256), SM-partitioned so the two side-by-side launches actually run concurrently.

Served today, at T 72-256 per MoE layer:
- pre (gemm_ag -> gemm_local -> bf16_gemm_dispatch, [T, 8192] x [512, 8192]^T bf16) is nvjet split-K + cuBLAS splitKreduce, or Tgv at T 256.
- the router (m9 RK-TC, side stream) is the vendored FlashInfer split-K with token tiles <= 32 at 128 CTAs and full SMEM.
- Together they need more than 152 SMs. The second kernel queues behind the first, and the W re-reads per 16- or 32-token tile bind each one at about 1.1 TB/s.
- Lab, real weights, 24 SWA layers, L2-cold (cluster/fxt1/lab/r1_sweep*.py):
  - served conc 13.6 / 13.1 / 13.1 / 14.6 / 14.7 / 16.3 / 16.4 us/layer at T 72 / 96 / 128 / 160 / 192 / 224 / 256;
  - this plugin 8.1 / 7.7 / 7.5 / 8.8 / 9.4 / 10.0 / 10.0.
- Both GEMMs run MEGA-11's lean g1 kernel (lean.py, vendored from rel/m11v3f, md5 b85b9fd0; m11_plugin is not needed):
  - kernel-N tiles up to 64 tokens;
  - cluster split-K reduce-scatter or row-owner epilogue;
  - need-sized SMEM;
  - 64 + 64 CTAs per pair, so the pair co-resides with SMs to spare for the AG.
- The router uses a TF32 build of the same file. This is the m9 RK-TC patch set (4-byte A/B SMEM elements, operands recast to TFloat32, FP32 out), which is the same operand class as the served router.

  FXT1_PRE=1      route the pre GEMM (N 512, K 8192, bf16, no bias/addend, contiguous) at the tabled M to lean (read at call time)
  FXT1_RT=1       route m9 rk_tc.router_logits (plain path, ctl=None) at the tabled T to lean-TF32 (read at call time)
  FXT1_PRECOMP=1  JIT-compile every tabled tactic on eager calls (warmup) without engaging it, so mab B twins captured
                  with FXT1_PRE / FXT1_RT never compile inside graph capture (a tabled call first seen in capture
                  without a compiled kernel runs stock, logged once)
  FXT1_MIN / FXT1_MAX  T range (default 72 / 256)
  FXT1_RT_ALT     v0.3 (server env, read at warmup): "mm:mn:sk:stg:ro|..." extra router tactics JIT-compiled on the
                  eager warmup calls at T 72-128 so mab twins can select one (FXT1_RT_LO) without compiling in capture.
                  Reason: the fxT38f census has the lean32 router at 10.8 us in-server at T 96 / 128 (_R_LO is an
                  8-CTA cluster) vs ~7.5 us for the whole pair in the lab.
  FXT1_RT_LO      v0.3 (call time): "mm:mn:sk:stg:ro" replaces _R_LO for T 72-128 (must be compiled: FXT1_RT_ALT)
  FXT1_PRE_MIN    v0.2: lowest T at which the pre engages (default 72). The R1a in-server decomposition
                  (fxt1-r1a-dec-1204) has the lean pre losing at T 96 / 128 (+.01..+.03 ms/step alone, -.02..-.05
                  vs router-only when paired) and winning with the router at T >= 192 (-.30 / -.37 both vs -.08 / -.06
                  router only), so the release sets FXT1_PRE_MIN=136.
  v0.4: T 96 router tactic -> _R_96 (64:32:4:4:1); engage lines once per (path, T, tactic, capture|eager), so
        mab twins that select different tactics each show their own line; refuses to patch m9 rk_tc.router_logits unless
        rk_tc.py's md5 is in M9_RKTC_MD5 (m9v8 670823ef) - the launcher's static hook scan cannot see the monkeypatch.
v0.5 (FXT-5 12-04, T512 rung 1): tables extended to T 264-512 (B33-64 verify rows) with the t512a lab pair winners
        ($W/fxt3/out/t512a.json, real weights, 24 SWA layers L2-cold, pair conc us/layer, stock = nvjet/cuBLAS pre +
        TF32 F.linear router on the side stream): T264 12.83 vs 17.66, T320 13.23 vs 17.89, T384 13.49 vs 19.92,
        T448 15.77 vs 21.29, T512 15.88 vs 22.84. Above T 256 m9 rk_tc refuses (MAX_T 256 in covered()), so v0.5 wraps
        rk_tc.covered (T 257..FXT1_MAX only when FXT1_RT=1, the T is tabled, operands contiguous, no M9_RK_PUB, and
        compiled or eager) and rk_tc.tactic_for (m9's engage log line) WITHOUT editing rk_tc.py (md5 guard kept). Every
        T > 256 fallback runs the stock TF32 F.linear, never m9's kernel. Needs env FXT1_MAX=512 and m9 M9_RK_MAX=512.
        Numerics (lab): lean pre vs FP32 maxrel 2.14e-3 (served 2.14e-3); lean32 router vs served TF32 maxabs <= 5.3e-5,
        vs FP64 2.78e-3 (served 2.78e-3), top-8 agreement vs served 1.000 at every T: Q2 (TF32 products, FP32 accum, a
        different split-K partition), the m9 RK-TC precedent class.
Engage lines (each rank, once per (path, T, tactic, capture|eager)): "fxt1: PRE lean engaged M=<m> ..." and
"fxt1: RT lean32 engaged T=<t> ...".
Numerics:
- pre is Q2: FP32 accumulation of exact K slices, a fixed-order DSMEM reduce and one BF16 rounding of the FP32 sum. That is the same class as the served split-K kernels and m11's M64 rows, and it is deterministic.
- router is Q2 per the RK-TC TF32 precedent (numerics.md m9): the same TF32 products and FP32 accumulation, with the split-K partition at some T different from m9's.
  - At T 160-256 the table's split_k 4 matches m9's 4. At T 256 the lab readout is bitwise vs m9.
  - At T 72-128, split_k 8 vs 4 gives logits within 3.5e-5 abs of m9; top-8 agreed on the probe layer.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import re
import sys
import tempfile

logger = logging.getLogger("fxt1_plugin")
VERSION = "0.5"

# T (= M rows) -> (mma_m, mma_n, split_k, ab_stages, ro); lab pair winners (r1_sweep2 / r1_sweep3, 12-04 02:0x-02:1x)
_P_LO = (64, 64, 4, 6, 0)     # T 72-128: 8 x ceil(T/64) x 4 = 64 CTAs
_P_HI = (128, 64, 4, 4, 0)    # T 136-256: 4 x ceil(T/64) x 4 = 48-64 CTAs
_R_LO = (64, 64, 8, 3, 1)     # T 72-128 except 96: 4 x ceil(T/64) x 8 = 64 CTAs
_R_96 = (64, 32, 4, 4, 1)     # v0.4, T 96 only: 4 x 3 x 4 = 48 CTAs, cluster 4 (fxt1-rtac-1204: C-A -.155 vs B-A -.058
                              # ms/step at B12; the same tactic loses .07-.10 to _R_LO at T 80 / 112 / 128)
_R_MID = (64, 32, 4, 4, 1)    # T 136-192: 4 x ceil(T/32) x 4 = 80-96 CTAs
_R_HI = (64, 64, 4, 3, 0)     # T 200-256: 4 x ceil(T/64) x 4 = 64 CTAs
PRE_TAB = {t: (_P_LO if t <= 128 else _P_HI) for t in range(72, 257, 8)}
RT_TAB = {t: (_R_96 if t == 96 else _R_LO if t <= 128 else _R_MID if t <= 192 else _R_HI) for t in range(72, 257, 8)}
# v0.5: T 264-512, t512a lab pair winners (pre, router) per lab T; each range takes its nearest lab point
_P_264, _R_264 = (64, 64, 2, 6, 1), (64, 32, 2, 4, 0)     # T 264-288 (lab T264: 80 + 72 CTAs)
_P_320, _R_320 = (128, 64, 2, 4, 0), (64, 64, 4, 3, 0)    # T 296-352 (lab T320: 40 + 80)
_P_384, _R_384 = (128, 64, 2, 4, 0), (64, 64, 4, 3, 1)    # T 360-416 (lab T384: 48 + 96)
_P_448, _R_448 = (128, 64, 2, 4, 1), (128, 64, 4, 2, 0)   # T 424-480 (lab T448: 56 + 56)
_P_512, _R_512 = (64, 128, 2, 4, 1), (128, 64, 4, 2, 0)   # T 488-512 (lab T512: 64 + 64)
for _t in range(264, 513, 8):
    _p, _r = ((_P_264, _R_264) if _t <= 288 else (_P_320, _R_320) if _t <= 352 else (_P_384, _R_384) if _t <= 416
              else (_P_448, _R_448) if _t <= 480 else (_P_512, _R_512))
    PRE_TAB[_t], RT_TAB[_t] = _p, _r
RK_MAX_T = 256  # m9 rk_tc MAX_T (m9v8): above it m9's kernel is never called
# m9 rk_tc.py identities whose router_logits(x, w, out=None, ctl=None) plain path this plugin replaces (m9v8)
M9_RKTC_MD5 = ("670823ef",)

_TF32_PATCHES = (
    ("_AB_ELEMENT_BYTES = 2", "_AB_ELEMENT_BYTES = 4"),
    ("_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16)",
     "_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16, _torch.float32)"),
    ("""    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),""",
     """    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(cute.recast_ptr(a.iterator, dtype=cutlass.TFloat32), cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(cute.recast_ptr(b.iterator, dtype=cutlass.TFloat32), cute.select(b.layout, mode=[2, 1, 0])),"""),
)


def _on(name: str) -> bool:
    return os.environ.get(name, "0") not in ("", "0")


class _State:
    def __init__(self):
        self.l16 = None
        self.l32 = None
        self.compiled = set()  # (path, t, tactic)
        self.logged = set()
        self.n = {"pre": 0, "rt": 0}
        self.orig_router = None
        self.orig_covered = None
        self.orig_tactic_for = None
        self.m9_md5 = None


_S = _State()


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("fxt1: " + msg, *a)


def _lim():
    return int(os.environ.get("FXT1_MIN", "72")), int(os.environ.get("FXT1_MAX", "256"))


def _pre_lim():
    lo, hi = _lim()
    return max(lo, int(os.environ.get("FXT1_PRE_MIN", "72"))), hi


def _l16():
    if _S.l16 is None:
        from . import lean

        _S.l16 = lean
    return _S.l16


def _l32():
    """The TF32 build of lean.py (module fxt1_lean32; the DSL compiler reads kernel source from disk)."""
    if _S.l32 is None:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lean.py")
        s = open(src).read()
        for a, b in _TF32_PATCHES:
            if a not in s:
                raise RuntimeError("fxt1: lean.py TF32 patch point missing (%r)" % a[:40])
            s = s.replace(a, b, 1)
        d = tempfile.mkdtemp(prefix="fxt1_lean32_%d_" % os.getpid())
        f = os.path.join(d, "fxt1_lean32.py")
        with open(f, "w") as fh:
            fh.write(s)
        sp = importlib.util.spec_from_file_location("fxt1_lean32", f)
        m = importlib.util.module_from_spec(sp)
        sys.modules["fxt1_lean32"] = m
        sp.loader.exec_module(m)
        _S.l32 = m
    return _S.l32


def _parse_tac(v):
    t = tuple(int(u) for u in re.split(r"[,:/]", v.strip()))  # ':' in mab twin envs (MAB_*_ENV splits on ',')
    if len(t) != 5:
        raise ValueError("fxt1: tactic %r is not mm:mn:sk:stg:ro" % v)
    return t


def _rt_alts():
    return [_parse_tac(v) for v in os.environ.get("FXT1_RT_ALT", "").split("|") if v.strip()]


def _rt_tac(tt):
    t = RT_TAB.get(tt)
    if t is not None and tt <= 128 and os.environ.get("FXT1_RT_LO", "").strip():
        t = _parse_tac(os.environ["FXT1_RT_LO"])
    return t


def _tac(L, t):
    return L.SplitKTactic(t[0], t[1], t[2], t[3], 0, 1, 1, t[4])


def _ok_ptr(*ts):
    return all(t.is_contiguous() and t.data_ptr() % 32 == 0 for t in ts)


# --------------------------------------------------------------------------------------------------------------- pre
def _pre_run(x, weight, m, t):
    import torch

    out = torch.empty((m, 512), dtype=torch.bfloat16, device=x.device)
    _l16().run_splitk_dense(x.view(m, 8192), weight.t(), None, out, True, _tac(_l16(), t), lean_smem=True)
    return out.view(*x.shape[:-1], 512)


def _dispatch_around(original, x, weight, bias=None, addend=None):
    import torch

    def stock():
        return original(x, weight, bias, addend=addend) if addend is not None else original(x, weight, bias)

    eng, pre = _on("FXT1_PRE"), _on("FXT1_PRECOMP")
    if not (eng or pre) or bias is not None or addend is not None:
        return stock()
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or weight.dim() != 2 or not x.is_cuda:
        return stock()
    if tuple(weight.shape) != (512, 8192) or x.shape[-1] != 8192:
        return stock()
    m = x.numel() // 8192
    lo, hi = _pre_lim()
    t = PRE_TAB.get(m)
    if t is None or not lo <= m <= hi:
        return stock()
    if not _ok_ptr(x, weight):
        _log_once(("pre_layout", m), "PRE M=%d operand not contiguous / 32B aligned: stock", m)
        return stock()
    key = ("pre", m, t)
    capturing = torch.cuda.is_current_stream_capturing()
    y = None
    if key not in _S.compiled and not capturing:
        y = _pre_run(x, weight, m, t)
        _S.compiled.add(key)
        _log_once(("pre_comp", m), "PRE M=%d compiled lean tactic %s", m, t)
    if not eng:
        return stock()
    if key not in _S.compiled:
        _log_once(("pre_nocomp", m), "PRE M=%d first seen inside graph capture, no compiled kernel: stock", m)
        return stock()
    _S.n["pre"] += 1
    _log_once(("pre_use", m, capturing, t), "PRE lean engaged M=%d tactic %s (%s)", m, t, "capture" if capturing else "eager")
    return y if y is not None else _pre_run(x, weight, m, t)


# ------------------------------------------------------------------------------------------------------------ router
def _rt_run(x, w, out, t):
    import torch

    if out is None:
        out = torch.empty(x.shape[0], 256, dtype=torch.float32, device=x.device)
    _l32().run_splitk_dense(x, w.t(), None, out, True, _tac(_l32(), t), lean_smem=True)
    return out


def _router_logits(x, w, out=None, ctl=None):
    import torch

    orig = _S.orig_router if x.shape[0] <= RK_MAX_T else _big_stock
    eng, pre = _on("FXT1_RT"), _on("FXT1_PRECOMP")
    tt = x.shape[0]
    lo, hi = _lim()
    t = _rt_tac(tt)
    if ctl is not None or not (eng or pre) or t is None or not lo <= tt <= hi:
        return orig(x, w, out=out, ctl=ctl)
    if x.dtype != torch.float32 or w.dtype != torch.float32 or tuple(w.shape) != (256, 8192) or x.shape[1] != 8192:
        return orig(x, w, out=out, ctl=ctl)
    if not _ok_ptr(x, w) or (out is not None and not _ok_ptr(out)):
        _log_once(("rt_layout", tt), "RT T=%d operand not contiguous / 32B aligned: m9 path", tt)
        return orig(x, w, out=out, ctl=ctl)
    key = ("rt", tt, t)
    capturing = torch.cuda.is_current_stream_capturing()
    if tt > RK_MAX_T:
        orig = _big_stock   # v0.5: m9's kernel has no tactic above T 256; the served stock router is TF32 F.linear
    y = None
    if key not in _S.compiled and not capturing:
        y = _rt_run(x, w, out, t)
        _S.compiled.add(key)
        _log_once(("rt_comp", tt), "RT T=%d compiled lean32 tactic %s", tt, t)
    if not capturing and tt <= 128:
        for alt in _rt_alts():
            ka = ("rt", tt, alt)
            if ka not in _S.compiled:
                _rt_run(x, w, None, alt)
                _S.compiled.add(ka)
                _log_once(("rt_comp", tt, alt), "RT T=%d compiled lean32 alt tactic %s", tt, alt)
    if not eng:
        return orig(x, w, out=out, ctl=ctl)
    if key not in _S.compiled:
        _log_once(("rt_nocomp", tt), "RT T=%d first seen inside graph capture, no compiled kernel: m9 path", tt)
        return orig(x, w, out=out, ctl=ctl)
    _S.n["rt"] += 1
    _log_once(("rt_use", tt, capturing, t), "RT lean32 engaged T=%d tactic %s (%s)", tt, t, "capture" if capturing else "eager")
    return y if y is not None else _rt_run(x, w, out, t)


def _big_stock(x, w, out=None, ctl=None):
    """v0.5: the served stock router above T 256 (TF32 F.linear, FP32 out); only reached if a T > 256 call that
    covered() admitted cannot take the lean32 kernel."""
    import torch.nn.functional as F

    _log_once(("rt_big_stock", x.shape[0]), "RT T=%d > %d fell back to stock F.linear", x.shape[0], RK_MAX_T)
    y = F.linear(x, w)
    if out is not None:
        out.copy_(y)
        return out
    return y


def _covered(x, w):
    """v0.5: rk_tc.covered, plus T RK_MAX_T+1..FXT1_MAX when the lean32 router will take the call."""
    if _S.orig_covered(x, w):
        return True
    import torch

    if not _on("FXT1_RT") or _on("M9_RK_PUB") or x.dim() != 2 or w.dim() != 2:
        return False
    tt = x.shape[0]
    lo, hi = _lim()
    t = _rt_tac(tt)
    if t is None or not (RK_MAX_T < tt <= hi) or not lo <= tt:
        return False
    if (not x.is_cuda or x.dtype != torch.float32 or w.dtype != torch.float32 or tuple(w.shape) != (256, 8192)
            or x.shape[1] != 8192 or x.device != w.device or not _ok_ptr(x, w)):
        return False
    if torch.cuda.is_current_stream_capturing() and ("rt", tt, t) not in _S.compiled:
        _log_once(("rt_big_nocomp", tt), "RT T=%d first seen inside graph capture, no compiled kernel: stock router", tt)
        return False
    return True


def _tactic_for(t, pub=False):
    if t > RK_MAX_T and not pub:
        return "fxt1-v%s lean32 %s" % (VERSION, _rt_tac(t))
    return _S.orig_tactic_for(t, pub=pub)


def _install_router():
    try:
        from sgl_nvidia_mega.muse_spark.msfp.m9.m9_plugin import rk_tc
    except Exception as e:  # noqa: BLE001
        logger.warning("fxt1: m9_plugin.rk_tc not importable (%s): RT off", e)
        return False
    if getattr(rk_tc.router_logits, "_fxt1", False):
        return True
    import hashlib
    import inspect

    try:
        h = hashlib.md5(open(inspect.getsourcefile(rk_tc), "rb").read()).hexdigest()[:8]
    except Exception as e:  # noqa: BLE001
        h = "unreadable (%s)" % e
    if h not in M9_RKTC_MD5 and not _on("FXT1_M9_ANY"):
        logger.warning("fxt1: m9_plugin.rk_tc md5 %s not in %s (router_logits may have changed): RT off "
                       "(FXT1_M9_ANY=1 overrides, dev only)", h, M9_RKTC_MD5)
        return False
    _S.m9_md5 = h
    _S.orig_router = rk_tc.router_logits
    _router_logits._fxt1 = True
    rk_tc.router_logits = _router_logits
    if _lim()[1] > RK_MAX_T and int(getattr(rk_tc, "MAX_T", RK_MAX_T)) == RK_MAX_T:
        _S.orig_covered, _S.orig_tactic_for = rk_tc.covered, rk_tc.tactic_for
        rk_tc.covered, rk_tc.tactic_for = _covered, _tactic_for
        logger.warning("fxt1: v%s rk_tc.covered / tactic_for wrapped for T %d-%d (lean32 router, stock F.linear "
                       "fallback); needs m9 M9_RK_MAX >= %d", VERSION, RK_MAX_T + 8, _lim()[1], _lim()[1])
    return True


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if not (_on("FXT1_PRE") or _on("FXT1_RT") or _on("FXT1_PRECOMP")):
        logger.warning("fxt1 plugin v%s loaded: nothing (FXT1_PRE / FXT1_RT / FXT1_PRECOMP unset)", VERSION)
        return
    HookRegistry.register("sglang.srt.layers.quantization.unquant._bf16_gemm_dispatch_impl", _dispatch_around,
                          HookType.AROUND)
    rt = _install_router()
    logger.warning("fxt1 plugin v%s loaded: MoE-entry pair hooks (pre dispatch AROUND; router %s; T %s-%s, pre T >= %s; "
                   "FXT1_PRE=%s FXT1_RT=%s FXT1_PRECOMP=%s)", VERSION,
                   ("patched (m9 rk_tc %s)" % _S.m9_md5) if rt else "OFF", *_lim(), _pre_lim()[0],
                   os.environ.get("FXT1_PRE", "0"), os.environ.get("FXT1_RT", "0"), os.environ.get("FXT1_PRECOMP", "0"))
