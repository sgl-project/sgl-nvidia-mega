"""MEGA-11 SGLang general plugin (SGLang 1119): lever d, TP8 verify dense BF16 GEMMs at M = 8 x B (B3-B8).

The four main-stream BF16 GEMMs of a TP8 Muse Spark layer (o_proj 8192x1024, gemm_ag pre slice 512x8192, gemm_ag post
slice 1024x4096, qkv 2304x8192; N x K per rank) all reach `unquant._bf16_gemm_dispatch_impl` (UnquantizedLinearMethod
.apply, and bf16_gemm_dispatch via gemm_local). This plugin wraps that module global (AROUND) and sends the exact
(M, N, K) entries of TABLE to lean.run_splitk_dense (GEMM-1 g1: swap-AB tcgen05, weight TMA before
griddepcontrol.wait, in-cluster split-K reduce-scatter over DSMEM; lean.py adds need-sized SMEM). Every other call,
and every call while the switch is off, runs the stock dispatch unchanged.

  M11_D=1        engage the table (read at call time, so mab twins can A/B it in one server)
  M11_D_PRE=1    JIT-compile the tabled kernels on eager calls without engaging them (a mab B arm then never compiles
                 inside graph capture). Engaging already compiles on eager calls; a tabled call first seen inside a
                 capture with no compiled kernel falls back to stock (logged once).
  M11_D_ONLY=qkv,post,pre   restrict to these GEMMs (default: all in the table; read at call time; '+' also separates)
  M11_D_SET=<set>           row set (default DEFAULT_SET; read at call time, so twins A/B sets in one server):
                            v1 (mab-d1), v1b (v1 minus qkv M32; registry default 16:4x), v1c (v1b + qkv M32 at 6 stages),
                            v2 (d2a as first built), v2b (d2a rows re-picked under a 128-CTA PDL predecessor),
                            v2c (the mab-d3 per-bin winners), v2d (v2c minus the B3 / M24 rows),
                            v2e (v2d minus M48), v2f (default: M64 rows only; N6 mapping, rel/m11v3f)
  M11_D_PRE_SETS=a,b        sets whose tactics M11_D_PRE compiles (default: all sets)
  M11_D_TABLE=<json>        replace both sets: {"N,K": {"M": [mma_m, mma_n, split_k, stages, pf, nacc, lean, ro]}}
  M11_D_REF=cublas          LPG-1 reference reorder arm R (read at call time): every call that M11_D_REF_SET (default
                            DEFAULT_SET) has a row for runs torch.mm (cuBLAS, FP32 accumulate, the PyTorch default
                            path) instead of the stock dispatch, so R-A prices a permitted reorder of the same GEMMs at
                            the same bins the candidate touches. Takes precedence over M11_D. Never in a recipe.

Numerics (Q2): FP32 accumulation of exact K slices, fixed-order DSMEM reduce, one BF16 rounding of the FP32 sum, the
same class as the served split-K kernels (FlashInfer SplitKDense / WarpSplitK / cuBLAS splitKreduce); deterministic.
Bias / addend calls and non-contiguous or misaligned operands always run stock.
"""
from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger("m11_plugin")

# Release identity (AUDIT-31 #6, MEGA-14 12-04): the load line names the release and a content md5 of this package,
# "m11 plugin <RELEASE> loaded (md5 <8 hex>): ...". The md5 is reproducible offline from the release dir:
#   grep "  ./m11_plugin/" <rel>/MD5SUMS | md5sum | cut -c1-8      (the MD5SUMS rows of m11_plugin/*.py, C-sorted)
# It is read from the mounted files at load, so a snapshot edited after review shows a different md5.
RELEASE = "v3c+v3i"  # msfp merge of v3c and v3i (below)
# msfp merge: release v3c (m11-c99d66e267f010ae, rel/m11v3f, the 2P3D decode: DEFAULT_SET v2f) and release v3i
# (m11-7d702067f8b8e99e, rel/m11v3h code, the 1P2D decode: DEFAULT_SET v2c, no v2f rows) run the same code on the
# same tables; they differ only in the default row set and the load line. This package keeps v3c's default (v2f) and
# every table of both; the 1P2D decode sets M11_D_SET=v2c (the set v3i defaulted to). M11_D_PRE / M11_D_REF (where
# the set list / default also matter) are unset at both points. lean.py is byte-identical in both releases.


def _pkg_md5():
    import hashlib

    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rows = "".join("%s  ./m11_plugin/%s\n" % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
                       for f in sorted(os.listdir(d)) if f.endswith(".py"))
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]

NAMES = {(8192, 1024): "o", (512, 8192): "pre", (1024, 4096): "post", (2304, 8192): "qkv"}

# (N, K) -> {M: (mma_m, mma_n, split_k, ab_stages, pf, nacc, lean_smem[, ro])}; d0 winners (MEGA-11 dbench, 12-03),
# kept only where they win at every PDL window 0-4 us or the served window is >= 2 us (post). v2 (d2a): pre M16-32 via
# the row-owner reduce-scatter epilogue (ro = 1, lifts mma_n / split_k >= 8; stampbench ro2: pre M16 3.41 / M32 3.60 us
# at w1.5 vs served 4.48 / 4.70 in-server), pre M40-64 ro (-0.05..-0.13 us vs chunked), qkv M24 = the M32 tactic
# with ro (ro3 at w2.62-3.33: 7.17-6.49 vs chunked 7.27-6.71 vs served 7.86-7.82).
TABLE = {
    (2304, 8192): {24: (64, 32, 4, 9, 0, 1, 1, 1), 32: (64, 32, 4, 9, 0, 1, 1), 40: (64, 64, 4, 6, 0, 1, 1),
                   48: (64, 64, 4, 6, 0, 1, 1), 56: (64, 64, 4, 6, 0, 1, 1), 64: (64, 64, 4, 6, 0, 1, 1)},
    (1024, 4096): {40: (64, 32, 4, 9, 0, 1, 1), 48: (64, 32, 4, 9, 0, 1, 1), 56: (64, 32, 4, 9, 0, 1, 1),
                   64: (64, 32, 4, 9, 0, 1, 1)},
    (512, 8192): {16: (64, 16, 8, 8, 0, 1, 1, 1), 24: (64, 32, 8, 8, 0, 1, 1, 1), 32: (64, 32, 8, 8, 0, 1, 1, 1),
                  40: (64, 64, 8, 6, 0, 1, 1, 1), 48: (64, 64, 8, 6, 0, 1, 1, 1), 56: (64, 64, 8, 6, 0, 1, 1, 1),
                  64: (64, 64, 8, 6, 0, 1, 1, 1)},
}

# v1 rows (frozen rel/m11v1, mab-d1): the d0 winners only
TABLE_V1 = {
    (2304, 8192): {32: (64, 32, 4, 9, 0, 1, 1), 40: (64, 64, 4, 6, 0, 1, 1), 48: (64, 64, 4, 6, 0, 1, 1),
                   56: (64, 64, 4, 6, 0, 1, 1), 64: (64, 64, 4, 6, 0, 1, 1)},
    (1024, 4096): {40: (64, 32, 4, 9, 0, 1, 1), 48: (64, 32, 4, 9, 0, 1, 1), 56: (64, 32, 4, 9, 0, 1, 1),
                   64: (64, 32, 4, 9, 0, 1, 1)},
    (512, 8192): {40: (64, 64, 8, 6, 0, 1, 1), 48: (64, 64, 8, 6, 0, 1, 1), 56: (64, 64, 8, 6, 0, 1, 1),
                  64: (64, 64, 8, 6, 0, 1, 1)},
}

# v1b: v1 minus qkv M32 (in-server loss at B4, mab-d1); shipped as rel/m11v1b
TABLE_V1B = {nk: {m: t for m, t in ms.items() if not (nk == (2304, 8192) and m == 32)} for nk, ms in TABLE_V1.items()}

# Neighbour co-residency (cores bench 12-03: stampbench --G 128 = the 128-CTA PDL neighbours of qkv / pre / post in the
# served chain; d0 used 32): some g1 tactics convoy with a 128-CTA neighbour (its CTAs spread out, the earliest trigger
# lands 7-15 us before the last CTA ends instead of win + 0.4 us), and the chain pays it. Seen at 9 stages (~226 KiB SMEM,
# no room for a neighbour CTA) and, unexplained so far, at qkv 5 stages; 6-7 stages are clean. us/layer at the served
# windows, G128 (G32), served stock at G128:
#   qkv M32 (64,32,4,9) 9.79 / 10.42 (7.06 / 6.61) | (64,32,4,7) 7.25 / 6.90 | stock sk 7.89 / 7.81 (in-server 7.84)
#   post M64 (64,32,4,9) 8.37 / 10.53 (3.87 / 3.68) | (64,32,4,7) 3.71 / 3.68 (3.76 / 3.83) | stock TGV 4.57 / 4.59
# v1c = v1b + qkv M32 at 7 stages + post M40-64 at 7 stages.
TABLE_V1C = {nk: dict(ms) for nk, ms in TABLE_V1B.items()}
TABLE_V1C[(2304, 8192)][32] = (64, 32, 4, 7, 0, 1, 1)
for _m in (40, 48, 56, 64):
    TABLE_V1C[(1024, 4096)][_m] = (64, 32, 4, 7, 0, 1, 1)

# v2b = v1c + the d2a rows that hold at G128: qkv M24 (64,32,4,7) chunked 7.19 / 6.92 vs stock 7.79 / 7.84 (the v2 row
# (64,32,4,9,ro) convoys: 9.88 / 10.49); pre M16 / M24 / M32 ro at 8 stages (3.53 / 4.03 / 4.07 at w0.86 vs stock 4.38 /
# 4.46 / 4.71); pre M40-64 ro (M64 4.08 vs chunked 4.35 at w2.14). Not taken: qkv M16 ro s8 (6.80 vs stock 6.31 at w2.62),
# post M16-32 g1 (3.30-3.63 vs stock 2.85-3.47).
TABLE_V2B = {nk: dict(ms) for nk, ms in TABLE_V1C.items()}
TABLE_V2B[(2304, 8192)][24] = (64, 32, 4, 7, 0, 1, 1)
TABLE_V2B[(512, 8192)].update({16: (64, 16, 8, 8, 0, 1, 1, 1), 24: (64, 32, 8, 8, 0, 1, 1, 1), 32: (64, 32, 8, 8, 0, 1, 1, 1)})
for _m in (40, 48, 56, 64):
    TABLE_V2B[(512, 8192)][_m] = (64, 64, 8, 6, 0, 1, 1, 1)

# v2c = the d3 mab per-bin winners (tf12031707_d002T07_d3, per_med trim10 vs stock A, A/A -0.3..+4.6 us): v2b minus pre
# M16 (B2: D-C ~0), qkv M32 and pre M32 (B4: C-B -0.4, D-C +16 us). Every measured bin equals a measured arm: B2 / B4 =
# stock, B3 = D (-75 us/step), B6 / B8 = D (-211 / -330 us/step; v1b -171 / -271).
TABLE_V2C = {nk: {m: t for m, t in ms.items() if not ((nk == (512, 8192) and m in (16, 32)) or (nk == (2304, 8192) and m == 32))}
             for nk, ms in TABLE_V2B.items()}

# v2d = v2c minus the M24 rows (qkv / pre at B3): STANDING RULE LPG-1 failed v2c at B3 in lpgate d3 (its reference
# reorder E = v1b has no M24 rows, so the B3 band was stock only; B-A mean / q90 2.45 / 7.88 x U_s) while B6 / B8 passed.
# B3 runs stock (+.075 ms/step at B3) until the N5 gate (cuBLAS reference on the same rows) passes it. rel/m11v3d.
TABLE_V2D = {nk: {m: t for m, t in ms.items() if m != 24} for nk, ms in TABLE_V2C.items()}

# v2e = v2c minus the M24 and M48 rows (B3 and B6 run stock): N5 (12-03 18:47, cuBLAS reference on the same rows) passed
# B3 by .01 on the natural mean and failed B6 on one of its two candidate draws (B-A 1.65 x U_s; B2-A .97 x), so the
# lead pins officials to v2e until N6 (4.2x the sample, B3 / B5 / B6 / B7) reads; screens keep v2d. rel/m11v3e.
TABLE_V2E = {nk: {m: t for m, t in ms.items() if m not in (24, 48)} for nk, ms in TABLE_V2C.items()}

# v2f = v2c minus the M24 / M40 / M48 / M56 rows (B3 / B5 / B6 / B7 stock; only the M64 rows = B8 remain): N6 (12-03
# 19:35-19:49, tf12031935_d005T02_n6, 42 prompts, LPG-1 pre-reg mapping) B3 FAIL (B-A mean 4.1 x U_s; stock and the
# cuBLAS reference both deterministic there, med match 64), B5 FAIL (draw B natural median match 10.0 vs .5 x 20.5;
# every ratio passes both draws, .71-.99 x), B6 UNKNOWN (draw B2: one token above U_max whose stock top-2 gap is 1.60 /
# .34 in the two stock reps), B7 FAIL (mean 1.66 / 1.68 x, q90 1.61 x on both draws). B8 passed in d3 + N5. rel/m11v3f.
TABLE_V2F = {nk: {m: t for m, t in ms.items() if m not in (24, 40, 48, 56)} for nk, ms in TABLE_V2C.items()}

# v3c (rel/m11v3f, 2P3D decode): v2f. v3i (rel/m11v3h, 12-03 21:4x: v3e code; N7 (FP64-truth LPG-T) passed B3 / B5-B8
# -> v2c rows restored; 1P2D decode): v2c, i.e. M11_D_SET=v2c here.
DEFAULT_SET = "v2f"


def _on(name: str) -> bool:
    return os.environ.get(name, "0") not in ("", "0")


class _State:
    def __init__(self):
        custom = self._load()
        self.sets = {k: custom or t for k, t in (("v1", TABLE_V1), ("v1b", TABLE_V1B), ("v1c", TABLE_V1C),
                                                  ("v2", TABLE), ("v2b", TABLE_V2B), ("v2c", TABLE_V2C),
                                                  ("v2d", TABLE_V2D), ("v2e", TABLE_V2E),
                                                  ("v2f", TABLE_V2F))}
        self.compiled = set()  # (m, n, k, tactic)
        self.logged = set()
        self.lean = None
        self.n_engaged = 0

    @staticmethod
    def _load():
        p = os.environ.get("M11_D_TABLE", "")
        if not p:
            return None
        raw = json.load(open(p))
        return {tuple(int(v) for v in nk.split(",")): {int(m): tuple(t) for m, t in ms.items()} for nk, ms in raw.items()}

    def table(self):
        return self.sets.get(os.environ.get("M11_D_SET", DEFAULT_SET) or DEFAULT_SET, self.sets[DEFAULT_SET])

    def pre_sets(self):
        v = os.environ.get("M11_D_PRE_SETS", "")
        return [self.sets[n] for n in v.split(",") if n in self.sets] if v else list(self.sets.values())

    @staticmethod
    def only():
        v = os.environ.get("M11_D_ONLY", "")  # "qkv,pre" or "qkv+pre" (mab twin envs split on commas)
        return set(v.replace("+", ",").split(",")) if v else None


_S = _State()


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("m11: " + msg, *a)


def _lean():
    if _S.lean is None:
        from . import lean

        _S.lean = lean
    return _S.lean


def _tactic(t):
    """(mma_m, mma_n, split_k, stages, pf, nacc, lean_smem[, ro]) -> (SplitKTactic, lean_smem)."""
    L = _lean()
    ro = int(t[7]) if len(t) > 7 else 0
    return L.SplitKTactic(t[0], t[1], t[2], t[3], t[4], 1, t[5], ro), bool(t[6])


def _entry(x, weight, bias, addend, eng):
    """(m, n, k, t_engaged, tactics_to_compile) for a tabled call, else None. t_engaged is this call's row in the
    current set (None if that set has no row, or M11_D_ONLY excludes the GEMM); tactics_to_compile are the distinct
    rows of every set (M11_D_PRE), or just t_engaged."""
    import torch

    if bias is not None or addend is not None or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if weight.dim() != 2 or not x.is_cuda:
        return None
    n, k = weight.shape
    if x.shape[-1] != k:
        return None
    m = x.numel() // k
    te = None
    if eng:
        only = _S.only()
        if only is None or NAMES.get((n, k)) in only:
            te = _S.table().get((n, k), {}).get(m)
    ts = [te] if te is not None else []
    if _on("M11_D_PRE"):
        for tab in _S.pre_sets():
            t = tab.get((n, k), {}).get(m)
            if t is not None and t not in ts:
                ts.append(t)
    if not ts:
        return None
    if not (x.is_contiguous() and weight.is_contiguous() and x.data_ptr() % 32 == 0 and weight.data_ptr() % 32 == 0):
        _log_once(("layout", m, n, k), "M %d N %d K %d: operand not contiguous / 32B aligned, stock path", m, n, k)
        return None
    return m, n, k, te, ts


def _run(x, weight, m, n, k, t):
    import torch

    tac, lean_smem = _tactic(t)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _lean().run_splitk_dense(x.view(m, k), weight.t(), None, out, True, tac, lean_smem=lean_smem)
    return out.view(*x.shape[:-1], n)


def _ref(x, weight, bias, addend):
    import torch

    if bias is not None or addend is not None or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if weight.dim() != 2 or not x.is_cuda or x.shape[-1] != weight.shape[1]:
        return None
    n, k = weight.shape
    m = x.numel() // k
    tab = _S.sets.get(os.environ.get("M11_D_REF_SET", DEFAULT_SET) or DEFAULT_SET, _S.sets[DEFAULT_SET])
    if tab.get((n, k), {}).get(m) is None:
        return None
    _log_once(("ref", m, n, k), "%s M %d: LPG-1 reference arm, torch.mm (cuBLAS)", NAMES.get((n, k)), m)
    return torch.mm(x.reshape(m, k), weight.t()).view(*x.shape[:-1], n)


def _dispatch_around(original, x, weight, bias=None, addend=None):
    import torch

    if os.environ.get("M11_D_REF", "") == "cublas":
        y = _ref(x, weight, bias, addend)
        if y is not None:
            return y
    eng = _on("M11_D")
    if not (eng or _on("M11_D_PRE")):
        return original(x, weight, bias, addend=addend) if addend is not None else original(x, weight, bias)
    e = _entry(x, weight, bias, addend, eng)
    if e is None:
        return original(x, weight, bias, addend=addend) if addend is not None else original(x, weight, bias)
    m, n, k, te, ts = e
    name = NAMES.get((n, k))
    capturing = torch.cuda.is_current_stream_capturing()
    y = None
    if not capturing:
        for t in ts:  # eager: compile (and run once on this device) every missing tactic
            key = (m, n, k, t)
            if key in _S.compiled:
                continue
            yt = _run(x, weight, m, n, k, t)
            _S.compiled.add(key)
            _log_once(("comp", key), "%s M %d N %d K %d: compiled g1 tactic %s", name, m, n, k, t)
            if t == te:
                y = yt
    if te is None:
        return original(x, weight, bias)
    if (m, n, k, te) not in _S.compiled:
        _log_once(("nocomp", m, n, k, te), "%s M %d: first seen inside graph capture, no compiled kernel, stock path",
                  name, m)
        return original(x, weight, bias)
    _S.n_engaged += 1
    _log_once(("use", m, n, k, te, capturing), "%s M %d engaged %s (%s)", name, m, te,
              "capture" if capturing else "eager")
    return y if y is not None else _run(x, weight, m, n, k, te)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if not (_on("M11_D") or _on("M11_D_PRE") or _on("M11_DYN") or os.environ.get("M11_D_REF", "")):
        logger.warning("m11 plugin %s loaded (md5 %s): nothing (M11_D / M11_D_PRE / M11_DYN unset)", RELEASE, _pkg_md5())
        return
    HookRegistry.register("sglang.srt.layers.quantization.unquant._bf16_gemm_dispatch_impl", _dispatch_around,
                          HookType.AROUND)
    rows = {k: sum(len(v) for v in t.values()) for k, t in _S.sets.items()}
    logger.warning("m11 plugin %s loaded (md5 %s): dense dispatch hook (rows %s; M11_D=%s M11_D_PRE=%s "
                   "M11_D_PRE_SETS=%s M11_D_SET=%s only=%s)", RELEASE, _pkg_md5(), rows, os.environ.get("M11_D", "0"), os.environ.get("M11_D_PRE", "0"),
                   os.environ.get("M11_D_PRE_SETS", ""), os.environ.get("M11_D_SET", DEFAULT_SET),
                   os.environ.get("M11_D_ONLY", ""))
