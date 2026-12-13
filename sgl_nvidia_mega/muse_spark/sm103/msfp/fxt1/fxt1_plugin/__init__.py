# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""fxt1: TP8 verify MoE-entry pair, the pre_expert GEMM slice and the router logits, on the lean split-K kernel (lean.py).

At T = 8B verify rows the pre GEMM (gemm_ag -> gemm_local -> bf16_gemm_dispatch, [T, 8192] x [512, 8192]^T bf16) and
the router (m9 RK-TC, side stream) run side by side. Served, the two need more than 152 SMs, so the second queues behind
the first. Both GEMMs here run lean.py (the g1 split-K kernel also used by m11: kernel-N tiles up to 64 tokens, cluster split-K
reduce-scatter or row-owner epilogue, need-sized SMEM), at CTA counts that let the pair co-reside with SMs to spare for
the all-gather. The router uses a TF32 build of the same file (_TF32_PATCHES: 4-byte A/B SMEM elements, operands
recast to TFloat32, FP32 out), the operand class of the served router.

- pre: an AROUND hook on unquant._bf16_gemm_dispatch_impl takes N 512, K 8192, bf16, no bias / addend, contiguous
  calls at T in PRE_TAB (136-512).
- router: m9's rk_tc.router_logits (plain path, ctl=None) is replaced at T in RT_TAB (72-512). m9's kernel has no
  tactic above T 256 (rk_tc.MAX_T), so rk_tc.covered / tactic_for are wrapped to admit T 264-512 when the lean32
  router takes the call; a T > 256 call it cannot take runs the stock TF32 F.linear, never m9's kernel. Needs m9's
  router cap at 512 (``m9_plugin.RK_MAX``).
Each tactic compiles on its first eager call (the warmups of graph capture); a tabled call first seen inside capture
without a compiled kernel runs stock, logged once. Engage lines (each rank, once per (path, T, tactic,
capture|eager)): "fxt1: PRE lean engaged M=<m> ..." and "fxt1: RT lean32 engaged T=<t> ...".

Slot ``fxt1`` (its rule: ``runtime/slots.py``; it needs the m9 slot): the dispatch hook and the rk_tc wrappers pass
through (to stock / m9's own functions) unless ``msfp.slot_on("fxt1")``.

Numerics:
- pre: FP32 accumulation of exact K slices, a fixed-order DSMEM reduce and one BF16 rounding of the FP32 sum; the
  class of the served split-K kernels, deterministic.
- router: the same TF32 products and FP32 accumulation as m9's RK-TC router, with a different split-K partition at
  some T (split_k 8 vs 4 at T 72-128 gives logits within 3.5e-5 abs of m9; T 160-256 match m9's split_k 4).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import tempfile

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("fxt1_plugin")
VERSION = "0.5"

T_MIN, T_MAX = 72, 512  # router T range
PRE_T_MIN = 136  # lowest T of the pre: below it the lean pre loses to the served split-K in server
# T (= M rows) -> (mma_m, mma_n, split_k, ab_stages, ro); measured pair winners per T range
_P_HI = (128, 64, 4, 4, 0)  # T 136-256: 4 x ceil(T/64) x 4 = 48-64 CTAs
_R_LO = (64, 64, 8, 3, 1)  # T 72-128 except 96: 4 x ceil(T/64) x 8 = 64 CTAs
_R_96 = (64, 32, 4, 4, 1)  # T 96 only: 4 x 3 x 4 = 48 CTAs, cluster 4
_R_MID = (64, 32, 4, 4, 1)  # T 136-192: 4 x ceil(T/32) x 4 = 80-96 CTAs
_R_HI = (64, 64, 4, 3, 0)  # T 200-256: 4 x ceil(T/64) x 4 = 64 CTAs
PRE_TAB = {t: _P_HI for t in range(PRE_T_MIN, 257, 8)}
RT_TAB = {
    t: (_R_96 if t == 96 else _R_LO if t <= 128 else _R_MID if t <= 192 else _R_HI)
    for t in range(72, 257, 8)
}
# T 264-512 (pre, router); each range takes the winner of its nearest measured T
_P_264, _R_264 = (
    (64, 64, 2, 6, 1),
    (64, 32, 2, 4, 0),
)  # T 264-288 (80 + 72 CTAs at T 264)
_P_320, _R_320 = (128, 64, 2, 4, 0), (64, 64, 4, 3, 0)  # T 296-352 (40 + 80 at T 320)
_P_384, _R_384 = (128, 64, 2, 4, 0), (64, 64, 4, 3, 1)  # T 360-416 (48 + 96 at T 384)
_P_448, _R_448 = (128, 64, 2, 4, 1), (128, 64, 4, 2, 0)  # T 424-480 (56 + 56 at T 448)
_P_512, _R_512 = (64, 128, 2, 4, 1), (128, 64, 4, 2, 0)  # T 488-512 (64 + 64 at T 512)
for _t in range(264, 513, 8):
    _p, _r = (
        (_P_264, _R_264)
        if _t <= 288
        else (_P_320, _R_320)
        if _t <= 352
        else (_P_384, _R_384)
        if _t <= 416
        else (_P_448, _R_448)
        if _t <= 480
        else (_P_512, _R_512)
    )
    PRE_TAB[_t], RT_TAB[_t] = _p, _r
RK_MAX_T = 256  # m9 rk_tc MAX_T: above it m9's kernel is never called
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("fxt1")


_TF32_PATCHES = (
    ("_AB_ELEMENT_BYTES = 2", "_AB_ELEMENT_BYTES = 4"),
    (
        "_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16)",
        "_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16, _torch.float32)",
    ),
    (
        """    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),""",
        """    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(cute.recast_ptr(a.iterator, dtype=cutlass.TFloat32), cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(cute.recast_ptr(b.iterator, dtype=cutlass.TFloat32), cute.select(b.layout, mode=[2, 1, 0])),""",
    ),
)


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


_S = _State()


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("fxt1: " + msg, *a)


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
                raise RuntimeError(
                    "fxt1: lean.py TF32 patch point missing (%r)" % a[:40]
                )
            s = s.replace(a, b, 1)
        # under the recipe's JIT cache (TORCH_EXTENSIONS_DIR) when set, never the node's local temp directory then
        d = tempfile.mkdtemp(
            prefix="fxt1_lean32_%d_" % os.getpid(),
            dir=os.environ.get("TORCH_EXTENSIONS_DIR") or None,
        )
        f = os.path.join(d, "fxt1_lean32.py")
        with open(f, "w") as fh:
            fh.write(s)
        sp = importlib.util.spec_from_file_location("fxt1_lean32", f)
        m = importlib.util.module_from_spec(sp)
        sys.modules["fxt1_lean32"] = m
        sp.loader.exec_module(m)
        _S.l32 = m
    return _S.l32


def _tac(L, t):
    return L.SplitKTactic(t[0], t[1], t[2], t[3], 0, 1, 1, t[4])


def _ok_ptr(*ts):
    return all(t.is_contiguous() and t.data_ptr() % 32 == 0 for t in ts)


# --------------------------------------------------------------------------------------------------------------- pre
def _pre_run(x, weight, m, t):
    import torch

    out = torch.empty((m, 512), dtype=torch.bfloat16, device=x.device)
    _l16().run_splitk_dense(
        x.view(m, 8192), weight.t(), None, out, True, _tac(_l16(), t), lean_smem=True
    )
    return out.view(*x.shape[:-1], 512)


def _dispatch_around(original, x, weight, bias=None, addend=None):
    import torch

    def stock():
        return (
            original(x, weight, bias, addend=addend)
            if addend is not None
            else original(x, weight, bias)
        )

    if bias is not None or addend is not None or not _on():
        return stock()
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or not x.is_cuda
    ):
        return stock()
    if tuple(weight.shape) != (512, 8192) or x.shape[-1] != 8192:
        return stock()
    m = x.numel() // 8192
    t = PRE_TAB.get(m)
    if t is None or not PRE_T_MIN <= m <= T_MAX:
        return stock()
    if not _ok_ptr(x, weight):
        _log_once(
            ("pre_layout", m), "PRE M=%d operand not contiguous / 32B aligned: stock", m
        )
        return stock()
    key = ("pre", m, t)
    capturing = torch.cuda.is_current_stream_capturing()
    y = None
    if key not in _S.compiled and not capturing:
        y = _pre_run(x, weight, m, t)
        _S.compiled.add(key)
        _log_once(("pre_comp", m), "PRE M=%d compiled lean tactic %s", m, t)
    if key not in _S.compiled:
        _log_once(
            ("pre_nocomp", m),
            "PRE M=%d first seen inside graph capture, no compiled kernel: stock",
            m,
        )
        return stock()
    _S.n["pre"] += 1
    _log_once(
        ("pre_use", m, capturing, t),
        "PRE lean engaged M=%d tactic %s (%s)",
        m,
        t,
        "capture" if capturing else "eager",
    )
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

    if not _on():
        return _S.orig_router(x, w, out=out, ctl=ctl)
    orig = _S.orig_router if x.shape[0] <= RK_MAX_T else _big_stock
    tt = x.shape[0]
    t = RT_TAB.get(tt)
    if ctl is not None or t is None or not T_MIN <= tt <= T_MAX:
        return orig(x, w, out=out, ctl=ctl)
    if (
        x.dtype != torch.float32
        or w.dtype != torch.float32
        or tuple(w.shape) != (256, 8192)
        or x.shape[1] != 8192
    ):
        return orig(x, w, out=out, ctl=ctl)
    if not _ok_ptr(x, w) or (out is not None and not _ok_ptr(out)):
        _log_once(
            ("rt_layout", tt),
            "RT T=%d operand not contiguous / 32B aligned: m9 path",
            tt,
        )
        return orig(x, w, out=out, ctl=ctl)
    key = ("rt", tt, t)
    capturing = torch.cuda.is_current_stream_capturing()
    if tt > RK_MAX_T:
        orig = _big_stock  # m9's kernel has no tactic above T 256; the served stock router is TF32 F.linear
    y = None
    if key not in _S.compiled and not capturing:
        y = _rt_run(x, w, out, t)
        _S.compiled.add(key)
        _log_once(("rt_comp", tt), "RT T=%d compiled lean32 tactic %s", tt, t)
    if key not in _S.compiled:
        _log_once(
            ("rt_nocomp", tt),
            "RT T=%d first seen inside graph capture, no compiled kernel: m9 path",
            tt,
        )
        return orig(x, w, out=out, ctl=ctl)
    _S.n["rt"] += 1
    _log_once(
        ("rt_use", tt, capturing, t),
        "RT lean32 engaged T=%d tactic %s (%s)",
        tt,
        t,
        "capture" if capturing else "eager",
    )
    return y if y is not None else _rt_run(x, w, out, t)


def _big_stock(x, w, out=None, ctl=None):
    """The served stock router above T 256 (TF32 F.linear, FP32 out); only reached if a T > 256 call that
    covered() admitted cannot take the lean32 kernel."""
    import torch.nn.functional as F

    _log_once(
        ("rt_big_stock", x.shape[0]),
        "RT T=%d > %d fell back to stock F.linear",
        x.shape[0],
        RK_MAX_T,
    )
    y = F.linear(x, w)
    if out is not None:
        out.copy_(y)
        return out
    return y


def _covered(x, w):
    """rk_tc.covered, plus T RK_MAX_T+1..T_MAX when the lean32 router will take the call."""
    if _S.orig_covered(x, w):
        return True
    if not _on():
        return False
    import torch

    from sgl_nvidia_mega.muse_spark.sm103.msfp.m9 import m9_plugin

    if m9_plugin._rk_pub() or x.dim() != 2 or w.dim() != 2:
        return False
    tt = x.shape[0]
    t = RT_TAB.get(tt)
    if t is None or not (RK_MAX_T < tt <= T_MAX) or not T_MIN <= tt:
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.float32
        or w.dtype != torch.float32
        or tuple(w.shape) != (256, 8192)
        or x.shape[1] != 8192
        or x.device != w.device
        or not _ok_ptr(x, w)
    ):
        return False
    if torch.cuda.is_current_stream_capturing() and ("rt", tt, t) not in _S.compiled:
        _log_once(
            ("rt_big_nocomp", tt),
            "RT T=%d first seen inside graph capture, no compiled kernel: stock router",
            tt,
        )
        return False
    return True


def _tactic_for(t, pub=False):
    if t > RK_MAX_T and not pub and _on():
        return "fxt1-v%s lean32 %s" % (VERSION, RT_TAB.get(t))
    return _S.orig_tactic_for(t, pub=pub)


def _install_router():
    try:
        from sgl_nvidia_mega.muse_spark.sm103.msfp.m9.m9_plugin import rk_tc
    except Exception as e:  # noqa: BLE001
        logger.warning("fxt1: m9_plugin.rk_tc not importable (%s): RT off", e)
        return False
    if getattr(rk_tc.router_logits, "_fxt1", False):
        return True
    _S.orig_router = rk_tc.router_logits
    _router_logits._fxt1 = True
    rk_tc.router_logits = _router_logits
    if int(getattr(rk_tc, "MAX_T", RK_MAX_T)) == RK_MAX_T:
        _S.orig_covered, _S.orig_tactic_for = rk_tc.covered, rk_tc.tactic_for
        rk_tc.covered, rk_tc.tactic_for = _covered, _tactic_for
        logger.warning(
            "fxt1: v%s rk_tc.covered / tactic_for wrapped for T %d-%d (lean32 router, stock F.linear "
            "fallback); needs m9's router cap >= %d",
            VERSION,
            RK_MAX_T + 8,
            T_MAX,
            T_MAX,
        )
    return True


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.quantization.unquant._bf16_gemm_dispatch_impl",
        _dispatch_around,
        HookType.AROUND,
    )
    rt = _install_router()
    HOOK_REFUSAL = ""
    logger.warning(
        "fxt1 plugin v%s loaded: MoE-entry pair hooks (pre dispatch AROUND; router %s; T %s-%s, pre T >= %s)",
        VERSION,
        "patched (m9 rk_tc)" if rt else "OFF",
        T_MIN,
        T_MAX,
        PRE_T_MIN,
    )
