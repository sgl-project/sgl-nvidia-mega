"""DRAFT-12 SGLang plugin: pfk = PDL early-weight L2 prefetch in the drafter's ccx / gate_up_silu kernels (P2 (a)).
Rides draft3 (d3c) + draft8 (d8x1 ccx); no SGLang hook of its own. At register it wraps two module functions, each
reading the environment at call time (so mab twins switched at graph capture take effect):
  draft8_plugin.ccx.conv_coef      D12_PF=1: the same ccx kernel at the same tactic plus the weight warp's L2 prefetch
                                   of the CTA's slice remainder before the release (lab1 E1: B6 -10.2 / B8 -7.7 us/step)
  draft3_plugin.kern.gate_up_silu  D12_PFG=<frac> > 0: the same gate_up_silu kernel plus a prefetch of the first frac
                                   of its remainder (lab2 E1g*; default 0 = off: the whole remainder loses, lab1 E2)
and draft8_plugin.hooks._precompile (after d8's precompile: the pfk ccx kernels at the same rows, and pfk gus at the
d3c gu rows when D12_PFG > 0), so both twins exist before capture.
Numerics: Q1 (prefetch hints only; tiles, MMA order, reduce and epilogue as the served kernels): bitwise.
Env: D12 (master), D12_PF, D12_PFG, D12_MMIN / D12_MMAX (24 / 64), D12_PRE (1).
D12_FNX=1 (independent of D12): the fx-T pre-head glue hook in fnx.py (D12_FN / D12_TAP per call).
Engage lines (once per key, from inside capture): "d12: pfk ccx engaged M <m> (capture)", "d12: pfk gus engaged ...".
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("draft12_plugin")
VERSION = "d12fn2"


class _S:
    logged = set()


def _pkg_md5():
    import hashlib
    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rel = sorted(os.path.relpath(os.path.join(r, f), d) for r, dn, fs in os.walk(d)
                     if "__pycache__" not in r for f in fs if not f.endswith((".pyc", ".pyo")))
        rows = "".join("%s  ./draft12_plugin/%s\n" % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
                       for f in rel)
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]


def _on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) not in ("", "0")


def _gfrac() -> float:
    try:
        return float(os.environ.get("D12_PFG", "0") or 0)
    except ValueError:
        return 0.0


def _in_range(m: int) -> bool:
    return int(os.environ.get("D12_MMIN", "24")) <= m <= int(os.environ.get("D12_MMAX", "64"))


def _log_once(key, msg, *a):
    if key in _S.logged:
        return
    _S.logged.add(key)
    logger.warning(msg, *a)


def register():
    fnx_ok = None
    if _on("D12_FNX"):  # fx-T pre-head glue (fnx.py, draft12.md s5): independent of the mk pfk riders below
        from . import fnx
        fnx_ok = fnx.register()
    if not _on("D12"):
        logger.warning("draft12 plugin %s loaded (md5 %s): %s", VERSION, _pkg_md5(),
                       "fnx only (installed %s)" % fnx_ok if fnx_ok is not None else "nothing (D12 / D12_FNX unset)")
        return
    import torch
    from sgl_nvidia_mega.muse_spark.msfp.draft3.draft3_plugin import kern as K3
    from sgl_nvidia_mega.muse_spark.msfp.draft3.draft3_plugin import tables as T3
    from draft8_plugin import ccx as CX
    from draft8_plugin import hooks as H8
    from . import pfk as PF

    orig_ccx, orig_gus, orig_pre = CX.conv_coef, K3.gate_up_silu, H8._precompile

    def conv_coef(x, w_i, base0, block, tac, mode="sgl", pdl=True, out=None):
        if _on("D12_PF") and _in_range(x.shape[0]):
            cap = torch.cuda.is_current_stream_capturing()
            _log_once(("cc", x.shape[0], cap), "d12: pfk ccx engaged M %d (%s)", x.shape[0],
                      "capture" if cap else "eager")
            return PF.conv_coef(x, w_i, base0, block, tuple(tac), mode, pdl, out)
        return orig_ccx(x, w_i, base0, block, tac, mode, pdl, out)

    def gate_up_silu(x, w_i, tac, mode="sgl", pdl=True, out=None):
        f = _gfrac()
        if f > 0 and _in_range(x.shape[0]):
            cap = torch.cuda.is_current_stream_capturing()
            _log_once(("gu", x.shape[0], f, cap), "d12: pfk gus engaged M %d frac %.2f (%s)", x.shape[0], f,
                      "capture" if cap else "eager")
            return PF.gate_up_silu(x, w_i, tac, mode, pdl, out, frac=f)
        return orig_gus(x, w_i, tac, mode, pdl, out)

    def _precompile(model, CX_, T3_, H3_):
        r = orig_pre(model, CX_, T3_, H3_)
        if _on("D12_PRE", "1"):
            _pre(model, PF, T3, H8)
        return r

    CX.conv_coef, K3.gate_up_silu, H8._precompile = conv_coef, gate_up_silu, _precompile
    logger.warning("draft12 plugin %s loaded (md5 %s): pfk ccx / gus (D12_PF=%s D12_PFG=%s D12_MMIN=%s D12_MMAX=%s)",
                   VERSION, _pkg_md5(), os.environ.get("D12_PF", "0"), os.environ.get("D12_PFG", "0"),
                   os.environ.get("D12_MMIN", "24"), os.environ.get("D12_MMAX", "64"))


def _pre(model, PF, T3, H8):
    """pfk ccx at every d8 table row in range, pfk gus at every d3c gu row in range (eager, zeros)."""
    import torch
    convs = [mod for mod in model.modules() if getattr(mod, "_d3", None) is not None and hasattr(mod, "block_size")
             and "w_i" in mod._d3 and "base0" in mod._d3]
    mlps = [mod for mod in model.modules() if getattr(mod, "_d3", None) is not None and "w_i" in mod._d3
            and "base0" not in mod._d3]
    dev = torch.cuda.current_device()
    done, bad = 0, []
    mmin, mmax = int(os.environ.get("D12_MMIN", "24")), int(os.environ.get("D12_MMAX", "64"))
    if convs:
        c = convs[0]
        for m in range(mmin, mmax + 1, 8):
            t = H8.d8_table(m)
            if t is None:
                continue
            try:
                PF.conv_coef(torch.zeros(m, c._d3["w_i"].shape[1], dtype=torch.bfloat16, device=dev), c._d3["w_i"],
                             c._d3["base0"], c.block_size, H8._fitted(t), "sgl")
                done += 1
            except Exception as e:  # noqa: BLE001
                bad.append(("cc", m, repr(e)[:120]))
    f = _gfrac()
    if f > 0 and mlps:
        g = mlps[0]
        for m in range(mmin, mmax + 1, 8):
            t = T3.gu(m)
            if t is None:
                continue
            try:
                PF.gate_up_silu(torch.zeros(m, g._d3["w_i"].shape[1], dtype=torch.bfloat16, device=dev),
                                g._d3["w_i"], t, "sgl", frac=f)
                done += 1
            except Exception as e:  # noqa: BLE001
                bad.append(("gu", m, repr(e)[:120]))
    torch.cuda.synchronize()
    logger.warning("d12 %s: precompiled %d pfk kernels (%d failed%s)", VERSION, done, len(bad),
                   (": %s" % bad[:3]) if bad else "")
