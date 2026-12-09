"""DRAFT-3 SGLang general plugin (SGLang 1119 / mega m45r tree): DFlash drafter GEMM-chain levers, TP8 decode.

Three levers, each read at CALL time (so mab twins A/B them in one server):
  D3_PIN=1   the drafter's five linears (kernel_projection, qkv_proj, o_proj, gate_up_proj, down_proj) at the tabled
             M run fixed split-K tactics (tables.py set D3_SET; flashinfer dense split-K copy or TRT's batch split-K
             reduce-scatter copy) instead of the served dispatch. D3_ONLY=kp,qkv,o,gu,dn restricts ('+' also splits).
  D3_CONV=1  DFlashGroupedConv.prepare at the tabled M: TRT conv_coef_gemm (kernel_projection GEMM with the input-side
             convolution in its epilogue, "sgl" arithmetic = bitwise SGLang's Triton dflash_grouped_conv of the BF16
             coefficients; side-1 coefficients stored as the GEMM output).
  D3_GUS=1   DFlashMLP.forward at the tabled M: TRT gate_up_silu_gemm (gate_up GEMM with SiLU-and-mul in its epilogue,
             "sgl" arithmetic = bitwise the served JIT SiluAndMul of the BF16 GEMM output), then down_proj.
Install / load-time:
  D3=1            install the hooks (else the plugin does nothing)
  D3_INPLACE=1    (default) interleave kernel_projection side 0 and gate_up rows IN PLACE at load (no extra memory);
                  every drafter consumer of those weights goes through the hooked prepare / forward, which un-permute
                  the GEMM output when its lever is off or the M is untabled (bitwise the stock layout).
                  D3_INPLACE=0: interleaved COPIES (+~0.9 GB/rank), stock weights untouched (mab A arm = pure stock).
                  In-place is refused (copies used) when MUSE_VR_DRAFT_BOUNDARY=1 (mega reads those weights directly).
  D3_PRE=1        (default) JIT-compile every tabled kernel of every set at load (eager, zeros), so no capture ever
                  meets a cold kernel; a tabled call first seen inside a capture with no compiled kernel runs stock.
Numerics (Q2): GEMMs are FP32 accumulation of exact K slices + fixed-order DSMEM reduce + one BF16 rounding (same class
as the served split-K rows); conv / SiLU epilogues are bitwise the served kernels on those outputs; deterministic.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("draft3_plugin")
VERSION = "d3v3"
OPN = {"kernel_projection": "kp", "qkv_proj": "qkv", "o_proj": "o", "gate_up_proj": "gu", "down_proj": "dn"}


def _on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) not in ("", "0")


def _only():
    v = os.environ.get("D3_ONLY", "")
    return set(v.replace("+", ",").split(",")) if v else None


class _S:
    compiled = set()
    bad = set()  # tabled rows whose precompile failed: always stock
    logged = set()
    n_prep = 0
    inplace = None


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("d3: " + msg, *a)


def _ok_x(x):
    return x.dim() == 2 and x.is_contiguous() and x.data_ptr() % 32 == 0


def _ready(key):
    import torch

    if key in _S.compiled:
        return True
    if key in _S.bad:
        return False
    if torch.cuda.is_current_stream_capturing():
        _log_once(("nocomp",) + key, "%s M %d tactic %s first seen inside graph capture, no compiled kernel, stock path",
                  key[0], key[1], key[2])
        return False
    _S.compiled.add(key)  # this eager call compiles it
    _log_once(("comp",) + key, "%s M %d compiled %s", key[0], key[1], key[2])
    return True


def _engaged(key):
    import torch

    _log_once(("use",) + key + (torch.cuda.is_current_stream_capturing(),), "%s M %d engaged %s (%s)", key[0], key[1],
              key[2], "capture" if torch.cuda.is_current_stream_capturing() else "eager")


# ---------------- linear apply (pins) ----------------
def _apply_around(original, self_, layer, x, bias=None, *args, **kwargs):
    op = getattr(layer, "_d3_op", None)
    if op is None or bias is not None or args or kwargs or not _on("D3_PIN"):
        return original(self_, layer, x, bias, *args, **kwargs)
    only = _only()
    if only is not None and op not in only:
        return original(self_, layer, x, bias)
    from . import kern, tables

    m = x.numel() // x.shape[-1] if x.dim() >= 1 and x.shape[-1] else 0
    t = tables.pin(op, m)
    if t is None or not _ok_x(x.view(m, x.shape[-1]) if x.dim() != 2 else x):
        return original(self_, layer, x, bias)
    w = layer.weight
    key = (op, m, tuple(t))
    if not _ready(key):
        return original(self_, layer, x, bias)
    _engaged(key)
    return kern.gemm(x.reshape(m, x.shape[-1]), w, t).view(*x.shape[:-1], w.shape[0])


# ---------------- grouped conv prepare (conv_coef) ----------------
def _prepare_around(original, self_, hidden_states):
    d3 = getattr(self_, "_d3", None)
    if d3 is None or hidden_states.dim() != 2:
        return original(self_, hidden_states)
    from . import kern, tables

    m = hidden_states.shape[0]
    t = tables.cc(m) if _on("D3_CONV") else None
    if t is not None and _ok_x(hidden_states) and self_.block_size > 0:
        key = ("cc", m, tuple(t))
        if _ready(key):
            _engaged(key)
            conv, coef = kern.conv_coef(hidden_states, d3["w_i"], d3["base0"], self_.block_size, t, "sgl")
            return conv, coef.view(m, 2, self_.taps, self_.num_groups)[:, 1]
    if not d3["inplace"]:
        return original(self_, hidden_states)
    # in-place interleaved weight, lever off or untabled M: GEMM (pins apply) + un-permute (bitwise stock layout)
    coef_i = self_.kernel_projection(hidden_states)[0]
    coef = kern.kp_fallback_coef(coef_i.view(m, -1), m)
    _log_once(("ccfb", m), "kp M %d in-place fallback (GEMM + un-permute)", m)
    return self_._convolve(hidden_states, coef[:, 0], side=0), coef[:, 1]


# ---------------- MLP forward (gate_up_silu) ----------------
def _mlp_around(original, self_, x):
    d3 = getattr(self_, "_d3", None)
    if d3 is None or x.dim() != 2:
        return original(self_, x)
    from . import kern, tables

    m = x.shape[0]
    t = tables.gu(m) if _on("D3_GUS") else None
    if t is not None and _ok_x(x):
        key = ("gus", m, tuple(t))
        if _ready(key):
            _engaged(key)
            a = kern.gate_up_silu(x, d3["w_i"], t, "sgl")
            y, _ = self_.down_proj(a)
            return y
    if not d3["inplace"]:
        return original(self_, x)
    gate_up, _ = self_.gate_up_proj(x)
    _log_once(("gufb", m), "gu M %d in-place fallback (GEMM + un-permute)", m)
    y, _ = self_.down_proj(self_.act_fn(kern.gu_fallback(gate_up.view(m, -1))))
    return y


# ---------------- load: tag + interleave + precompile ----------------
def _prep_model(model):
    import torch
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.models import dflash as D

    from . import kern, tables

    inplace = _on("D3_INPLACE", "1")
    if inplace and _on("MUSE_VR_DRAFT_BOUNDARY"):
        logger.warning("d3: MUSE_VR_DRAFT_BOUNDARY=1 reads the drafter weights directly: interleaved COPIES, not in place")
        inplace = False
    _S.inplace = inplace
    n = {"lin": 0, "conv": 0, "mlp": 0}
    extra = 0
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in OPN and hasattr(mod, "weight") and getattr(mod.weight, "dtype", None) == torch.bfloat16 \
                and mod.weight.dim() == 2:
            mod._d3_op = OPN[leaf]
            n["lin"] += 1
        if isinstance(mod, D.DFlashGroupedConv) and not mod.fused:
            w = mod.kernel_projection.weight
            if tuple(w.shape) != (2 * kern._cc.SIDE_ROWS, kern._cc.HIDDEN) or mod.taps != 2 or mod.group_size != 16:
                logger.warning("d3: %s conv shape %s taps %d group %d not the kernel's: stock", name, tuple(w.shape),
                               mod.taps, mod.group_size)
                continue
            base0 = mod.base_kernel[0]
            if base0.dtype != torch.bfloat16 or not base0.is_contiguous():
                base0 = base0.to(torch.bfloat16).contiguous()
            with torch.no_grad():
                if inplace:
                    kern.interleave_kp_(w.data)
                    w_i = w.data
                else:
                    w_i = kern.interleave_kp(w.data)
                    extra += w_i.numel() * 2
            mod._d3 = {"w_i": w_i, "base0": base0, "inplace": inplace}
            n["conv"] += 1
        if isinstance(mod, D.DFlashMLP) and isinstance(getattr(mod, "act_fn", None), SiluAndMul):
            w = mod.gate_up_proj.weight
            if w.dtype != torch.bfloat16 or w.dim() != 2:
                continue
            with torch.no_grad():
                if inplace:
                    kern.interleave_gu_(w.data)
                    w_i = w.data
                else:
                    w_i = kern.interleave_gu(w.data)
                    extra += w_i.numel() * 2
            mod._d3 = {"w_i": w_i, "inplace": inplace}
            n["mlp"] += 1
    torch.cuda.synchronize()
    logger.warning("d3 %s: drafter prepped: %s linears tagged, %d convs, %d MLPs interleaved %s (+%.0f MB copies)",
                   VERSION, n["lin"], n["conv"], n["mlp"], "IN PLACE" if inplace else "as copies", extra / 1e6)
    if _on("D3_PRE", "1"):
        _precompile(model)


def _precompile(model):
    import torch
    from sglang.srt.models import dflash as D

    from . import kern, tables

    convs = [m for m in model.modules() if isinstance(m, D.DFlashGroupedConv) and hasattr(m, "_d3")]
    mlps = [m for m in model.modules() if isinstance(m, D.DFlashMLP) and hasattr(m, "_d3")]
    lins = {}
    for m in model.modules():
        op = getattr(m, "_d3_op", None)
        if op is not None and op not in lins:
            lins[op] = m.weight
    dev = torch.cuda.current_device()
    done = 0
    for kind, op, mm, t in tables.all_rows():
        key = ({"gemm": op, "cc": "cc", "gu": "gus"}[kind], mm, tuple(t))
        if key in _S.compiled:
            continue
        try:
            if kind == "gemm" and op in lins:
                w = lins[op]
                kern.gemm(torch.zeros(mm, w.shape[1], dtype=torch.bfloat16, device=dev), w, t)
            elif kind == "cc" and convs:
                c = convs[0]
                kern.conv_coef(torch.zeros(mm, c._d3["w_i"].shape[1], dtype=torch.bfloat16, device=dev), c._d3["w_i"],
                               c._d3["base0"], c.block_size, t, "sgl")
            elif kind == "gu" and mlps:
                g = mlps[0]
                kern.gate_up_silu(torch.zeros(mm, g._d3["w_i"].shape[1], dtype=torch.bfloat16, device=dev),
                                  g._d3["w_i"], t, "sgl")
            else:
                continue
            _S.compiled.add(key)
            done += 1
        except Exception as e:  # noqa: BLE001
            logger.warning("d3: precompile %s M %d %s FAILED %r: stock at that row", key[0], mm, t, e)
            _S.bad.add(key)
    torch.cuda.synchronize()
    logger.warning("d3 %s: precompiled %d tabled kernels", VERSION, done)


def _load_after(result, self_, *args, **kwargs):
    try:
        model = getattr(self_, "model", None)
        if model is not None and getattr(self_, "is_draft_worker", False) and type(model).__name__.find("DFlash") >= 0:
            _prep_model(model)
    except Exception:  # noqa: BLE001
        logger.exception("d3: drafter prep failed")
        raise
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from . import tables

    if not _on("D3"):
        logger.warning("draft3 plugin %s loaded: nothing (D3 unset)", VERSION)
        return
    HookRegistry.register("sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply", _apply_around,
                          HookType.AROUND)
    HookRegistry.register("sglang.srt.models.dflash.DFlashGroupedConv.prepare", _prepare_around, HookType.AROUND)
    HookRegistry.register("sglang.srt.models.dflash.DFlashMLP.forward", _mlp_around, HookType.AROUND)
    HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.load_model", _load_after,
                          HookType.AFTER)
    logger.warning("draft3 plugin %s loaded: drafter hooks (D3_PIN=%s D3_CONV=%s D3_GUS=%s D3_SET=%s D3_ONLY=%s "
                   "D3_INPLACE=%s D3_PRE=%s)", VERSION, os.environ.get("D3_PIN", "0"), os.environ.get("D3_CONV", "0"),
                   os.environ.get("D3_GUS", "0"), os.environ.get("D3_SET", "") or tables.DEFAULT_SET, os.environ.get("D3_ONLY", ""),
                   os.environ.get("D3_INPLACE", "1"), os.environ.get("D3_PRE", "1"))
