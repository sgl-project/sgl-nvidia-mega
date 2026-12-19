# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-3: fixed split-K tactics and fused epilogues for the DFlash drafter's GEMM chain on the TP8 decode.

At every row count M the tactic table covers (tables.py), the drafter runs:
  pins      the drafter's five linears (kernel_projection, qkv_proj, o_proj, gate_up_proj, down_proj) at a fixed
            split-K tactic (flashinfer dense split-K or TRT batch split-K) instead of the served dispatch.
  conv      DFlashGroupedConv.prepare: TRT conv_coef_gemm, the kernel_projection GEMM with the input-side convolution in
            its epilogue ("sgl" arithmetic = bitwise SGLang's Triton dflash_grouped_conv of the BF16 coefficients;
            side-1 coefficients stored as the GEMM output).
  gate_up   DFlashMLP.gate_up_act: TRT gate_up_silu_gemm, the gate_up GEMM with SiLU-and-mul in its epilogue ("sgl"
            arithmetic = bitwise the served JIT SiluAndMul of the BF16 GEMM output); SGLang's down_proj follows.
Any other M, input layout or module runs stock. The fused kernels read interleaved copies of the kernel_projection
side-0 and gate_up weights made when the draft's weights load (DFlashDraftModel.post_load_weights; the stock weights
stay untouched for every other consumer). Every tabled kernel is compiled there (eager, zeros); a row whose kernel did
not compile runs stock, so no step compiles.
Slot ``draft3`` (``msfp.slot_on``): the hooks register on every GB300 and pass through unless the slot runs (its rule:
``runtime/slots.py``).
Numerics: the GEMMs are FP32 accumulation of exact K slices + fixed-order DSMEM reduce + one BF16 rounding (same class
as the served split-K rows); the conv / SiLU epilogues are bitwise the served kernels on those outputs; deterministic.
"""

from __future__ import annotations

import logging
import weakref

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/layers/activation.py": ("SiluAndMul",),
    "srt/layers/linear.py": ("LinearBase",),
    "srt/layers/quantization/unquant.py": ("UnquantizedLinearMethod", "apply"),
    "srt/models/dflash.py": (
        "DFlashDraftModel",
        "DFlashGroupedConv",
        "DFlashMLP",
        "act_fn",
        "base_kernel",
        "block_size",
        "fused",
        "gate_up_act",
        "gate_up_proj",
        "group_size",
        "kernel_projection",
        "num_groups",
        "post_load_weights",
        "prepare",
        "taps",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("draft3_plugin")
VERSION = "d3v3"
OPN = {
    "kernel_projection": "kp",
    "qkv_proj": "qkv",
    "o_proj": "o",
    "gate_up_proj": "gu",
    "down_proj": "dn",
}


class _S:
    compiled = set()
    bad = set()  # tabled rows whose precompile failed: always stock
    logged = set()
    # This plugin's per-module state, kept off SGLang's modules: linear -> its op name in OPN; conv / MLP -> the
    # interleaved weight copies (and the conv's BF16 side-0 base kernel)
    ops = weakref.WeakKeyDictionary()
    d3 = weakref.WeakKeyDictionary()


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("d3: " + msg, *a)


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("draft3")


def _ok_x(x):
    return x.dim() == 2 and x.is_contiguous() and x.data_ptr() % 32 == 0


def _ready(key):
    if key in _S.compiled:
        return True
    _log_once(
        ("nocomp",) + key,
        "%s M %d tactic %s not compiled at load, stock path",
        key[0],
        key[1],
        key[2],
    )
    return False


def _engaged(key):
    import torch

    _log_once(
        ("use",) + key + (torch.cuda.is_current_stream_capturing(),),
        "%s M %d engaged %s (%s)",
        key[0],
        key[1],
        key[2],
        "capture" if torch.cuda.is_current_stream_capturing() else "eager",
    )


# ---------------- linear apply (pins) ----------------
def _apply_around(original, self_, layer, x, bias=None, *args, **kwargs):
    op = _S.ops.get(layer)
    if op is None or bias is not None or args or kwargs or not _on():
        return original(self_, layer, x, bias, *args, **kwargs)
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
    d3 = _S.d3.get(self_)
    if d3 is None or hidden_states.dim() != 2 or not _on():
        return original(self_, hidden_states)
    from . import kern, tables

    m = hidden_states.shape[0]
    t = tables.cc(m)
    if t is not None and _ok_x(hidden_states) and self_.block_size > 0:
        key = ("cc", m, tuple(t))
        if _ready(key):
            _engaged(key)
            conv, coef = kern.conv_coef(
                hidden_states, d3["w_i"], d3["base0"], self_.block_size, t, "sgl"
            )
            return conv, coef.view(m, 2, self_.taps, self_.num_groups)[:, 1]
    return original(self_, hidden_states)


# ---------------- MLP gate_up + activation (gate_up_silu) ----------------
def _gate_up_act_around(original, self_, x):
    if not _on():
        return original(self_, x)
    d3 = _S.d3.get(self_)
    if d3 is None or x.dim() != 2:
        return original(self_, x)
    from . import kern, tables

    m = x.shape[0]
    t = tables.gu(m)
    if t is not None and _ok_x(x):
        key = ("gus", m, tuple(t))
        if _ready(key):
            _engaged(key)
            return kern.gate_up_silu(x, d3["w_i"], t, "sgl")
    return original(self_, x)


# ---------------- load: tag + interleaved copies + precompile ----------------
def _prep_model(model):
    import sglang.srt.models.dflash as D
    import torch
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.linear import LinearBase

    from . import kern

    n = {"lin": 0, "conv": 0, "mlp": 0}
    extra = 0
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        weight = mod.weight if isinstance(mod, LinearBase) else None
        if (
            leaf in OPN
            and weight is not None
            and weight.dtype == torch.bfloat16
            and weight.dim() == 2
        ):
            _S.ops[mod] = OPN[leaf]
            n["lin"] += 1
        if isinstance(mod, D.DFlashGroupedConv) and not mod.fused:
            w = mod.kernel_projection.weight
            if (
                tuple(w.shape) != (2 * kern._cc.SIDE_ROWS, kern._cc.HIDDEN)
                or mod.taps != 2
                or mod.group_size != 16
            ):
                logger.warning(
                    "d3: %s conv shape %s taps %d group %d not the kernel's: stock",
                    name,
                    tuple(w.shape),
                    mod.taps,
                    mod.group_size,
                )
                continue
            base0 = mod.base_kernel[0]
            if base0.dtype != torch.bfloat16 or not base0.is_contiguous():
                base0 = base0.to(torch.bfloat16).contiguous()
            with torch.no_grad():
                w_i = kern.interleave_kp(w.data)
                extra += w_i.numel() * 2
            _S.d3[mod] = {"w_i": w_i, "base0": base0}
            n["conv"] += 1
        if isinstance(mod, D.DFlashMLP) and isinstance(mod.act_fn, SiluAndMul):
            w = mod.gate_up_proj.weight
            if w.dtype != torch.bfloat16 or w.dim() != 2:
                continue
            with torch.no_grad():
                w_i = kern.interleave_gu(w.data)
                extra += w_i.numel() * 2
            _S.d3[mod] = {"w_i": w_i}
            n["mlp"] += 1
    torch.cuda.synchronize()
    logger.warning(
        "d3 %s: drafter prepped: %s linears tagged, %d convs, %d MLPs interleaved %s (+%.0f MB copies)",
        VERSION,
        n["lin"],
        n["conv"],
        n["mlp"],
        "as copies",
        extra / 1e6,
    )
    _precompile(model)


def _precompile(model):
    import sglang.srt.models.dflash as D
    import torch

    from . import kern, tables

    convs = [
        m for m in model.modules() if isinstance(m, D.DFlashGroupedConv) and m in _S.d3
    ]
    mlps = [m for m in model.modules() if isinstance(m, D.DFlashMLP) and m in _S.d3]
    lins = {}
    for m in model.modules():
        op = _S.ops.get(m)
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
                kern.gemm(
                    torch.zeros(mm, w.shape[1], dtype=torch.bfloat16, device=dev), w, t
                )
            elif kind == "cc" and convs:
                c = convs[0]
                kern.conv_coef(
                    torch.zeros(
                        mm, _S.d3[c]["w_i"].shape[1], dtype=torch.bfloat16, device=dev
                    ),
                    _S.d3[c]["w_i"],
                    _S.d3[c]["base0"],
                    c.block_size,
                    t,
                    "sgl",
                )
            elif kind == "gu" and mlps:
                g = mlps[0]
                kern.gate_up_silu(
                    torch.zeros(
                        mm, _S.d3[g]["w_i"].shape[1], dtype=torch.bfloat16, device=dev
                    ),
                    _S.d3[g]["w_i"],
                    t,
                    "sgl",
                )
            else:
                continue
            _S.compiled.add(key)
            done += 1
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "d3: precompile %s M %d %s FAILED %r: stock at that row",
                key[0],
                mm,
                t,
                e,
            )
            _S.bad.add(key)
    torch.cuda.synchronize()
    logger.warning("d3 %s: precompiled %d tabled kernels", VERSION, done)


def _post_load_after(result, model, *args, **kwargs):
    """After every DFlash draft weight load (a loader may load twice: placeholder values, then the checkpoint), so the
    interleaved copies are rebuilt from the weights just loaded; kernels already compiled are not compiled again."""
    if _on():
        try:
            _prep_model(model)
        except Exception:  # noqa: BLE001
            logger.exception("d3: drafter prep failed")
            raise
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from . import tables

    HookRegistry.register(
        "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.apply",
        _apply_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.dflash.DFlashGroupedConv.prepare",
        _prepare_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.dflash.DFlashMLP.gate_up_act",
        _gate_up_act_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.dflash.DFlashDraftModel.post_load_weights",
        _post_load_after,
        HookType.AFTER,
    )
    logger.warning(
        "draft3 plugin %s loaded: drafter hooks (table %s)", VERSION, tables.SET
    )
