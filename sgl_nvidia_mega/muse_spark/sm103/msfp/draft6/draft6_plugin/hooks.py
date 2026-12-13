# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-6: drafter step-time levers on the TP8 decode.

Slot ``draft6`` (``msfp.slot_on``): every hook registers on GB300 and passes through unless the slot runs (its rule:
``runtime/slots.py``).

The release (d6e1, ``VERSION``): the norm entry trigger and the fused conv finish + add + norm below.

Norm entry trigger: the DFlash draft model's in-layer RMSNorms (every DFlashDecoderLayer's input_layernorm and
  post_attention_layernorm; the final model norm is not touched) run the entry-trigger copy of SGLang's JIT RMSNorm
  (norm.py, csrc/rmsnorm_et.cuh: griddepcontrol.launch_dependents at kernel entry instead of after the stores; same
  template, schedule, arithmetic -> bitwise, Q1) when the successor is the draft3 conv_coef kernel (tabled M, M <=
  ET_MAX). That successor is PDL-launched, loads its weight before griddepcontrol.wait and does no pre-wait store, so
  it streams its weight while the norm runs. Only the stock CUDA path's shapes take it (2-D contiguous bf16 x /
  residual, bf16 weight, use_jit_rmsnorm, no post_residual_addition / cast_x_before_out_mul / variance_size_override /
  batch-invariant mode); anything else runs the module's own forward.
Fused conv finish + add + norm: every DFlashGroupedConv.finish_add_norm on the NVIDIA path (stock: norm(finish(h, coef),
  residual) = the Triton dflash_grouped_conv + the JIT fused add RMSNorm) with M <= ``FAN_MAX`` (64) runs ONE
  kernel (norm.conv_finish_add_rmsnorm, csrc/fan.cuh: conv finish + residual add + RMSNorm, PDL, bitwise stock = Q1).
  The attention-side finish already goes through finish_add_norm; the MLP-side finish (stock: applied at the end of the
  layer) is deferred to the consumer's finish_add_norm (next layer's input_layernorm, or the model's final norm) by an
  AROUND on DFlashDecoderLayer.forward that is a copy of the stock forward with that one change. It is installed only
  if the served dflash.py's DFlashDecoderLayer.forward source md5 is in FWD_MD5 (else the MLP side stays stock and is
  logged), and a layer with post_self_attn_layernorm / post_feedforward_layernorm runs the stock forward. In-layer
  norms trigger dependents at entry when the successor is the draft3 conv_coef kernel (as above); the final model norm
  (successor = draft head) and everything else trigger at the end (stock placement). The two in-layer norms of each
  draft layer are overridden per instance through ``msfp.instance_hooks`` (HookRegistry), on ``RMSNorm.forward``.
Every kernel (both trigger placements of the plain and fused-add norms and of the fan kernel) is JIT-loaded
at draft load, so no capture compiles.
Engage proof: one line per (layer kind, M, mode) "d6: ntrig engaged ..." at first call; "d6: ntrig wrapped N norms" at
load (N = 2 x layers). Draft side only; the target and the verify path are untouched.
"""

from __future__ import annotations

import logging
import os

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/batch_invariant_ops/__init__.py": ("is_batch_invariant_mode_enabled",),
    "srt/layers/layernorm.py": ("RMSNorm",),
    "srt/models/dflash.py": (
        "DFlashDecoderLayer",
        "_is_plain_rmsnorm",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("draft6_plugin")
VERSION = "d6e1"
# DFlashDecoderLayer.forward source md5 (text from "    def forward(" to the next class, rstrip + newline), served trees
FWD_MD5 = {
    "e21ae258f56d023780d8dfb355e2256c",  # SGLang 1119
    # SGLang 1207 (11249fb5): 1119 plus the optional post_self_attn_layernorm / post_feedforward_layernorm
    # branches; _layer_forward_around runs the stock forward for a layer that has either norm
    "ddee41ceb3a6cd20e963a3c0f9c989ec",
}
ET_MAX = 64  # largest M whose in-layer norms trigger dependents at entry
# The fused conv finish + add + norm serves up to this many rows (the entry-trigger bound)
FAN_MAX = 64


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("draft6")


def _pkg_md5():
    """md5 (8 hex) over the md5 of every file under draft6_plugin/ (C-sorted), for the load lines."""
    import hashlib

    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rel = sorted(
            os.path.relpath(os.path.join(r, f), d)
            for r, dn, fs in os.walk(d)
            if "__pycache__" not in r
            for f in fs
            if not f.endswith((".pyc", ".pyo"))
        )
        rows = "".join(
            "%s  ./draft6_plugin/%s\n"
            % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
            for f in rel
        )
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]


class _S:
    logged = set()
    fwd_ok = False
    fwd_md5 = "?"


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("d6: " + msg, *a)


def _succ_ok(m: int) -> bool:
    """Entry trigger only where the successor is the draft3 conv_coef kernel (PDL, weight loads before
    griddepcontrol.wait, no pre-wait store); elsewhere (stock kp GEMM, draft head) keep the stock end trigger."""
    if m > ET_MAX:
        return False
    try:
        from sgl_nvidia_mega.muse_spark.sm103.msfp.draft3.draft3_plugin import tables

        return tables.cc(m) is not None
    except Exception:  # noqa: BLE001
        return False


def _wrap_norm(norm, tag):
    """Per-instance override of ``norm.forward`` (``instance_hooks``, RMSNorm.forward); other norms run the class's."""
    import torch

    from sgl_nvidia_mega.muse_spark.sm103.msfp import instance_hooks

    from . import norm as N6

    w = norm.weight
    eps = float(norm.variance_epsilon)

    def forward(orig, x, residual=None, post_residual_addition=None, *a, **kw):
        why = None
        try:
            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

            bim = is_batch_invariant_mode_enabled()
        except Exception:  # noqa: BLE001
            bim = True
        if a or kw or post_residual_addition is not None:
            why = "extra args"
        elif bim:
            why = "batch-invariant mode"
        elif getattr(norm, "variance_size_override", None) is not None or getattr(
            norm, "cast_x_before_out_mul", False
        ):
            why = "variance_size_override / cast_x_before_out_mul"
        elif not getattr(norm, "use_jit_rmsnorm", False):
            why = "use_jit_rmsnorm off"
        elif (
            x.dim() != 2
            or not x.is_contiguous()
            or x.dtype != torch.bfloat16
            or w.dtype != torch.bfloat16
            or x.numel() == 0
        ):
            why = "shape / dtype"
        elif residual is not None and (
            residual.shape != x.shape
            or not residual.is_contiguous()
            or residual.dtype != x.dtype
        ):
            why = "residual shape"
        if why is None and not _on():
            why = "slot off"
        if why is None and not _succ_ok(x.size(0)):
            why = "successor not the d3 conv_coef (M %d)" % x.size(0)
        if why is None:
            cap = torch.cuda.is_current_stream_capturing()
            _log_once(
                ("use", tag, x.size(0), residual is not None, cap),
                "ntrig engaged %s M %d %s (%s)",
                tag,
                x.size(0),
                "fused" if residual is not None else "plain",
                "capture" if cap else "eager",
            )
            if residual is not None:
                N6.fused_add_rmsnorm(x, residual, w.data, eps)
                return x, residual
            out = torch.empty_like(x)
            N6.rmsnorm(x, w.data, out, eps)
            return out
        _log_once(("stock", tag, why), "ntrig stock %s: %s", tag, why)
        return orig(x, residual, post_residual_addition, *a, **kw)

    instance_hooks.push(instance_hooks.RMSNORM_FORWARD, norm, forward)


# ---------------- rung 2e: conv finish + add + norm ----------------
def _fan_why(conv, h, coef, residual, norm):
    import torch

    try:
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

        if is_batch_invariant_mode_enabled():
            return "batch-invariant mode"
    except Exception:  # noqa: BLE001
        return "batch-invariant probe failed"
    import sglang.srt.models.dflash as D

    if getattr(conv, "fused", False):
        return "ROCm fused conv"
    if not D._is_plain_rmsnorm(norm) or not getattr(norm, "use_jit_rmsnorm", False):
        return "norm not plain JIT RMSNorm"
    if (
        h.dim() != 2
        or not h.is_contiguous()
        or h.dtype != torch.bfloat16
        or h.numel() == 0
    ):
        return "hidden shape / dtype"
    if h.size(0) > FAN_MAX:
        return "M > the fused finish's row bound"
    if (
        residual is None
        or residual.shape != h.shape
        or not residual.is_contiguous()
        or residual.dtype != h.dtype
    ):
        return "residual"
    if (
        not torch.is_tensor(coef)
        or coef.dim() != 3
        or coef.size(0) != h.size(0)
        or coef.size(1) != 2
        or coef.size(2) != conv.num_groups
        or coef.stride(2) != 1
        or coef.dtype != torch.bfloat16
    ):
        return "coefficients layout"
    if conv.taps != 2 or conv.group_size != 16 or h.size(1) != conv.num_groups * 16:
        return "taps / group size"
    b = conv.base_kernel
    if b.dtype != torch.bfloat16 or b.dim() != 3 or b[1].stride(-1) != 1:
        return "base kernel dtype / layout"
    return None


def _fan_around(original, self_, hidden_states, coefficients, residual, norm):
    if not _on():
        return original(self_, hidden_states, coefficients, residual, norm)
    why = _fan_why(self_, hidden_states, coefficients, residual, norm)
    if why is None:
        import torch

        from . import norm as N6

        m = hidden_states.size(0)
        tag = getattr(norm, "_d6_tag", "final")
        early = tag != "final" and _succ_ok(m)
        out = N6.conv_finish_add_rmsnorm(
            hidden_states,
            coefficients,
            self_.base_kernel[1],
            residual,
            norm.weight.data,
            float(norm.variance_epsilon),
            int(self_.block_size),
            16,
            early=early,
        )
        cap = torch.cuda.is_current_stream_capturing()
        _log_once(
            ("fan", tag, m, early, cap),
            "fan engaged %s M %d trig %s (%s)",
            tag,
            m,
            "entry" if early else "end",
            "capture" if cap else "eager",
        )
        return out, residual
    _log_once(("fanstock", why), "fan stock: %s", why)
    return original(self_, hidden_states, coefficients, residual, norm)


def _layer_forward_around(
    original,
    self_,
    positions,
    hidden_states,
    forward_batch,
    residual,
    input_conv=None,
    **attn_kwargs,
):
    """Copy of SGLang DFlashDecoderLayer.forward (source md5 in FWD_MD5) with ONE change: the MLP output convolution is
    returned as output_conv (the consumer runs it inside finish_add_norm) instead of applied here. Unpinned source:
    the stock forward."""
    if not _S.fwd_ok or not _on():
        return original(
            self_,
            positions,
            hidden_states,
            forward_batch,
            residual,
            input_conv,
            **attn_kwargs,
        )
    if (
        getattr(self_, "post_self_attn_layernorm", None) is not None
        or getattr(self_, "post_feedforward_layernorm", None) is not None
    ):
        # SGLang 1207's extra norm branches: not part of the copy below -> the stock forward
        _log_once(
            ("post_norms",),
            "fan mlp finish stays stock: layer has post_self_attn / post_feedforward norm",
        )
        return original(
            self_,
            positions,
            hidden_states,
            forward_batch,
            residual,
            input_conv,
            **attn_kwargs,
        )
    if hidden_states.numel() == 0:
        if residual is None:
            residual = hidden_states
        return hidden_states, residual, None
    if residual is None:
        residual = hidden_states
        hidden_states = self_.input_layernorm(hidden_states)
    elif input_conv is not None:
        conv, coefficients = input_conv
        hidden_states, residual = conv.finish_add_norm(
            hidden_states, coefficients, residual, self_.input_layernorm
        )
    else:
        hidden_states, residual = self_.input_layernorm(hidden_states, residual)
    attention_kernel = None
    if self_.attention_conv is not None:
        hidden_states, attention_kernel = self_.attention_conv.prepare(hidden_states)
    attn_out = self_.self_attn(
        positions=positions,
        hidden_states=hidden_states,
        forward_batch=forward_batch,
        **attn_kwargs,
    )
    if attention_kernel is not None:
        hidden_states, residual = self_.attention_conv.finish_add_norm(
            attn_out, attention_kernel, residual, self_.post_attention_layernorm
        )
    else:
        hidden_states, residual = self_.post_attention_layernorm(attn_out, residual)
    mlp_kernel = None
    if self_.mlp_conv is not None:
        hidden_states, mlp_kernel = self_.mlp_conv.prepare(hidden_states)
    hidden_states = self_.mlp(hidden_states)
    if mlp_kernel is None:
        return hidden_states, residual, None
    # deferred (stock: `if self.mlp_conv.fused: return ...` else finish here); the consumer's finish_add_norm runs
    # the fused kernel when eligible and the stock norm(finish(...)) otherwise, so the result is the same either way
    _log_once(
        ("defer", hidden_states.size(0)),
        "fan mlp finish deferred M %d",
        hidden_states.size(0),
    )
    return hidden_states, residual, (self_.mlp_conv, mlp_kernel)


def _fwd_src_md5():
    import hashlib
    import importlib.util

    try:
        s = open(importlib.util.find_spec("sglang.srt.models.dflash").origin).read()
        i = s.index("class DFlashDecoderLayer")
        j = s.index("    def forward(", i)
        k = s.index("\nclass DFlashDraftModel", j)
        return hashlib.md5((s[j:k].rstrip("\n") + "\n").encode()).hexdigest()
    except Exception as e:  # noqa: BLE001
        return "error %r" % (e,)


def _load_after(result, self_, *args, **kwargs):
    try:
        model = getattr(self_, "model", None)
        if (
            model is None
            or not getattr(self_, "is_draft_worker", False)
            or "DFlash" not in type(model).__name__
            or not _on()
        ):
            return result
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.models.dflash import DFlashDecoderLayer

        n = 0
        for name, mod in model.named_modules():
            if isinstance(mod, DFlashDecoderLayer):
                for attr in ("input_layernorm", "post_attention_layernorm"):
                    nm = getattr(mod, attr, None)
                    if (
                        type(nm) is RMSNorm
                    ):  # exact class: GemmaRMSNorm etc. keep their own forward
                        nm._d6_tag = attr[:-10] if attr.endswith("_layernorm") else attr
                        _wrap_norm(nm, nm._d6_tag)
                        n += 1
        if n:
            import torch

            from . import norm as N6

            N6.preload(
                int(model.config.hidden_size) if hasattr(model, "config") else 8192,
                torch.bfloat16,
            )
            N6.fan_preload(
                int(model.config.hidden_size) if hasattr(model, "config") else 8192, 16
            )
        logger.warning(
            "d6 %s: ntrig wrapped %d norms; fan kernels %s; layer forward md5 %s %s",
            VERSION,
            n,
            "loaded",
            _S.fwd_md5,
            "pinned" if _S.fwd_ok else "NOT pinned: MLP-side finish stays stock",
        )
    except Exception:  # noqa: BLE001
        logger.exception("d6: load hook failed")
        raise
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.load_model",
        _load_after,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.models.dflash.DFlashGroupedConv.finish_add_norm",
        _fan_around,
        HookType.AROUND,
    )
    _S.fwd_md5 = _fwd_src_md5()
    _S.fwd_ok = _S.fwd_md5 in FWD_MD5
    # unpinned source: the AROUND runs the stock forward (the MLP-side finish stays stock)
    HookRegistry.register(
        "sglang.srt.models.dflash.DFlashDecoderLayer.forward",
        _layer_forward_around,
        HookType.AROUND,
    )
    logger.warning(
        "draft6 plugin loaded (md5 %s): drafter norm entry trigger + fused conv finish/add/norm "
        "(layer forward md5 %s %s)",
        _pkg_md5(),
        _S.fwd_md5,
        "pinned" if _S.fwd_ok else "NOT pinned",
    )
