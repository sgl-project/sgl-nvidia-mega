# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-6: drafter step-time levers on the TP8 decode.

Slot ``draft6`` (``msfp.slot_on``): every hook registers on GB300 and passes through unless the slot runs (its rule:
``runtime/slots.py``).

The release (d6e1, ``VERSION``): the norm entry trigger and the fused conv finish + add + norm below.

Norm entry trigger: DFlashDecoderLayer.norm_pdl_trigger_at_start answers True for the layer's input / post-attention
  RMSNorm when the successor is the draft3 conv_coef kernel (tabled M, M <= ET_MAX), so SGLang's JIT RMSNorm runs its
  entry-trigger variant (griddepcontrol.launch_dependents at kernel entry as well as after the stores; same template,
  schedule, arithmetic -> bitwise, Q1). That successor is PDL-launched, loads its weight before griddepcontrol.wait and
  does no pre-wait store, so it streams its weight while the norm runs. Only a plain JIT RMSNorm on 2-D contiguous bf16
  rows outside batch-invariant mode is asked; the final model norm is never asked (it is not a layer norm).
Fused conv finish + add + norm: every DFlashGroupedConv.finish_add_norm on the NVIDIA path (stock: norm(finish(h, coef),
  residual) = the Triton dflash_grouped_conv + the JIT fused add RMSNorm) with M <= ``FAN_MAX`` (64) runs ONE
  kernel (norm.conv_finish_add_rmsnorm, csrc/fan.cuh: conv finish + residual add + RMSNorm, PDL, bitwise stock = Q1).
  The attention-side finish already goes through finish_add_norm; DFlashDecoderLayer.defers_output answers True so
  the MLP-side finish (stock: applied at the end of the layer) travels to the consumer's finish_add_norm (next layer's
  input_layernorm, or the model's final norm); a layer with post_self_attn_layernorm keeps the stock answer. In-layer
  norms trigger dependents at entry when the successor is the draft3 conv_coef kernel (as above); the final model norm
  (successor = draft head) and everything else trigger at the end (stock placement).
Every kernel (the entry-trigger plain and fused-add norms, both trigger placements of the fan kernel) is JIT-loaded when the
draft's weights load (DFlashDraftModel.post_load_weights), so no capture compiles.
Engage proof: one line per (norm kind, M, trigger) "d6: fan engaged ..." and per M "d6: ntrig engaged ..." at first
call. Draft side only; the target and the verify path are untouched.
"""

from __future__ import annotations

import logging
import weakref

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/layernorm/norm.py": ("RMSNormMode", "precompile_rmsnorm"),
    "srt/batch_invariant_ops/__init__.py": ("is_batch_invariant_mode_enabled",),
    "srt/layers/layernorm.py": (
        "RMSNorm",
        "forward_cuda(pdl_trigger_at_start)",
        "use_jit_rmsnorm",
        "variance_epsilon",
    ),
    "srt/models/dflash.py": (
        "DFlashDecoderLayer",
        "DFlashDraftModel",
        "DFlashGroupedConv",
        "base_kernel",
        "block_size",
        "config",
        "defers_output",
        "finish_add_norm",
        "fused",
        "group_size",
        "input_layernorm",
        "is_plain_rmsnorm",
        "norm_pdl_trigger_at_start",
        "num_groups",
        "post_attention_layernorm",
        "post_load_weights",
        "post_self_attn_layernorm",
        "taps",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("draft6_plugin")
VERSION = "d6e1"
ET_MAX = 64  # largest M whose in-layer norms trigger dependents at entry
# The fused conv finish + add + norm serves up to this many rows (the entry-trigger bound)
FAN_MAX = 64


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("draft6")


class _S:
    logged = set()
    # The draft layers' in-layer norms -> "input" / "post_attention"; any other norm (the model's final norm) is
    # "final". Kept here, off SGLang's modules.
    tags = weakref.WeakKeyDictionary()


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("d6: " + msg, *a)


def _succ_ok(m: int) -> bool:
    """Entry trigger only where the successor is the draft3 conv_coef kernel (PDL, weight loads before
    griddepcontrol.wait, no pre-wait store); elsewhere (stock kp GEMM, draft head) keep the stock end trigger."""
    if m > ET_MAX:
        return False
    from sgl_nvidia_mega.muse_spark.sm103.msfp.draft3.draft3_plugin import tables

    return tables.cc(m) is not None


def _plain_jit_norm(norm) -> bool:
    from sglang.srt.models.dflash import is_plain_rmsnorm

    return is_plain_rmsnorm(norm) and norm.use_jit_rmsnorm


# ---------------- rung 2b': the in-layer norms' entry trigger ----------------
def _trigger_why(norm, x):
    import torch
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if is_batch_invariant_mode_enabled():
        return "batch-invariant mode"
    if not _plain_jit_norm(norm):
        return "norm not plain JIT RMSNorm"
    if (
        x.dim() != 2
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or x.numel() == 0
    ):
        return "shape / dtype"
    if not _succ_ok(x.size(0)):
        return "successor not the d3 conv_coef (M %d)" % x.size(0)
    return None


def _trigger_around(original, self_, norm, x):
    if not _on() or norm not in _S.tags:
        return original(self_, norm, x)
    why = _trigger_why(norm, x)
    if why is not None:
        _log_once(
            ("stock", _S.tags[norm], why), "ntrig stock %s: %s", _S.tags[norm], why
        )
        return original(self_, norm, x)
    _log_once(
        ("use", _S.tags[norm], x.size(0)),
        "ntrig engaged %s M %d",
        _S.tags[norm],
        x.size(0),
    )
    return True


# ---------------- rung 2e: conv finish + add + norm ----------------
def _fan_why(conv, h, coef, residual, norm):
    import torch
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if is_batch_invariant_mode_enabled():
        return "batch-invariant mode"
    if conv.fused:
        return "ROCm fused conv"
    if not _plain_jit_norm(norm):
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
        tag = _S.tags.get(norm, "final")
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


def _defers_output_around(original, self_, hidden_states):
    """The MLP output convolution travels to the consumer's finish_add_norm (the fused kernel when eligible, the stock
    norm(finish(...)) otherwise, so the result is the same either way)."""
    if not _on() or self_.post_self_attn_layernorm is not None:
        return original(self_, hidden_states)
    _log_once(
        ("defer", hidden_states.size(0)),
        "fan mlp finish deferred M %d",
        hidden_states.size(0),
    )
    return True


# ---------------- load: tag the in-layer norms, load every kernel ----------------
def _post_load_after(result, model, *args, **kwargs):
    if not _on():
        return result
    try:
        import torch
        from sglang.kernels.ops.layernorm.norm import RMSNormMode, precompile_rmsnorm
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.models.dflash import DFlashDecoderLayer

        from . import norm as N6

        n = 0
        for mod in model.modules():
            if isinstance(mod, DFlashDecoderLayer):
                for tag, nm in (
                    ("input", mod.input_layernorm),
                    ("post_attention", mod.post_attention_layernorm),
                ):
                    # exact class: GemmaRMSNorm etc. keep their own forward
                    if type(nm) is RMSNorm:
                        _S.tags[nm] = tag
                        n += 1
        hidden = int(model.config.hidden_size)
        if n:
            for mode in (RMSNormMode.PLAIN, RMSNormMode.FUSED_ADD):
                precompile_rmsnorm(
                    hidden, torch.bfloat16, mode, False, pdl_trigger_at_start=True
                )
            N6.fan_preload(hidden, 16)
        _log_once(
            ("loaded", n),
            "%s: %d in-layer norms tagged; norm and fan kernels loaded",
            VERSION,
            n,
        )
    except Exception:  # noqa: BLE001
        logger.exception("d6: load hook failed")
        raise
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    D = "sglang.srt.models.dflash."
    HookRegistry.register(
        D + "DFlashDraftModel.post_load_weights", _post_load_after, HookType.AFTER
    )
    HookRegistry.register(
        D + "DFlashGroupedConv.finish_add_norm", _fan_around, HookType.AROUND
    )
    HookRegistry.register(
        D + "DFlashDecoderLayer.norm_pdl_trigger_at_start",
        _trigger_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        D + "DFlashDecoderLayer.defers_output", _defers_output_around, HookType.AROUND
    )
    logger.warning(
        "draft6 plugin %s loaded: drafter norm entry trigger + fused conv finish/add/norm",
        VERSION,
    )
