# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-6: drafter step-time levers on the TP8 decode.

D6_VARIANT selects the release (read at register and at draft load):
  "d6e4" (default when unset): the norm entry trigger, the fused conv finish + add + norm and the rope with PDL below.
  "d6e1": the norm entry trigger and the fused conv finish + add + norm only; the rope hook is neither registered nor
          JIT-loaded, and the load lines name d6e1.

Norm entry trigger: the DFlash draft model's in-layer RMSNorms (every DFlashDecoderLayer's input_layernorm and
  post_attention_layernorm; the final model norm is not touched) run the entry-trigger copy of SGLang's JIT RMSNorm
  (norm.py, csrc/rmsnorm_et.cuh: griddepcontrol.launch_dependents at kernel entry instead of after the stores; same
  template, schedule, arithmetic -> bitwise, Q1) when the successor is the draft3 conv_coef kernel (tabled M, M <=
  ET_MAX). That successor is PDL-launched, loads its weight before griddepcontrol.wait and does no pre-wait store, so
  it streams its weight while the norm runs. Only the stock CUDA path's shapes take it (2-D contiguous bf16 x /
  residual, bf16 weight, use_jit_rmsnorm, no post_residual_addition / cast_x_before_out_mul / variance_size_override /
  batch-invariant mode); anything else runs the module's own forward.
Fused conv finish + add + norm: every DFlashGroupedConv.finish_add_norm on the NVIDIA path (stock: norm(finish(h, coef),
  residual) = the Triton dflash_grouped_conv + the JIT fused add RMSNorm) with M <= D6_FAN_MAX (default 64) runs ONE
  kernel (norm.conv_finish_add_rmsnorm, csrc/fan.cuh: conv finish + residual add + RMSNorm, PDL, bitwise stock = Q1).
  The attention-side finish already goes through finish_add_norm; the MLP-side finish (stock: applied at the end of the
  layer) is deferred to the consumer's finish_add_norm (next layer's input_layernorm, or the model's final norm) by an
  AROUND on DFlashDecoderLayer.forward that is a copy of the stock forward with that one change. It is installed only
  if the served dflash.py's DFlashDecoderLayer.forward source md5 is in FWD_MD5 (else the MLP side stays stock and is
  logged), and a layer with post_self_attn_layernorm / post_feedforward_layernorm runs the stock forward. In-layer
  norms trigger dependents at entry when the successor is the draft3 conv_coef kernel (as above); the final model norm
  (successor = draft head) and everything else trigger at the end (stock placement).
Rope with PDL (d6e4): the DFlash drafter's QK RMSNorm + neox RoPE (DFlashAttention.forward's table_qk_norm_rope_ call,
  which it imports at call time) runs rope.table_qk_norm_rope_pdl = SGLang's Triton kernel body verbatim (same grid /
  heads per program / warps / expression forms -> bitwise stock, Q1) launched with PDL: gdc_wait then
  gdc_launch_dependents at entry, so the PDL attention after it overlaps the rope. A HookRegistry AROUND on
  table_qk_norm_rope_ takes only calls whose q_weight is a DFlash drafter q_norm weight (data_ptr recorded at draft
  load) on the stock path (rope.eligible); every other call (target model, other modes, any call before the draft
  load) runs the original function.
Every kernel (both trigger placements of the plain and fused-add norms and of the fan kernel; the rope) is JIT-loaded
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
        "DFlashAttention",
        "DFlashDecoderLayer",
        "_is_plain_rmsnorm",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("draft6_plugin")
VERSION = "d6e4"
VARIANTS = ("d6e4", "d6e1")
# DFlashDecoderLayer.forward source md5 (text from "    def forward(" to the next class, rstrip + newline), served trees
FWD_MD5 = {
    "e21ae258f56d023780d8dfb355e2256c",  # SGLang 1119
    # SGLang 1207 (11249fb5): 1119 plus the optional post_self_attn_layernorm / post_feedforward_layernorm
    # branches; _layer_forward_around runs the stock forward for a layer that has either norm
    "ddee41ceb3a6cd20e963a3c0f9c989ec",
}
ET_MAX = 64  # largest M whose in-layer norms trigger dependents at entry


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


def _variant() -> str:
    """D6_VARIANT (read at register and at draft load): "d6e4" (default) or "d6e1"."""
    v = os.environ.get("D6_VARIANT", "").strip() or VERSION
    if v not in VARIANTS:
        raise ValueError("D6_VARIANT=%r: expected one of %s" % (v, ", ".join(VARIANTS)))
    return v


class _S:
    logged = set()
    fwd_ok = False
    fwd_md5 = "?"
    rope_w = frozenset()
    rope_on = False  # set at draft load once rope_w holds the drafter q_norm weights (d6e4 only)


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
        from sgl_nvidia_mega.muse_spark.msfp.draft3.draft3_plugin import tables

        return tables.cc(m) is not None
    except Exception:  # noqa: BLE001
        return False


def _wrap_norm(norm, tag):
    """Instance-level forward wrapper (nn.Module.__call__ -> instance attr 'forward'); the class is untouched."""
    import torch

    from . import norm as N6

    orig = norm.forward
    w = norm.weight
    eps = float(norm.variance_epsilon)

    def forward(x, residual=None, post_residual_addition=None, *a, **kw):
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

    norm.forward = forward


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
    if h.size(0) > int(os.environ.get("D6_FAN_MAX", "64")):
        return "M > D6_FAN_MAX"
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
    if not _S.fwd_ok:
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


ROPE_TARGET = "sglang.kernels.ops.attention.table_qk_norm_rope.table_qk_norm_rope_"


def _rope_around(
    original,
    qkv,
    positions,
    q_weight,
    k_weight,
    cos_sin_cache,
    num_q_heads,
    num_k_heads,
    head_dim,
    eps,
    *,
    match_cuda=False,
    axis_map=None,
    kv_out=None,
):
    """AROUND on table_qk_norm_rope_ (stock signature). DFlashAttention.forward imports the function at call
    time, so it reaches this wrapper. Takes only calls whose q_weight is a drafter q_norm weight recorded at draft load
    (_install_rope); every other call (target model, other modes, any call before the draft load) runs the original
    with the same arguments."""
    if _S.rope_on and int(q_weight.data_ptr()) in _S.rope_w:
        from . import rope as R6

        why = R6.eligible(
            qkv,
            positions,
            q_weight,
            k_weight,
            cos_sin_cache,
            match_cuda,
            axis_map,
            kv_out,
        )
        if why is None:
            import torch

            mode = "capture" if torch.cuda.is_current_stream_capturing() else "eager"
            _log_once(
                ("rope", int(qkv.shape[0]), mode),
                "rope pdl engaged T %d heads %d+%d (%s)",
                int(qkv.shape[0]),
                int(num_q_heads),
                int(num_k_heads),
                mode,
            )
            R6.table_qk_norm_rope_pdl(
                qkv,
                positions,
                q_weight,
                k_weight,
                cos_sin_cache,
                num_q_heads,
                num_k_heads,
                head_dim,
                eps,
                use_gdc=True,
            )
            return None
        _log_once(("rope_stock", why), "rope stock (%s)", why)
    return original(
        qkv,
        positions,
        q_weight,
        k_weight,
        cos_sin_cache,
        num_q_heads,
        num_k_heads,
        head_dim,
        eps,
        match_cuda=match_cuda,
        axis_map=axis_map,
        kv_out=kv_out,
    )


def _install_rope(model):
    """At draft load (d6e4): record the drafter q_norm weights _rope_around takes (the AROUND itself is registered
    with the other hooks; HookRegistry applies hooks before any model loads, so a hook registered here would never be
    applied). Returns the number of drafter attention modules taken, or None if not installed."""
    try:
        from sglang.srt.models.dflash import DFlashAttention

        from . import (  # noqa: F401 - the PDL copy must import (Triton) for the wrapper to take calls
            rope as R6,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("d6: rope not installed (%r)", e)
        return None
    ptrs = set()
    for _, mod in model.named_modules():
        if isinstance(mod, DFlashAttention) and getattr(
            mod, "use_table_qk_norm_rope", False
        ):
            w = getattr(getattr(mod, "q_norm", None), "weight", None)
            if w is not None:
                ptrs.add(int(w.data_ptr()))
    _S.rope_w = frozenset(ptrs)
    _S.rope_on = True
    return len(ptrs)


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
        if (
            _variant() == "d6e1"
        ):  # release d6e1: norm entry trigger + fused conv finish only (its load line)
            logger.warning(
                "d6 %s: ntrig wrapped %d norms; fan kernels %s; layer forward md5 %s %s",
                "d6e1",
                n,
                "loaded",
                _S.fwd_md5,
                "pinned" if _S.fwd_ok else "NOT pinned: MLP-side finish stays stock",
            )
            return result
        nr = _install_rope(model)
        if nr:
            from . import rope as R6

            R6.preload(model)
        logger.warning(
            "d6 %s: ntrig wrapped %d norms; fan kernels %s; layer forward md5 %s %s; rope %s",
            VERSION,
            n,
            "loaded",
            _S.fwd_md5,
            "pinned" if _S.fwd_ok else "NOT pinned: MLP-side finish stays stock",
            "n/a" if nr is None else "installed on %d drafter attention modules" % nr,
        )
    except Exception:  # noqa: BLE001
        logger.exception("d6: load hook failed")
        raise
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    variant = _variant()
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
    if _S.fwd_ok:
        HookRegistry.register(
            "sglang.srt.models.dflash.DFlashDecoderLayer.forward",
            _layer_forward_around,
            HookType.AROUND,
        )
    if variant == "d6e4":
        # HookRegistry applies every hook once, after all plugins register and before any model loads, so the AROUND
        # is registered here and stays a pass-through until _install_rope (draft load) records the drafter q_norm
        # weights and sets _S.rope_on.
        HookRegistry.register(ROPE_TARGET, _rope_around, HookType.AROUND)
    logger.warning(
        "draft6 plugin %s loaded (md5 %s): drafter norm entry trigger + fused conv finish/add/norm "
        "(D6_FAN_MAX=%s; layer forward md5 %s %s)",
        variant,
        _pkg_md5(),
        os.environ.get("D6_FAN_MAX", "64"),
        _S.fwd_md5,
        "pinned" if _S.fwd_ok else "NOT pinned",
    )
