"""DRAFT-6 SGLang general plugin (SGLang 1119 / mega tree): drafter step-time levers on the TP8 mk D.

msfp merge (one package for both served releases):
  D6_VARIANT  unset / "d6e4" (default): release d6e4 (draft6-85f15146344bee29, the 2P3D decode), everything below.
              "d6e1": release d6e1 (draft6-29d3aacf6b006c19, the 1P2D decode): rungs 2b' (D6_NTRIG) and 2e (D6_FAN)
              only; the d6e4 additions (rider KE / rung 1c through draft5, rung 1c-b D6_ROPE) are neither installed
              nor JIT-loaded, and the load lines name d6e1. d6e4's code for 2b' / 2e is d6e1's unchanged.
  SGLang 1207: DFlashDecoderLayer.forward gained the optional post_self_attn_layernorm / post_feedforward_layernorm
  branches (None on the Muse DFlash drafter, where the forward is 1119's statement for statement); its md5 is pinned
  too, and a layer that has either norm runs the stock forward. D6_ROPE is a HookRegistry AROUND on
  table_qk_norm_rope_ registered with the other hooks (it passes every call through until the draft load has
  recorded the drafter q_norm weights), instead of a module attribute set at draft load.

Rung 2b' (read at CALL time, i.e. at graph capture, so mab twins A/B it in one server):
  D6_NTRIG=1  the DFlash draft model's in-layer RMSNorms (every DFlashDecoderLayer's input_layernorm and
              post_attention_layernorm: 10 per draft step at 5 layers; the final model norm is NOT touched) run the
              entry-trigger copy of SGLang's JIT RMSNorm (norm.py, csrc/rmsnorm_et.cuh: griddepcontrol.launch_dependents
              at kernel entry instead of after the stores; same template, schedule, arithmetic -> bitwise, Q1). The
              successor (attention_conv / mlp_conv prepare = the d3 conv_coef kernel or the kp GEMM) is PDL-launched,
              loads its weight before griddepcontrol.wait and does no pre-wait store, so it streams its weight while
              the norm runs instead of starting cold. Only the stock CUDA path's shapes take it (2-D contiguous bf16
              x / residual, bf16 weight, use_jit_rmsnorm, no post_residual_addition / cast_x_before_out_mul /
              variance_size_override / batch-invariant mode); anything else runs the module's own forward.
Rung 2e (read at CALL time):
  D6_FAN=1    every DFlashGroupedConv.finish_add_norm on the NVIDIA path (stock: norm(finish(h, coef), residual) = the
              Triton dflash_grouped_conv + the JIT fused add RMSNorm) runs ONE kernel (norm.conv_finish_add_rmsnorm,
              csrc/fan.cuh: conv finish + residual add + RMSNorm, PDL, bitwise stock = Q1). The attention-side finish
              already goes through finish_add_norm; the MLP-side finish (stock: applied at the end of the layer) is
              deferred to the consumer's finish_add_norm (next layer's input_layernorm, or the model's final norm) by
              an AROUND on DFlashDecoderLayer.forward that is a copy of the stock forward with that one change; it is
              installed only if the served dflash.py's DFlashDecoderLayer.forward source md5 is in FWD_MD5 (else the
              MLP side stays stock and is logged). In-layer norms (input / post_attention) trigger dependents at entry
              when the successor is the d3 conv_coef kernel (D3 + D3_CONV on, tabled M, M <= D6_ET_MAX = 64); the final
              model norm (successor = draft head) and everything else trigger at the end (stock placement).
  D6_FAN_MAX  largest M (draft tokens) taken (default 64); larger calls run stock.
Rider KE (read at CALL time; needs draft5_plugin in the stack):
  D6_ATTE=1   draft5's fused draft attention (D5_FUSE) at the B whose FUSE_BY_B variant is r2p4 (B1-3) runs r2p4e = the
              same kernel with griddepcontrol.launch_dependents at entry (bitwise r2p4, DRAFT-5 lab1b; Q1), so the o GEMM
              streams its weight during attention (lab4 KE-K -11.9 / -5.5 us at B2 / B3). Installed by wrapping
              draft5_plugin.hooks._fvariant (a module global looked up per call); D5_FUSE_V set = no change. r2p4e is
              JIT-loaded at draft load.
Rung 1c patch (read at CALL time; needs draft5_plugin in the stack):
  D6_ATTV=1   draft5's fused draft attention at the B whose FUSE_BY_B variant is r1p2e (B4-8) runs
              B >= D6_ATTV_S8 (default 8): s8r1p2pree = the d6 copy (attn.py, csrc/d6_attn.cuh) at 8 splits (one wave at
                B8 instead of two) + preKV (K / V tile loads issued before griddepcontrol.wait) + entry trigger; the
                8-way split-K merge is a reduction-order change only (Q2, <= 1 bf16 ulp; lab6 chain relerr 0.019 at B8,
                in the band of SGLang's own Triton conv_finish_add_rmsnorm 0.009-0.030)
              else (B >= D6_ATTV_MIN, default 4): r1p2pree = d5's own kernel + preKV (bitwise r1p2e, Q1; lab6 chk 0)
              lab6 chain5 (real weights, d6e1 chain K): -4.7 / -4.1 / -27.4 us/step at B4 / B6 / B8.
              Installed by wrapping draft5_plugin.hooks._fvariant (as D6_ATTE) and draft5_plugin.attn.module_append
              (calls with splits != 16 load the d6 copy; d5's kernel static_asserts 16 splits, so nothing served
              changes). D5_FUSE_V set = no change. Both variants JIT-loaded at draft load (D6_PRE).
Rung 1c-b (read at CALL time):
  D6_ROPE=1   the DFlash drafter's QK RMSNorm + neox RoPE (DFlashAttention.forward's table_qk_norm_rope_ call, which it
              imports at call time) runs rope.table_qk_norm_rope_pdl = SGLang 1119's Triton kernel body verbatim (same
              grid / heads per program / warps / expression forms -> bitwise stock, Q1; lab7 chk 0 at B2 / B4 / B8)
              launched with PDL: gdc_wait (griddepcontrol.wait) then gdc_launch_dependents at entry, so the PDL
              attention after it (cluster setup, preKV tile loads) overlaps the rope instead of starting cold after it.
              lab7 chain5 (real weights): -7.9 / -8.0 / -5.4 us/step at B2 / B4 / B8 (stock attention), -10.1 / -9.6
              at B4 / B8 on top of D6_ATTV. Installed by replacing the module attribute
              sglang.kernels.ops.attention.table_qk_norm_rope.table_qk_norm_rope_ with a wrapper that takes only calls
              whose q_weight is a DFlash drafter q_norm weight (data_ptr set at draft load) on the stock path
              (rope.eligible: match_cuda False, no axis_map / kv_out, 1-D unit-stride positions, bf16 2-D qkv with
              unit column stride); every other call (target model, other modes) runs the original function.
Install / load-time:
  D6=1        install (else the plugin does nothing)
  D6_PRE=1    (default) JIT-load both schedules of the plain and fused-add kernels and of the fan kernel (early and
              end trigger) at draft load (no capture compiles)
Engage proof: one line per (layer kind, M, mode) "d6: ntrig engaged ..." at first call; "d6: ntrig wrapped N norms" at
load (N = 2 x layers). Draft side only; the target and the verify path are untouched (Q10 n/a).
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("draft6_plugin")
VERSION = "d6e4"
VARIANTS = ("d6e4", "d6e1")
# DFlashDecoderLayer.forward source md5 (text from "    def forward(" to the next class, rstrip + newline), served trees
FWD_MD5 = {"e21ae258f56d023780d8dfb355e2256c",  # SGLang 1119 (repos/sglang_ctr1119; lab tree m45d1 checked by d6_lab)
           # SGLang 1207 (11249fb5): 1119 plus the optional post_self_attn_layernorm / post_feedforward_layernorm
           # branches; _layer_forward_around runs the stock forward for a layer that has either norm
           "ddee41ceb3a6cd20e963a3c0f9c989ec"}


def _pkg_md5():
    """md5 of this package's MD5SUMS rows (every file under draft6_plugin/, C-sorted), as draft5_plugin."""
    import hashlib

    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rel = sorted(os.path.relpath(os.path.join(r, f), d) for r, dn, fs in os.walk(d)
                     if "__pycache__" not in r for f in fs if not f.endswith((".pyc", ".pyo")))
        rows = "".join("%s  ./draft6_plugin/%s\n" % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
                       for f in rel)
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]


def _on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) not in ("", "0")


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
    rope_hooked = False  # the D6_ROPE AROUND was registered (d6e4)
    rope_on = False  # set at draft load once rope_w holds the drafter q_norm weights (d6e4 only)


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("d6: " + msg, *a)


def _succ_ok(m: int) -> bool:
    """Entry trigger only where the successor is the d3 conv_coef kernel (PDL, weight loads before griddepcontrol.wait,
    no pre-wait store: audited for DRAFT-6 2b'); elsewhere (stock kp GEMM, draft head) keep the stock end trigger."""
    if m > int(os.environ.get("D6_ET_MAX", "64")) or not (_on("D3") and _on("D3_CONV")):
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
        if _on("D6_NTRIG"):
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
            elif getattr(norm, "variance_size_override", None) is not None or getattr(norm, "cast_x_before_out_mul",
                                                                                         False):
                why = "variance_size_override / cast_x_before_out_mul"
            elif not getattr(norm, "use_jit_rmsnorm", False):
                why = "use_jit_rmsnorm off"
            elif x.dim() != 2 or not x.is_contiguous() or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 \
                    or x.numel() == 0:
                why = "shape / dtype"
            elif residual is not None and (residual.shape != x.shape or not residual.is_contiguous()
                                           or residual.dtype != x.dtype):
                why = "residual shape"
            if why is None and not _succ_ok(x.size(0)):
                why = "successor not the d3 conv_coef (M %d)" % x.size(0)
            if why is None:
                cap = torch.cuda.is_current_stream_capturing()
                _log_once(("use", tag, x.size(0), residual is not None, cap), "ntrig engaged %s M %d %s (%s)", tag,
                          x.size(0), "fused" if residual is not None else "plain", "capture" if cap else "eager")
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
    from sglang.srt.models import dflash as D

    if getattr(conv, "fused", False):
        return "ROCm fused conv"
    if not D._is_plain_rmsnorm(norm) or not getattr(norm, "use_jit_rmsnorm", False):
        return "norm not plain JIT RMSNorm"
    if h.dim() != 2 or not h.is_contiguous() or h.dtype != torch.bfloat16 or h.numel() == 0:
        return "hidden shape / dtype"
    if h.size(0) > int(os.environ.get("D6_FAN_MAX", "64")):
        return "M > D6_FAN_MAX"
    if residual is None or residual.shape != h.shape or not residual.is_contiguous() or residual.dtype != h.dtype:
        return "residual"
    if not torch.is_tensor(coef) or coef.dim() != 3 or coef.size(0) != h.size(0) or coef.size(1) != 2 \
            or coef.size(2) != conv.num_groups or coef.stride(2) != 1 or coef.dtype != torch.bfloat16:
        return "coefficients layout"
    if conv.taps != 2 or conv.group_size != 16 or h.size(1) != conv.num_groups * 16:
        return "taps / group size"
    b = conv.base_kernel
    if b.dtype != torch.bfloat16 or b.dim() != 3 or b[1].stride(-1) != 1:
        return "base kernel dtype / layout"
    return None


def _fan_around(original, self_, hidden_states, coefficients, residual, norm):
    if _on("D6_FAN"):
        why = _fan_why(self_, hidden_states, coefficients, residual, norm)
        if why is None:
            import torch

            from . import norm as N6

            m = hidden_states.size(0)
            tag = getattr(norm, "_d6_tag", "final")
            early = tag != "final" and _succ_ok(m)
            out = N6.conv_finish_add_rmsnorm(hidden_states, coefficients, self_.base_kernel[1], residual,
                                             norm.weight.data, float(norm.variance_epsilon), int(self_.block_size),
                                             16, early=early)
            cap = torch.cuda.is_current_stream_capturing()
            _log_once(("fan", tag, m, early, cap), "fan engaged %s M %d trig %s (%s)", tag, m,
                      "entry" if early else "end", "capture" if cap else "eager")
            return out, residual
        _log_once(("fanstock", why), "fan stock: %s", why)
    return original(self_, hidden_states, coefficients, residual, norm)


def _layer_forward_around(original, self_, positions, hidden_states, forward_batch, residual, input_conv=None,
                          **attn_kwargs):
    """Copy of SGLang 1119 DFlashDecoderLayer.forward (source md5 in FWD_MD5) with ONE change: with D6_FAN on, the MLP
    output convolution is returned as output_conv (the consumer runs it inside finish_add_norm) instead of applied
    here. Off: the stock forward."""
    if not (_on("D6_FAN") and _S.fwd_ok):
        return original(self_, positions, hidden_states, forward_batch, residual, input_conv, **attn_kwargs)
    if getattr(self_, "post_self_attn_layernorm", None) is not None or \
            getattr(self_, "post_feedforward_layernorm", None) is not None:
        # SGLang 1207's extra norm branches: not part of the copy below -> the stock forward
        _log_once(("post_norms",), "fan mlp finish stays stock: layer has post_self_attn / post_feedforward norm")
        return original(self_, positions, hidden_states, forward_batch, residual, input_conv, **attn_kwargs)
    if hidden_states.numel() == 0:
        if residual is None:
            residual = hidden_states
        return hidden_states, residual, None
    if residual is None:
        residual = hidden_states
        hidden_states = self_.input_layernorm(hidden_states)
    elif input_conv is not None:
        conv, coefficients = input_conv
        hidden_states, residual = conv.finish_add_norm(hidden_states, coefficients, residual, self_.input_layernorm)
    else:
        hidden_states, residual = self_.input_layernorm(hidden_states, residual)
    attention_kernel = None
    if self_.attention_conv is not None:
        hidden_states, attention_kernel = self_.attention_conv.prepare(hidden_states)
    attn_out = self_.self_attn(positions=positions, hidden_states=hidden_states, forward_batch=forward_batch,
                               **attn_kwargs)
    if attention_kernel is not None:
        hidden_states, residual = self_.attention_conv.finish_add_norm(attn_out, attention_kernel, residual,
                                                                       self_.post_attention_layernorm)
    else:
        hidden_states, residual = self_.post_attention_layernorm(attn_out, residual)
    mlp_kernel = None
    if self_.mlp_conv is not None:
        hidden_states, mlp_kernel = self_.mlp_conv.prepare(hidden_states)
    hidden_states = self_.mlp(hidden_states)
    if mlp_kernel is None:
        return hidden_states, residual, None
    # D6: deferred (stock: `if self.mlp_conv.fused: return ...` else finish here); the consumer's finish_add_norm runs
    # the fused kernel when eligible and the stock norm(finish(...)) otherwise, so the result is the same either way
    _log_once(("defer", hidden_states.size(0)), "fan mlp finish deferred M %d", hidden_states.size(0))
    return hidden_states, residual, (self_.mlp_conv, mlp_kernel)


def _draft5_in_stack() -> bool:
    """Whether draft5 registered from MUSE_VR_MSFP in this process. As a standalone plugin, `import draft5_plugin`
    succeeded only when draft5 was in the server's plugin stack; inside sgl_nvidia_mega its package is always
    importable, so the stack membership is checked instead (2P3D decode: draft5 absent -> atte n/a, as served)."""
    from sgl_nvidia_mega.muse_spark import msfp

    return bool((msfp._registered or {}).get("draft5"))


def _install_atte():
    try:
        if not _draft5_in_stack():
            raise ModuleNotFoundError("draft5 not registered (MUSE_VR_MSFP)")
        from sgl_nvidia_mega.muse_spark.msfp.draft5.draft5_plugin import hooks as H5
    except Exception as e:  # noqa: BLE001
        logger.warning("d6: atte not installed (draft5_plugin: %r)", e)
        return None
    if getattr(H5, "_d6_atte", False):
        return H5
    orig = H5._fvariant

    def _fvariant(bs):
        v = orig(bs)
        if os.environ.get("D5_FUSE_V", "").strip():
            return v
        if v == "r2p4" and _on("D6_ATTE"):
            _log_once(("atte", bs), "atte B %d fused r2p4 -> r2p4e", bs)
            return "r2p4e"
        if v == "r1p2e" and _on("D6_ATTV") and bs >= int(os.environ.get("D6_ATTV_MIN", "4")):
            nv = "s8r1p2pree" if bs >= int(os.environ.get("D6_ATTV_S8", "8")) else "r1p2pree"
            _log_once(("attv", bs, nv), "attv B %d fused r1p2e -> %s", bs, nv)
            return nv
        return v

    H5._fvariant = _fvariant
    H5._d6_atte = True
    try:
        from sgl_nvidia_mega.muse_spark.msfp.draft5.draft5_plugin import attn as A5

        from . import attn as A6

        if not getattr(A5, "_d6_attv", False):
            orig_ma = A5.module_append

            def module_append(q_tokens, group, splits, pdl, early=False, pre=False, rows=1, parts=2):
                if int(splits) == 16:
                    return orig_ma(q_tokens, group, splits, pdl, early, pre, rows, parts)
                _log_once(("attv_mod", int(splits), bool(early), bool(pre), int(rows), int(parts)),
                          "attv d6 kernel splits %d early %s pre %s rows %d parts %d", int(splits), bool(early),
                          bool(pre), int(rows), int(parts))
                return A6.module_append(int(q_tokens), int(group), int(splits), bool(pdl), bool(early), bool(pre),
                                        int(rows), int(parts))

            A5.module_append = module_append
            A5._d6_attv = True
    except Exception as e:  # noqa: BLE001
        logger.warning("d6: attv module route not installed (draft5_plugin.attn: %r)", e)
    return H5


ROPE_TARGET = "sglang.kernels.ops.attention.table_qk_norm_rope.table_qk_norm_rope_"


def _rope_around(original, qkv, positions, q_weight, k_weight, cos_sin_cache, num_q_heads, num_k_heads, head_dim,
                 eps, *, match_cuda=False, axis_map=None, kv_out=None):
    """D6_ROPE: AROUND on table_qk_norm_rope_ (stock signature). DFlashAttention.forward imports the function at call
    time, so it reaches this wrapper. Takes only calls whose q_weight is a drafter q_norm weight recorded at draft load
    (_install_rope); every other call (target model, other modes, any call before the draft load) runs the original
    with the same arguments."""
    if _S.rope_on and _on("D6_ROPE") and int(q_weight.data_ptr()) in _S.rope_w:
        from . import rope as R6

        why = R6.eligible(qkv, positions, q_weight, k_weight, cos_sin_cache, match_cuda, axis_map, kv_out)
        if why is None:
            import torch

            mode = "capture" if torch.cuda.is_current_stream_capturing() else "eager"
            _log_once(("rope", int(qkv.shape[0]), mode), "rope pdl engaged T %d heads %d+%d (%s)",
                      int(qkv.shape[0]), int(num_q_heads), int(num_k_heads), mode)
            R6.table_qk_norm_rope_pdl(qkv, positions, q_weight, k_weight, cos_sin_cache, num_q_heads,
                                      num_k_heads, head_dim, eps, use_gdc=True)
            return None
        _log_once(("rope_stock", why), "rope stock (%s)", why)
    return original(qkv, positions, q_weight, k_weight, cos_sin_cache, num_q_heads, num_k_heads, head_dim, eps,
                    match_cuda=match_cuda, axis_map=axis_map, kv_out=kv_out)


def _install_rope(model):
    """D6_ROPE at draft load: record the drafter q_norm weights _rope_around takes (the AROUND itself is registered
    with the other hooks; HookRegistry applies hooks before any model loads, so a hook registered here would never be
    applied). Returns the number of drafter attention modules taken, or None if not installed."""
    try:
        from sglang.srt.models.dflash import DFlashAttention

        from . import rope as R6  # noqa: F401 - the PDL copy must import (Triton) for the wrapper to take calls
    except Exception as e:  # noqa: BLE001
        logger.warning("d6: rope not installed (%r)", e)
        return None
    if not _S.rope_hooked:
        logger.warning("d6: rope not installed (no AROUND on %s)", ROPE_TARGET)
        return None
    ptrs = set()
    for _, mod in model.named_modules():
        if isinstance(mod, DFlashAttention) and getattr(mod, "use_table_qk_norm_rope", False):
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
        if model is None or not getattr(self_, "is_draft_worker", False) or "DFlash" not in type(model).__name__:
            return result
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.models.dflash import DFlashDecoderLayer

        n = 0
        for name, mod in model.named_modules():
            if isinstance(mod, DFlashDecoderLayer):
                for attr in ("input_layernorm", "post_attention_layernorm"):
                    nm = getattr(mod, attr, None)
                    if type(nm) is RMSNorm:  # exact class: GemmaRMSNorm etc. keep their own forward
                        nm._d6_tag = attr[:-10] if attr.endswith("_layernorm") else attr
                        _wrap_norm(nm, nm._d6_tag)
                        n += 1
        if _on("D6_PRE", "1") and n:
            import torch

            from . import norm as N6

            N6.preload(int(model.config.hidden_size) if hasattr(model, "config") else 8192, torch.bfloat16)
            N6.fan_preload(int(model.config.hidden_size) if hasattr(model, "config") else 8192, 16)
        if _variant() == "d6e1":  # release d6e1: rungs 2b' / 2e only (its load line, verbatim)
            logger.warning("d6 %s: ntrig wrapped %d norms; fan kernels %s; layer forward md5 %s %s (D6_NTRIG=%s "
                           "D6_FAN=%s at load; read at call time)", "d6e1", n,
                           "loaded" if _on("D6_PRE", "1") else "lazy", _S.fwd_md5,
                           "pinned" if _S.fwd_ok else "NOT pinned: MLP-side finish stays stock",
                           os.environ.get("D6_NTRIG", "0"), os.environ.get("D6_FAN", "0"))
            return result
        H5 = _install_atte()
        if H5 is not None and _on("D6_PRE", "1") and "r2p4" in set(H5.FUSE_BY_B.values()):
            H5._fload("r2p4e")
        if H5 is not None and _on("D6_PRE", "1") and "r1p2e" in set(H5.FUSE_BY_B.values()):
            H5._fload("r1p2pree")
            H5._fload("s8r1p2pree")
        nr = _install_rope(model)
        if nr and _on("D6_PRE", "1"):
            from . import rope as R6

            R6.preload(model)
        logger.warning("d6 %s: ntrig wrapped %d norms; fan kernels %s; layer forward md5 %s %s; atte %s; rope %s "
                       "(D6_NTRIG=%s D6_FAN=%s D6_ATTE=%s D6_ATTV=%s D6_ROPE=%s at load; read at call time)", VERSION,
                       n, "loaded" if _on("D6_PRE", "1") else "lazy", _S.fwd_md5,
                       "pinned" if _S.fwd_ok else "NOT pinned: MLP-side finish stays stock",
                       "installed" if H5 is not None else "n/a",
                       "n/a" if nr is None else "installed on %d drafter attention modules" % nr,
                       os.environ.get("D6_NTRIG", "0"), os.environ.get("D6_FAN", "0"), os.environ.get("D6_ATTE", "0"),
                       os.environ.get("D6_ATTV", "0"), os.environ.get("D6_ROPE", "0"))
    except Exception:  # noqa: BLE001
        logger.exception("d6: load hook failed")
        raise
    return result


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    variant = _variant()
    if not _on("D6"):
        logger.warning("draft6 plugin %s loaded (md5 %s): nothing (D6 unset)", variant, _pkg_md5())
        return
    HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.load_model", _load_after,
                          HookType.AFTER)
    HookRegistry.register("sglang.srt.models.dflash.DFlashGroupedConv.finish_add_norm", _fan_around, HookType.AROUND)
    _S.fwd_md5 = _fwd_src_md5()
    _S.fwd_ok = _S.fwd_md5 in FWD_MD5 or _S.fwd_md5 in os.environ.get("D6_FWD_MD5", "").split(",")
    if _S.fwd_ok:
        HookRegistry.register("sglang.srt.models.dflash.DFlashDecoderLayer.forward", _layer_forward_around,
                              HookType.AROUND)
    if variant == "d6e4":
        # D6_ROPE (rung 1c-b). d6e4 replaced the module attribute at draft load; HookRegistry applies every hook once,
        # after all plugins register and before any model loads, so the AROUND is registered here and stays a pass-
        # through until _install_rope (draft load) records the drafter q_norm weights and sets _S.rope_on.
        HookRegistry.register(ROPE_TARGET, _rope_around, HookType.AROUND)
        _S.rope_hooked = True
    logger.warning("draft6 plugin %s loaded (md5 %s): drafter norm entry trigger + fused conv finish/add/norm "
                   "(D6_NTRIG=%s D6_FAN=%s D6_PRE=%s; layer forward md5 %s %s)", variant, _pkg_md5(),
                   os.environ.get("D6_NTRIG", "0"), os.environ.get("D6_FAN", "0"), os.environ.get("D6_PRE", "1"),
                   _S.fwd_md5, "pinned" if _S.fwd_ok else "NOT pinned")
