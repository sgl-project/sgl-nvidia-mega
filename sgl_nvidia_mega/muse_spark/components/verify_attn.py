# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slots ``swa_t`` and ``full_attn_wide`` of ``--enable-nvidia-megakernel`` (their rules: ``runtime/slots.py``). The hooks
register with the flag (``register_hooks``) and pass through until the flag's build runs one of the slots
(``gate.on``); the kernels are built at load (``build``), and a call whose kernel was not built runs the stock step.

``swa_t`` (``ops.swa_t``): an AROUND hook on ``MuseSpark1xAttention.gated_attention``
    In a target-verify step, the sliding-window layers with a request count in the window of ``slots.SWA_T_REQS`` for
    the rank's KV heads (12 to 32 requests at 2 KV heads per rank; 6 to 48 at 4, one cluster per request and KV-head
    pair) run SWA-T instead of FlashInfer's trtllm-gen decode kernel: one cluster of kC CTAs per request (kC from a
    runtime occupancy query of the kernel, ``ops.swa_t.kc_for``) with per-tile fp32 arithmetic and an in-cluster merge.
    Where the running Triton release has a validated arithmetic (``ops.swa_t.qk_arith``) the kernel also does the
    work of SGLang's fused QK-norm call (prologue), bitwise to the Triton kernel for the call's row count; otherwise
    SGLang's ``qk_norm_store`` runs first. SGLang's ``o_norm_gate`` runs after. Numerics: the rounding points of the
    stock kernel; key split, per-tile maxima and fp32 summation order differ (``tests/test_swa_t.py``).

``full_attn_wide`` (``ops.full_attn_wide``): an AROUND hook on ``MuseSpark1xAttention.attend``
    In a target-verify step with ``ops.full_attn_wide.BREAK_EVEN_REQUESTS`` (the microbench break-even: 10 requests
    at 4 KV heads per rank, 9 at 2) to 256 requests, the full-attention layers whose QK norm stored this step's K / V
    rows run ``ops.full_attn_wide`` (persistent kernel: the summed key range of all requests split evenly over one
    thread block per SM, whole token rows of the K/V pools per block, split requests merged by a second kernel, PDL
    launches) instead of FlashInfer's trtllm-gen decode kernel. At the KV-head counts where the msfp fawx overlay
    serves the slot (``slots.fawx_serves``), this hook leaves the call to it. Numerics: the rounding points of the
    stock kernel; key split, per-tile maxima, fp32 summation order and the merge order differ
    (``tests/test_full_attn_wide.py``). Every call that steps aside is counted with its reason and logged once per
    reason (WARNING).

Both take a call only when the stock call would reach the fixed query-length decode kernel with an FP8 KV cache:
TRT-LLM MHA backend, 8 query tokens per request, no ragged verify layout, no NVFP4 KV, no context parallelism, a
decoder (causal) layer that stays on the backend (``attn_bindings.diverts_to_eager``), unit q scale, bf16 output, no
skip-softmax threshold, page size 128. What the backend's decode call reads comes from its verify view
(``attn_bindings.verify_view``). Every other call runs SGLang's method unchanged; per-shape call counts are recorded
with ``bed.count``.
"""

from __future__ import annotations

import logging

import torch

from . import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/models/muse_spark.py": (
        "MuseSpark1xAttention",
        "gated_attention",
        "gated_attention(rows)",
        "attend",
        "attend(kv_stored)",
        "qk_norm_store",
        "o_norm_gate",
        "fused_kv_store",
        "use_qk_norm",
        "use_o_gate",
        "head_dim",
        "norm_eps",
        "q_size",
        "kv_size",
        "rotary_emb",
        "self_attn",
    ),
    "srt/layers/radix_attention.py": ("AttentionType",),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
    "kernels/spec.py": ("KernelBackend",),
    "srt/layers/cp/utils.py": ("is_cp_active",),
    "srt/environ.py": ("envs", "SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR"),
}
# gated_attention's rows argument lands with S08 (the H group's gated_attention merge)
SGLANG_REQUIRES = {
    "srt/models/muse_spark.py:gated_attention(rows)": "sglang S08",
}


logger = logging.getLogger(__name__)

FULLW = "full_attn_wide"
SWAT = "swa_t"
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"
TARGET = "sglang.srt.models.muse_spark.MuseSpark1xAttention.gated_attention"
TARGET_ATTEND = "sglang.srt.models.muse_spark.MuseSpark1xAttention.attend"

TOKENS = 8
# swa_t / full_attn_wide: whether build() ran for the slot in this process
_state = {"swat_built": False, "fullw_built": False}
_warned: set = set()


def _fullw_on() -> bool:
    """The flag runs the full_attn_wide slot here. At the KV-head counts of ``slots.FAWXM_MIN_REQS`` the slot runs the
    msfp fawx overlay's fawxm variant instead (the same kernel with merge variants and PDL launches, one level below:
    the backend's fixed-q-len decode)."""
    from sgl_nvidia_mega.muse_spark import gate

    if not gate.on(FULLW):
        return False
    from sgl_nvidia_mega.muse_spark.runtime import slots
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    if slots.fawx_serves(msfp.facts()):
        if "fawx" not in _warned:
            _warned.add("fawx")
            logger.warning(
                "muse_vr_plugin: %s runs as the msfp fawx overlay (fawxm) on this server",
                FULLW,
            )
        return False
    return True


def _swat_on() -> bool:
    """The flag runs the swa_t slot here."""
    from sgl_nvidia_mega.muse_spark import gate

    return gate.on(SWAT)


def _swat_qk_validated() -> bool:
    """Whether the running Triton release has a validated arithmetic for SWA-T's QK prologue (ops.swa_t.qk_arith)."""
    if "swa_t_qk_arith" not in _state:
        from .ops.swa_t import qk_arith

        _state["swa_t_qk_arith"] = qk_arith() is not None
    return _state["swa_t_qk_arith"]


def _swat_window(hkv: int) -> tuple[int, int]:
    """SWA-T's request window at ``hkv`` KV heads per rank (slots.SWA_T_REQS)."""
    from sgl_nvidia_mega.muse_spark.runtime import slots

    return slots.SWA_T_REQS.get(hkv, slots.SWA_T_REQS[4])


def _is_full_layer(layer) -> bool:
    return layer.sliding_window_size is None or layer.sliding_window_size < 0


def _gated_attention_hook(
    original, attn, positions, qkv, forward_batch, *args, **kwargs
):
    rows = args[0] if args else kwargs.get("rows")
    if rows is not None or len(args) > 1 or set(kwargs) - {"rows"} or not _swat_on():
        return original(attn, positions, qkv, forward_batch, *args, **kwargs)
    return _around_gated_attention(original, attn, positions, qkv, forward_batch)


def _attend_hook(original, attn, q, k, v, forward_batch, *, kv_stored):
    if not _is_full_layer(attn.attn) or not _fullw_on():
        return original(attn, q, k, v, forward_batch, kv_stored=kv_stored)
    return _around_attend(original, attn, q, k, v, forward_batch, kv_stored)


def register() -> bool:
    """Register the hooks (the flag's build decides whether a slot runs); returns False: nothing runs before that
    decision."""
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, _gated_attention_hook, HookType.AROUND)
    HookRegistry.register(TARGET_ATTEND, _attend_hook, HookType.AROUND)
    HOOK_REFUSAL = ""
    return False


def build(model) -> None:
    """Build the kernels the running slots take, for the model's attention shapes, at load (before the KV cache is sized
    and before any graph capture)."""
    from sgl_nvidia_mega.muse_spark import gate

    from . import attn_bindings
    from .ops import full_attn_wide as fop
    from .ops import swa_t as sop

    device = torch.device("cuda", torch.cuda.current_device())
    shapes = {
        (
            _is_full_layer(layer.self_attn.attn),
            layer.self_attn.attn.tp_q_head_num,
            layer.self_attn.attn.tp_k_head_num,
        )
        for layer in attn_bindings.text_model(model).layers
    }
    if gate.on(SWAT):
        for full, hq, hkv in sorted(shapes):
            if not full and sop.supported(hq, hkv, sop.HEAD_DIM, sop.PAGE):
                lo, hi = _swat_window(hkv)
                sop.preload(
                    hi,
                    device,
                    0,
                    True,
                    min_reqs=lo,
                    qk=_swat_qk_validated(),
                    kv_heads=hkv,
                )
        _state["swat_built"] = True
    if _fullw_on():
        for full, hq, hkv in sorted(shapes):
            if full and fop.supported(hq, hkv, fop.HEAD_DIM, fop.PAGE):
                fop.preload(hq, hkv, device, True)
        _state["fullw_built"] = True


def _common_reason(attn, m, forward_batch):
    """Reason the call must run stock, or None; checks shared by both slots. Returns (reason, verify view)."""
    import sglang.srt.layers.radix_attention as ra
    from sglang.srt.layers.cp.utils import is_cp_active

    from . import attn_bindings

    if not forward_batch.forward_mode.is_target_verify():
        return "not target verify", None
    if m == 0 or m % TOKENS:
        return "row count", None
    layer = attn.attn
    if layer.attn_type != ra.AttentionType.DECODER:
        return "attention type", None
    if attn_bindings.diverts_to_eager(layer, forward_batch):
        return "piecewise prefill context", None
    backend = attn_bindings.trtllm_mha_backend(exact=True)
    if backend is None:
        return "attention backend", None
    view = attn_bindings.verify_view(backend, layer, forward_batch)
    if view is None or view.is_ragged_verify or view.max_seq_len_q != TOKENS:
        return "verify layout", None
    if (
        view.kv_dtype != torch.float8_e4m3fn
        or view.is_nvfp4_kvcache
        or view.is_xqa_impl
    ):
        return "kv cache format", None
    if view.uses_native_fp4 or is_cp_active(forward_batch):
        return "nvfp4 / context parallel", None
    if not attn.use_qk_norm or not attn.use_o_gate:
        return "model configuration", None
    return None, view


def _scales_reason(view) -> str | None:
    from sglang.srt.environ import envs

    if view.out_dtype != torch.bfloat16:
        return "output dtype"
    if envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get() is not None:
        return "skip-softmax threshold set"
    if not isinstance(view.bmm1_scale, float) or not isinstance(view.bmm2_scale, float):
        return "tensor scales"
    return None


def _swat_reason(attn, m, view, device):
    """Reason the SWA-T path does not take this call (None: it does)."""
    from .ops import swa_t as op

    layer = attn.attn
    if _is_full_layer(layer):
        return "full attention layer"
    reqs = m // TOKENS
    hkv = layer.tp_k_head_num
    lo_r, hi_r = _swat_window(hkv)
    if reqs < lo_r:
        return "requests below min"
    if reqs > hi_r:
        return "requests above max"
    if not op.supported(layer.tp_q_head_num, hkv, layer.head_dim, view.page_size):
        return "shape"
    why = _scales_reason(view)
    if why is not None:
        return why
    if not op.is_loaded(reqs, device, 0, True, hkv):
        return (
            "no cluster size fits"
            if _state["swat_built"]
            else "kernel not built at load"
        )
    return None


def _swat_qk_args(attn, positions, qkv, kv_store):
    """(positions, cos_sin, eps) when SWA-T takes this call with its QK prologue: a validated Triton arithmetic, a RoPE
    layer whose QK-norm call would run SGLang's Triton kernel on a row count whose column class the prologue reproduces,
    the operand layouts it reads, the module built at load; else None."""
    from sglang.kernels.spec import KernelBackend

    from . import attn_bindings
    from .ops import swa_t as op

    rope = attn.rotary_emb
    if (
        not _swat_qk_validated()
        or rope is None
        or kv_store is None
        or attn.head_dim != 64
    ):
        return None
    cos_sin = rope.cos_sin_cache
    if (
        attn_bindings.qk_norm_backend(attn, qkv, positions, cos_sin, kv_store)
        is not KernelBackend.TRITON
    ):
        return None
    layer = attn.attn
    if op.qk_class(qkv.shape[0], layer.tp_q_head_num, layer.tp_k_head_num) is None:
        return None
    loc = kv_store[2]
    if not (
        positions.dtype == torch.int64
        and positions.is_contiguous()
        and loc.dtype == torch.int64
        and loc.is_contiguous()
        and cos_sin.is_contiguous()
        and qkv.stride(0) % 8 == 0
        and qkv.data_ptr() % 16 == 0
        and cos_sin.data_ptr() % 16 == 0
        and cos_sin.dtype == torch.float32
        and qkv.stride(1) == 1
    ):
        return None
    if not op.is_loaded_qk(
        qkv.shape[0] // TOKENS, qkv.device, 0, True, layer.tp_k_head_num
    ):
        return None
    return positions, cos_sin, float(attn.norm_eps)


def _swat_path(attn, positions, qkv, forward_batch, view):
    """``gated_attention`` with the attention call on SWA-T, in the stock order: the QK norm with the K/V store
    (``qk_norm_store``, or the kernel's prologue), the attention, ``o_norm_gate``."""
    from .ops import swa_t as op

    layer = attn.attn
    kv_store = _kv_store_ok(attn, forward_batch, view, True)
    if kv_store is None:
        return None  # nothing done yet: stock runs
    m = qkv.shape[0]
    reqs = m // TOKENS
    hq, d = layer.tp_q_head_num, layer.head_dim
    qk_args = _swat_qk_args(attn, positions, qkv, kv_store)
    if qk_args is not None:
        # SWA-T with the QK prologue: the kernel does the fused QK-norm call's work (q, this step's K / V rows)
        pos, cos_sin, qk_eps = qk_args
        o_gate = qkv.split(
            [attn.q_size, attn.kv_size, attn.kv_size, attn.q_size], dim=-1
        )[3]
        out = torch.empty(m, hq * d, dtype=torch.bfloat16, device=qkv.device)
        res = op.swa_t_verify_attn_qk(
            qkv,
            kv_store[0],
            kv_store[1],
            view.page_table,
            view.cache_seqlens[:reqs],
            layer.sliding_window_size,
            view.bmm1_scale,
            view.bmm2_scale,
            pos,
            cos_sin,
            kv_store[2],
            qk_eps,
            out=out.view(m, hq, d),
            use_pdl=True,
        )
        if (
            res is None
        ):  # cannot happen after _swat_qk_args (class and cluster size known); nothing was stored
            raise RuntimeError(
                "swa_t: no QK-prologue variant for a call its checks admitted"
            )
        bed.count(SWAT, f"qk_reqs{reqs}")
        return attn.o_norm_gate(out, o_gate)
    q, k, v, o_gate, kv_stored = attn.qk_norm_store(positions, qkv, forward_batch)
    if not kv_stored:
        # the QK norm did not store this step's rows: the stock attention stores them
        bed.count(SWAT, "step aside:kv not stored by the QK norm")
        out = attn.attend(q, k, v, forward_batch, kv_stored=False)
        return attn.o_norm_gate(out, o_gate)
    if q.dtype != torch.float8_e4m3fn:
        q = q.to(torch.float8_e4m3fn)  # what forward_extend does for an FP8 cache
    out = torch.empty(m, hq * d, dtype=torch.bfloat16, device=q.device)
    res = op.swa_t_verify_attn(
        q.reshape(m, hq, d),
        kv_store[0],
        kv_store[1],
        view.page_table,
        view.cache_seqlens[:reqs],
        layer.sliding_window_size,
        view.bmm1_scale,
        view.bmm2_scale,
        out=out.view(m, hq, d),
        use_pdl=True,
    )
    if (
        res is None
    ):  # cannot happen after _swat_reason (kC known); kept as a guard - the QK-norm call already ran
        raise RuntimeError(
            "swa_t: no cluster size for a call its reason check admitted"
        )
    bed.count(SWAT, f"reqs{reqs}")
    return attn.o_norm_gate(out, o_gate)


def _kv_store_ok(attn, forward_batch, view, contiguous: bool):
    """The layer's fused KV store when it writes FP8 slot rows into the buffers the decode call reads, else None."""
    kv_store = attn.fused_kv_store(forward_batch)
    if not _fp8_slot_rows(kv_store):
        return None
    if (
        view.k_cache is None
        or view.k_cache.data_ptr() != kv_store[0].data_ptr()
        or view.v_cache.data_ptr() != kv_store[1].data_ptr()
    ):
        return None
    if contiguous and not (kv_store[0].is_contiguous() and kv_store[1].is_contiguous()):
        return None
    return kv_store


def _fp8_slot_rows(kv_store) -> bool:
    """Whether the model's fused KV store writes FP8 slot rows ``[slots, heads * D]``, the layout these kernels read
    (HND page pools, SGLANG_USE_HND_KVCACHE, hand ``[pages, heads, page, D]`` buffers instead)."""
    return (
        kv_store is not None
        and kv_store[0].dtype == torch.float8_e4m3fn
        and kv_store[0].dim() == 2
    )


def _fullw_reason(attn, m, view, device):
    from .ops import full_attn_wide as op

    layer = attn.attn
    reqs = m // TOKENS
    if reqs < op.BREAK_EVEN_REQUESTS.get(layer.tp_k_head_num, 1):
        return "requests below min"
    if reqs > op.MAX_REQUESTS:
        return "requests above 256"
    if not op.supported(
        layer.tp_q_head_num, layer.tp_k_head_num, layer.head_dim, view.page_size
    ):
        return "shape"
    why = _scales_reason(view)
    if why is not None:
        return why
    key = (
        device.type,
        device.index,
        layer.tp_q_head_num,
        layer.tp_k_head_num,
        True,
    )
    if key not in op._preloaded:
        return "kernel not built at load"
    return None


def _fullw_path(attn, q, forward_batch, view, kv_stored):
    """``attend`` on full_attn_wide: the QK norm (``qk_norm_store``, no RoPE on these layers) stored this step's K / V
    rows; the kernel reads them from the pool."""
    from .ops import full_attn_wide as op

    layer = attn.attn
    if attn.rotary_emb is not None or not kv_stored:
        return None
    kv_store = _kv_store_ok(attn, forward_batch, view, True)
    if kv_store is None:
        return None
    if q.dtype != torch.float8_e4m3fn:
        q = q.to(torch.float8_e4m3fn)  # what forward_extend does for an FP8 cache
    m = q.shape[0]
    reqs = m // TOKENS
    hq, d = layer.tp_q_head_num, layer.head_dim
    q3 = q.reshape(m, hq, d)
    if (
        q3.stride(2) != 1
        or q3.stride(1) != d
        or (q3.stride(0) * q3.element_size()) % 16
        or q3.data_ptr() % 16
    ):
        q3 = q3.contiguous()
    out = torch.empty(m, hq * d, dtype=torch.bfloat16, device=q.device)
    op.full_attn_wide(
        q3,
        kv_store[0],
        kv_store[1],
        view.page_table,
        view.cache_seqlens[:reqs],
        view.bmm1_scale,
        view.bmm2_scale,
        out=out.view(m, hq, d),
        use_pdl=True,
    )
    bed.count(FULLW, f"reqs{reqs}")
    return out


def _step_aside(name: str, reason: str) -> None:
    """Count a call that runs stock, and log each distinct reason once (loud step-aside)."""
    bed.count(name, "stock:" + reason)
    if (name, reason) not in _warned:
        _warned.add((name, reason))
        logger.warning("muse_vr_plugin: %s steps aside to stock: %s", name, reason)


def _around_gated_attention(original, attn, positions, qkv, forward_batch):
    """swa_t on a sliding-window layer's ``gated_attention``."""
    reason, view = _common_reason(attn, qkv.shape[0], forward_batch)
    if reason is None:
        r = _swat_reason(attn, qkv.shape[0], view, qkv.device)
        if r is None:
            res = _swat_path(attn, positions, qkv, forward_batch, view)
            if res is not None:
                return res
            r = "no fused FP8 KV store / buffer mismatch"
        if r not in (
            "full attention layer",
            "requests below min",
            "requests above max",
        ):
            bed.count(SWAT, "step aside:" + r)
    return original(attn, positions, qkv, forward_batch)


def _around_attend(original, attn, q, k, v, forward_batch, kv_stored):
    """full_attn_wide on a full-attention layer's ``attend``."""
    reason, view = _common_reason(attn, q.shape[0], forward_batch)
    if reason is None:
        r = _fullw_reason(attn, q.shape[0], view, q.device)
        if r is None:
            res = _fullw_path(attn, q, forward_batch, view, kv_stored)
            if res is not None:
                return res
            r = "no fused FP8 KV store / buffer mismatch / RoPE"
        if r != "requests below min":
            _step_aside(FULLW, r)
        else:
            bed.count(FULLW, "below min (stock path by design)")
    elif reason != "not target verify":
        _step_aside(FULLW, reason)
    return original(attn, q, k, v, forward_batch, kv_stored=kv_stored)
