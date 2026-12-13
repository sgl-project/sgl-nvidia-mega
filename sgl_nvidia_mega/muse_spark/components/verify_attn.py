# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slots ``swa_t`` and ``full_attn_wide`` of ``--enable-nvidia-megakernel`` (their rules: ``runtime/slots.py``), served by
one AROUND hook on ``MuseSpark1xAttention.gated_attention``. The hook registers at plugin load wherever the pins match
and passes through until the flag's build runs one of the slots (``gate.on``).

``swa_t`` (``ops.swa_t``)
    In a target-verify step, the sliding-window layers with a request count in the window of ``slots.SWA_T_REQS`` for
    the rank's KV heads (12 to 32 requests at 2 KV heads per rank; 6 to 48 at 4, one cluster per request and KV-head
    pair) run SWA-T instead of FlashInfer's trtllm-gen decode kernel: one cluster of kC CTAs per request (kC from a
    runtime occupancy query of the kernel, ``ops.swa_t.kc_for``) with per-tile fp32 arithmetic and an in-cluster merge.
    Where the running Triton release has a validated arithmetic (``ops.swa_t.qk_arith``) the kernel also does the
    work of SGLang's fused QK-norm call (prologue), bitwise to the Triton kernel for the call's row count; otherwise
    SGLang's QK-norm call runs first. SGLang's output norm and gate run after. Numerics: the rounding points of the
    stock kernel; key split, per-tile maxima and fp32 summation order differ (``tests/test_swa_t.py``).

``full_attn_wide`` (``ops.full_attn_wide``)
    In a target-verify step with ``ops.full_attn_wide.BREAK_EVEN_REQUESTS`` (the microbench break-even: 10 requests
    at 4 KV heads per rank, 9 at 2) to 256 requests, the full-attention layers run ``ops.full_attn_wide`` (persistent
    kernel: the summed key range of all requests split evenly over one thread block per SM, whole token rows of the K/V
    pools per block, split requests merged by a second kernel, PDL launches) instead of FlashInfer's trtllm-gen decode
    kernel. SGLang's QK-norm call runs first and its output norm and gate after. At the KV-head counts where the msfp
    fawx overlay serves the slot (``slots.fawx_serves``), this hook leaves the call to it. Numerics: the rounding points
    of the stock kernel; key split, per-tile maxima, fp32 summation order and the merge order differ
    (``tests/test_full_attn_wide.py``). Every call that steps aside is counted with its reason and logged once per
    reason (WARNING).

Both take a call only when the stock call would reach the fixed query-length decode kernel with an FP8 KV cache:
TRT-LLM MHA backend, 8 query tokens per request, no ragged verify layout, no NVFP4 KV, no context parallelism, a
decoder (causal) layer, unit q scale, bf16 output, no skip-softmax threshold, page size 128. Every other call runs
SGLang's method unchanged.

Engagement needs the sha256 of every SGLang source whose behaviour the hook mirrors to match the pinned revision;
per-shape call counts are recorded with ``bed.count``.
"""

from __future__ import annotations

import logging

import torch

from . import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/fused_op.py": ("_oot_dispatch_key", "get_fused_op_backend"),
    "srt/layers/radix_attention.py": ("AttentionType",),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
    "kernels/spec.py": ("KernelBackend",),
    "srt/layers/attention/trtllm_mha_backend.py": ("TRTLLMHAAttnBackend",),
    "srt/layers/cp/utils.py": ("is_cp_active",),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/environ.py": ("envs",),
}


logger = logging.getLogger(__name__)

FULLW = "full_attn_wide"
SWAT = "swa_t"
# Why the hook did not register at plugin load ("" once it did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"
TARGET = "sglang.srt.models.muse_spark.MuseSpark1xAttention.gated_attention"

PINS = {
    "sglang/srt/models/muse_spark.py": (
        "7e5018b3cb2ef41ee6cf09407e91e28dde069e5a33719ea58beb0d7137087355",
        "8bafbb8802fb0d9f81c190e87b9012fca546182be08bef6c8b3db814d27bfe19",
        "c0db42467a960c509b658c3c40570ee889f73d41b52cdbd80b9c291c1792a33f",
        # SGLang daba845f: MuseSpark1xAttention.forward unchanged; _fused_kv_store reads via layer_router (HND pages step aside)
        "46b8e36a4df2a02d806c1b2a4de107aeb080d776c8cf3f967b708cb4db3db7fc",
        # SGLang 11249fb5 with MuseSpark1xAttention.gated_attention split out of the attention forward: the forwards add
        # the Hopper-only paths (rows / glue.*, all off on other GPUs)
        "ac0dba7800b1ca35081a28e46aa8d9b31ccf02ceb7add0dcc9b6135201b7d05b",
        # SGLang 51d9f3de: only post_load_weights changes (layer 0's input-norm weight kept in FP32 off Hopper)
        "fab40eb82f1722dd0dbf8c768a4a901f7fc17e6e880b5669ec0b659245d45541",
    ),
    "sglang/srt/layers/attention/trtllm_mha_backend.py": (
        "566d1031d644f71a8adb84d1e2a1581d3a6d1c3cac1e507451ac4cf034c39da4",
        "07223cbf82ab5ac14fcbaa9a47a8351132991016bae66c122bf09762ed8ed646",
        # SGLang daba845f: same verify metadata, page tables and bmm scales; full-attention KV split scope off by default
        "2a9cb7fa228274a2d72f2d0c2d521c729235ddbfc220cba20c7665825b4c4039",
        # SGLang 51d9f3de: ENCODER_ONLY verify rows of a fused draft may read the window page table (no such layer here)
        "a8f47c0d9bf015271169a9fd591c9fb31139f9c3335e240de8fa459f34fa43e2",
    ),
    "sglang/srt/layers/radix_attention.py": (
        "df6e94b67b61feb4f8e3a7b1fdb0c0444cc56e4bf9d90a622e028bddff31619e",
        "56a6acb0aaeb78c7c9bb8d1d78e5a23ac51fa35436b993aeb5a630cc9f285ff0",
        # SGLang daba845f: same eager-attention diversion rule
        "f68835660cdf5a7852fde037b706278619b05fcb2d738e5abf69f1f4b275d54b",
        # SGLang 51d9f3de: forward takes optional positions for RoPE (this model passes none); same diversion rule
        "ebb5a505ff3ac10433a360511c64bfaba2b8efb0dfdfa381bec4b71c96515ce5",
    ),
    "sglang/srt/layers/attention/base_attn_backend.py": (
        "66803e0026f90cdeced7471ca3e28ca1949229f06e6e627450f5a2598f4b1de8",
        "3ed449219c73b146bc3e6472390c933cdd1da18c88edcd6bfbb7d530cf4dafe0",
        # SGLang daba845f: AttentionBackend.forward unchanged
        "774e5b5ce6592d2f09e24dceebd14b1ec66a9c40f8bd2e553202922f2e255efd",
        # SGLang 11249fb5: adds low_ratio_decode_index_positions only (indexer models); AttentionBackend.forward unchanged
        "dbdf7dc015eb04d853ad9bdfeefcfd2d454f0eec9f2435bd0c4947f80adda002",
        # SGLang 51d9f3de: adds resolve() and stage_draft_extend_metadata() only; AttentionBackend.forward unchanged
        "95bb8a6516a1ff769284b9a338d11c106570b39bafc50f4f33fd8580b930019c",
    ),
    "sglang/kernels/ops/muse_spark_v12/fused_qk_norm.py": (
        "99ed08f1f35bbd4174c4a40becfc7978b7a5ba0a055818e79470254e5c8a2b67",
        "af4a5bb8de205a99761e6959447748e2e00af0831e58e37fa0f862ce9e964a25",
        # SGLang daba845f: adds HND-page stores only (slot rows unchanged)
        "27d90ad202b4247f3c60cb3ae1fc9dea8983cec645282e606f659303cbe8cabf",
    ),
}

TOKENS = 8
_state = {"pins": False}
_warned: set = set()


def _fullw_on() -> bool:
    """The flag runs the full_attn_wide slot here, where the pins match. At the KV-head counts of
    ``slots.FAWXM_MIN_REQS`` the slot runs the msfp fawx overlay's fawxm variant instead (the same kernel with merge
    variants and PDL launches, one level below: the backend's fixed-q-len decode)."""
    from sgl_nvidia_mega.muse_spark import gate

    if not _state["pins"] or not gate.on(FULLW):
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
    """The flag runs the swa_t slot here, where the pins match."""
    from sgl_nvidia_mega.muse_spark import gate

    return _state["pins"] and gate.on(SWAT)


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


def _register_hook() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def hook(original, *args, **kwargs):
        if not (_fullw_on() or _swat_on()):
            return original(*args, **kwargs)
        return _around_gated_attention(original, *args, **kwargs)

    HookRegistry.register(TARGET, hook, HookType.AROUND)


def register() -> bool:
    """Register the hook wherever the pins match (the flag's build decides whether a slot runs); returns False: nothing
    runs before that decision."""
    global HOOK_REFUSAL
    pins_ok = all(bed.pinned(rel, sha) for rel, sha in PINS.items())
    _state["pins"] = pins_ok
    HOOK_REFUSAL = (
        "" if pins_ok else "the SGLang sources differ from the pinned revision"
    )
    if pins_ok:
        _register_hook()
    return False


def _qk_rope_args(attn, positions, qkv, kv_store):
    """(positions, cos_sin, eps) when the stock fused QK-norm call (RoPE layer) would run SGLang's Triton kernel on a row
    count whose column class the kernel prologues reproduce, with the operand layouts they read, else None."""
    if kv_store is None:
        return None
    import sglang.kernels.fused_op as fused_op
    from sglang.kernels.spec import KernelBackend

    from .ops import swa_t as op

    qkn = attn._fused_qk_norm
    rope = attn.rotary_emb
    if rope is None or qkn.is_torch_compile or qkn._head_dim != 64:
        return None
    if (
        fused_op.get_fused_op_backend() is not None
        or fused_op._oot_dispatch_key() is not None
    ):
        return None
    cands = qkn._auto_backend_candidates()
    cos_sin = rope.cos_sin_cache
    if not cands or cands[0] is not KernelBackend.TRITON:
        return None
    if not qkn.backend_eligible(
        KernelBackend.TRITON, qkv, positions, cos_sin, kv_store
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
    return positions, cos_sin, float(qkn._eps)


def _fp8_slot_rows(kv_store) -> bool:
    """Whether the model's fused KV store writes FP8 slot rows ``[slots, heads * D]``, the layout these kernels read.
    SGLang revisions with HND page pools (SGLANG_USE_HND_KVCACHE) hand ``[pages, heads, page, D]`` buffers instead."""
    return (
        kv_store is not None
        and kv_store[0].dtype == torch.float8_e4m3fn
        and kv_store[0].dim() == 2
    )


def _stock_diverts_attention(ra, forward_batch) -> bool:
    """Whether stock RadixAttention.forward would leave the attention backend for this call (prefill-wrapper layers):
    the branch layout checks its tc-piecewise forward context; SGLang main (no such context) diverts to eager
    attention inside a prefill graph scope under a breakable or full prefill CUDA graph, for extend modes."""
    if hasattr(ra, "get_tc_piecewise_forward_context"):
        return ra.get_tc_piecewise_forward_context() is not None
    return bool(
        ra.is_in_prefill_graph_scope()
        and forward_batch.forward_mode.is_extend()
        and (ra.is_in_breakable_cuda_graph() or ra.is_in_full_prefill_graph())
    )


def _common_reason(attn, qkv, forward_batch):
    """Reason the call must run stock, or None; checks shared by both slots. Returns (reason, backend)."""
    import sglang.srt.layers.radix_attention as ra
    from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.model_executor.forward_context import get_attn_backend

    if not forward_batch.forward_mode.is_target_verify():
        return "not target verify", None
    m = qkv.shape[0]
    if m == 0 or m % TOKENS:
        return "row count", None
    layer = attn.attn
    if layer.attn_type != ra.AttentionType.DECODER:
        return "attention type", None
    if layer.use_prefill_attention_wrapper and _stock_diverts_attention(
        ra, forward_batch
    ):
        return "piecewise prefill context", None
    backend = get_attn_backend()
    if type(backend) is not TRTLLMHAAttnBackend:
        return "attention backend", None
    md = backend.forward_metadata
    if md is None or md.is_ragged_verify or md.max_seq_len_q != TOKENS:
        return "verify layout", None
    if (
        backend.data_type != torch.float8_e4m3fn
        or backend.is_nvfp4_kvcache
        or backend.is_xqa_impl
    ):
        return "kv cache format", None
    if backend._forward_extend_uses_native_fp4(forward_batch) or is_cp_active(
        forward_batch
    ):
        return "nvfp4 / context parallel", None
    if attn._fused_qk_norm is None or not attn.use_o_gate:
        return "model configuration", None
    return None, backend


def _swat_reason(attn, qkv, forward_batch, backend):
    """Reason the SWA-T path does not take this call (None: it does)."""
    from .ops import swa_t as op

    layer = attn.attn
    if layer.sliding_window_size is None or layer.sliding_window_size < 0:
        return "full attention layer"
    reqs = qkv.shape[0] // TOKENS
    hkv = layer.tp_k_head_num
    lo_r, hi_r = _swat_window(hkv)
    if reqs < lo_r:
        return "requests below min"
    if reqs > hi_r:
        return "requests above max"
    if not op.supported(layer.tp_q_head_num, hkv, layer.head_dim, backend.page_size):
        return "shape"
    if backend.q_data_type != torch.bfloat16:
        return "output dtype"
    from sglang.srt.environ import envs

    if envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get() is not None:
        return "skip-softmax threshold set"
    bmm1, bmm2 = backend._get_bmm_scales(layer)
    if not isinstance(bmm1, float) or not isinstance(bmm2, float):
        return "tensor scales"
    if torch.cuda.is_current_stream_capturing():
        if not op.is_loaded(reqs, qkv.device, 0, True, hkv):
            return "kernel not loaded before graph capture"
    else:
        op.preload(
            hi_r,
            qkv.device,
            0,
            True,
            min_reqs=lo_r,
            qk=_swat_qk_validated(),
            kv_heads=hkv,
        )
        if not op.kc_for(reqs, qkv.device, 0, True, hkv):
            return "no cluster size fits"
    return None


def _swat_qk_args(attn, positions, qkv, kv_store):
    """(positions, cos_sin, eps) when SWA-T takes this call with its QK prologue (a validated Triton arithmetic, RoPE
    layer, a column class it covers, the module built before graph capture), else None."""
    if not _swat_qk_validated() or attn.rotary_emb is None or kv_store is None:
        return None
    from .ops import swa_t as op

    args = _qk_rope_args(attn, positions, qkv, kv_store)
    if (
        args is None
        or op.qk_class(qkv.shape[0], attn.attn.tp_q_head_num, attn.attn.tp_k_head_num)
        is None
    ):
        return None
    if torch.cuda.is_current_stream_capturing() and not op.is_loaded_qk(
        qkv.shape[0] // TOKENS, qkv.device, 0, True, attn.attn.tp_k_head_num
    ):
        return None
    return args


def _swat_path(attn, positions, qkv, forward_batch, backend):
    """MuseSpark1xAttention.gated_attention with the attention call replaced by SWA-T (same order of operations: QK-norm
    call with the K/V store, attention, output norm + gate)."""
    from .ops import swa_t as op

    layer = attn.attn
    q, k, v, o_gate = qkv.split(
        [attn.q_size, attn.kv_size, attn.kv_size, attn.q_size], dim=-1
    )
    fuse_rope = attn.rotary_emb is not None
    kv_store = _kv_store_ok(attn, forward_batch, backend, True)
    if kv_store is None:
        return None  # nothing done yet: the next path or stock runs
    m = qkv.shape[0]
    reqs = m // TOKENS
    hq, d = layer.tp_q_head_num, layer.head_dim
    bmm1, bmm2 = backend._get_bmm_scales(layer)
    md = backend.forward_metadata
    qk_args = _swat_qk_args(attn, positions, qkv, kv_store)
    if qk_args is not None:
        # SWA-T with the QK prologue: the kernel does the fused QK-norm call's work (q, this step's K / V rows)
        pos, cos_sin, qk_eps = qk_args
        out = torch.empty(m, hq * d, dtype=torch.bfloat16, device=qkv.device)
        res = op.swa_t_verify_attn_qk(
            qkv,
            kv_store[0],
            kv_store[1],
            backend._get_layer_page_table(layer, forward_batch),
            md.cache_seqlens_int32[:reqs],
            layer.sliding_window_size,
            bmm1,
            bmm2,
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
        return attn._fused_o_norm_gate(out, o_gate)
    if fuse_rope:
        q, k = attn._fused_qk_norm(
            qkv, positions, attn.rotary_emb.cos_sin_cache, kv_store=kv_store
        )
    else:
        q, k = attn._fused_qk_norm(qkv, kv_store=kv_store)
    if q.dtype != torch.float8_e4m3fn:
        q = q.to(torch.float8_e4m3fn)  # what forward_extend does for an FP8 cache
    out = torch.empty(m, hq * d, dtype=torch.bfloat16, device=q.device)
    res = op.swa_t_verify_attn(
        q.reshape(m, hq, d),
        kv_store[0],
        kv_store[1],
        backend._get_layer_page_table(layer, forward_batch),
        md.cache_seqlens_int32[:reqs],
        layer.sliding_window_size,
        bmm1,
        bmm2,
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
    return attn._fused_o_norm_gate(out, o_gate)


def _kv_store_ok(attn, forward_batch, backend, contiguous: bool):
    kv_store = attn._fused_kv_store(forward_batch)
    if not _fp8_slot_rows(kv_store):
        return None
    k_read, v_read = backend.token_to_kv_pool.get_kv_buffer(attn.attn.layer_id)
    if (
        k_read.data_ptr() != kv_store[0].data_ptr()
        or v_read.data_ptr() != kv_store[1].data_ptr()
    ):
        return None
    if contiguous and not (kv_store[0].is_contiguous() and kv_store[1].is_contiguous()):
        return None
    return kv_store


def _fullw_reason(attn, qkv, forward_batch, backend):
    from .ops import full_attn_wide as op

    layer = attn.attn
    if layer.sliding_window_size is not None and layer.sliding_window_size >= 0:
        return "sliding window layer"
    reqs = qkv.shape[0] // TOKENS
    if reqs < op.BREAK_EVEN_REQUESTS.get(layer.tp_k_head_num, 1):
        return "requests below min"
    if reqs > op.MAX_REQUESTS:
        return "requests above 256"
    if not op.supported(
        layer.tp_q_head_num, layer.tp_k_head_num, layer.head_dim, backend.page_size
    ):
        return "shape"
    if backend.q_data_type != torch.bfloat16:
        return "output dtype"
    from sglang.srt.environ import envs

    if envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get() is not None:
        return "skip-softmax threshold set"
    bmm1, bmm2 = backend._get_bmm_scales(layer)
    if not isinstance(bmm1, float) or not isinstance(bmm2, float):
        return "tensor scales"
    key = (
        qkv.device.type,
        qkv.device.index,
        layer.tp_q_head_num,
        layer.tp_k_head_num,
        True,
    )
    if torch.cuda.is_current_stream_capturing():
        if key not in op._preloaded:
            return "kernel not loaded before graph capture"
    else:
        op.preload(layer.tp_q_head_num, layer.tp_k_head_num, qkv.device, True)
    return None


def _fullw_path(attn, positions, qkv, forward_batch, backend):
    """MuseSpark1xAttention.gated_attention with the attention call replaced (same order of operations)."""
    from .ops import full_attn_wide as op

    layer = attn.attn
    q, k, v, o_gate = qkv.split(
        [attn.q_size, attn.kv_size, attn.kv_size, attn.q_size], dim=-1
    )
    if attn.rotary_emb is not None:
        return None
    kv_store = _kv_store_ok(attn, forward_batch, backend, True)
    if kv_store is None:
        return None
    q, k = attn._fused_qk_norm(qkv, kv_store=kv_store)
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
    bmm1, bmm2 = backend._get_bmm_scales(layer)
    md = backend.forward_metadata
    out = torch.empty(m, hq * d, dtype=torch.bfloat16, device=q.device)
    op.full_attn_wide(
        q3,
        kv_store[0],
        kv_store[1],
        backend._get_layer_page_table(layer, forward_batch),
        md.cache_seqlens_int32[:reqs],
        bmm1,
        bmm2,
        out=out.view(m, hq, d),
        use_pdl=True,
    )
    bed.count(FULLW, f"reqs{reqs}")
    return attn._fused_o_norm_gate(out, o_gate)


def _step_aside(name: str, reason: str) -> None:
    """Count a call that runs stock, and log each distinct reason once (loud step-aside)."""
    bed.count(name, "stock:" + reason)
    if (name, reason) not in _warned:
        _warned.add((name, reason))
        logger.warning("muse_vr_plugin: %s steps aside to stock: %s", name, reason)


def _around_gated_attention(original, attn, positions, qkv, forward_batch):
    reason, backend = _common_reason(attn, qkv, forward_batch)
    if reason is None and _swat_on():
        r = _swat_reason(attn, qkv, forward_batch, backend)
        if r is None:
            res = _swat_path(attn, positions, qkv, forward_batch, backend)
            if res is not None:
                return res
            r = "no fused FP8 KV store / buffer mismatch"
        if r not in (
            "full attention layer",
            "requests below min",
            "requests above max",
        ):
            bed.count(SWAT, "step aside:" + r)
    is_full_layer = (
        attn.attn.sliding_window_size is None or attn.attn.sliding_window_size < 0
    )
    if is_full_layer and _fullw_on():
        if reason is None:
            r = _fullw_reason(attn, qkv, forward_batch, backend)
            if r is None:
                res = _fullw_path(attn, positions, qkv, forward_batch, backend)
                if res is not None:
                    return res
                r = "no fused FP8 KV store / buffer mismatch / RoPE"
            if r != "requests below min":
                _step_aside(FULLW, r)
            else:
                bed.count(FULLW, "below min (stock path by design)")
        elif reason != "not target verify":
            _step_aside(FULLW, reason)
    return original(attn, positions, qkv, forward_batch)
