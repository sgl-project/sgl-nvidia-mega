# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The SGLang attention bindings the attention slots read (``verify_attn``, ``prefill_qkn``, ``sm103/msfp/m11/dswa_plugin``),
each in one place.

``verify_view``: ``TRTLLMHAAttnBackend.verify_view(layer, forward_batch)`` (sglang PR <S19a>), a read-only view of what the
backend's target-verify decode call reads for one layer, or None when the backend has no forward metadata. Fields
read here: ``max_seq_len_q`` (int), ``is_ragged_verify`` (bool), ``kv_dtype`` / ``out_dtype`` (torch dtypes of the KV
pool and of the query / output the decode kernel takes), ``is_nvfp4_kvcache`` / ``is_xqa_impl`` / ``uses_native_fp4`` (bool),
``page_size`` (int), ``bmm1_scale`` / ``bmm2_scale`` (float, or a tensor for per-tensor KV scales), ``page_table``
(int32 ``[requests, pages]``, the layer's), ``cache_seqlens`` (int32 ``[requests]``) and ``k_cache`` / ``v_cache``
(the layer's KV pool buffers the decode kernel reads; None when it reads physical NVFP4).

``diverts_to_eager``: ``RadixAttention.diverts_to_eager(forward_batch)`` (sglang PR <S19a>): whether ``RadixAttention.forward``
runs this call on eager attention instead of the attention backend.

``qk_norm_backend``: ``FusedQKNorm.selected_backend(qkv, positions, cos_sin_cache, kv_store)`` (sglang PR <S19a>): the kernel
backend the module's call with these arguments dispatches to; None when it runs no registered kernel backend
(torch.compile mode, an out-of-tree dispatch, the platform or native fallback).
"""

from __future__ import annotations

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/layers/attention/trtllm_mha_backend.py": (
        "TRTLLMHAAttnBackend",
        "verify_view",
    ),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/layers/radix_attention.py": ("diverts_to_eager",),
    "kernels/ops/attention/muse_spark_qk_norm_rope_store.py": ("selected_backend",),
    "srt/models/muse_spark.py": ("MuseSpark1xModel", "_fused_qk_norm"),
}
# These bindings land with sglang PR <S19a>; until then the contract test reports them as pending
SGLANG_REQUIRES = {
    "srt/layers/attention/trtllm_mha_backend.py:verify_view": "sglang PR <S19a>",
    "srt/layers/radix_attention.py:diverts_to_eager": "sglang PR <S19a>",
    "kernels/ops/attention/muse_spark_qk_norm_rope_store.py:selected_backend": "sglang PR <S19a>",
}


def text_model(model):
    """The Muse Spark text decoder (``MuseSpark1xModel``) inside the loaded model."""
    from sglang.srt.models.muse_spark import MuseSpark1xModel

    for module in model.modules():
        if isinstance(module, MuseSpark1xModel):
            return module
    raise RuntimeError(f"no MuseSpark1xModel in {type(model).__name__}")


def trtllm_mha_backend(exact: bool):
    """The running attention backend when it is SGLang's TRT-LLM MHA backend (``exact``: that class itself, not a
    subclass), else None."""
    from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    ok = (
        type(backend) is TRTLLMHAAttnBackend
        if exact
        else isinstance(backend, TRTLLMHAAttnBackend)
    )
    return backend if ok else None


def verify_view(backend, layer, forward_batch):
    """The backend's target-verify view of ``layer`` (assumes the sglang PR <S19a> signature), or None."""
    return backend.verify_view(layer, forward_batch)


def diverts_to_eager(layer, forward_batch) -> bool:
    """Whether stock ``RadixAttention.forward`` leaves the attention backend for this call (assumes sglang PR <S19a>)."""
    return bool(layer.diverts_to_eager(forward_batch))


def qk_norm_backend(attn, qkv, positions, cos_sin_cache, kv_store):
    """The kernel backend the layer's fused QK-norm call with these arguments runs (assumes sglang PR <S19a>), or None."""
    return attn._fused_qk_norm.selected_backend(qkv, positions, cos_sin_cache, kv_store)
