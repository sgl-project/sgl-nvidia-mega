# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/layers/attention/deepseek_v4_backend.py (_low_ratio_compress_fused).
"""Slot attn_compressor_fast: low-latency ratio-1 / -2 compressor + index-K cache write
for decode and static target-verify steps (1-24 rows).

SGLang's fused ratio-2 compressor runs 5 serial kernels on the compressor stream:
cuBLAS ``nvjet_sm103`` + ``splitKreduce`` for ``wkv_gate`` ([M, 5120] @ [1024, 5120]^T),
``c2_decode_norm_rope_store``, ``tiny_gemm_bf16`` for ``wk`` ([M, 512] @ [128, 512]^T),
and ``index_k_norm_rope_pack_store``. Here:

- ``wkv_gate`` / ``wkv`` run on SGLang's ``tiny_gemm_bf16`` (one SM103 tensor-core
  cluster launch with PDL, no ``splitKreduce``; not bitwise with cuBLAS due to FP32
  summation order, ~2e-6 relative error);
- when ``owns_k`` and the KV layout is ``V41_NEW`` or ``V41_FP4_NEW``, the compressor
  (pair-pool + RMSNorm + main-KV RoPE/quant/paged store) and index-K branch (``wk`` +
  ``k_norm`` + RoPE + two-stage FP4 pack + 68B cache store) run in one zero-cluster
  SM103 kernel (``sm103/attention/fused_compress_index_k.py``; bitwise identical to
  ``c1/c2_decode_norm_rope_store`` + ``fused_index_k``), with PDL weight preloads
  overlapping ``wkv`` / ``wkv_gate``; otherwise ``c1`` / ``c2_decode_norm_rope_store``
  chains into ``sm103/attention/fused_index_k.py``.

Any shape, mode, or buffer layout outside the fast path returns ``False`` so
``prepare.low_ratio`` falls back to SGLang's ``view.low_ratio_sources``."""

from __future__ import annotations

import torch

from sgl_nvidia_mega.deepseek_v41.attention import indexer as indexer_mod
from sgl_nvidia_mega.deepseek_v41.sm103.attention import (
    fused_compress_index_k,
    fused_index_k,
)

MAX_ROWS = 24
DEFAULT_INDEX_K_PAGE_SIZE = 128

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/gemm/tiny_gemm.py": ("tiny_gemm_bf16",),
    "kernels/ops/attention/dsv4/fp4_indexer_rope.py": ("index_k_norm_rope_pack_store",),
    "kernels/ops/attention/dsv4/low_ratio_compress.py": (
        "KVLayout",
        "c1_decode_norm_rope_store",
        "c2_decode_norm_rope_store",
    ),
    "srt/layers/attention/deepseek_v4_backend.py": (
        "core_metadata",
        "raw_out_loc",
        "c1_out_loc",
        "c2_out_loc",
        "tail_source_kv_layer_id",
        "is_dspark_draft",
        "speculative_num_draft_tokens",
    ),
    "srt/layers/attention/dsv4/dsv41_sparse.py": (
        "use_fused_compress",
        "use_fused_gate",
        "wkv_gate",
        "wkv",
        "norm",
        "owns_k",
        "wk",
        "k_norm",
        "forward_wk",
    ),
    "srt/mem_cache/deepseek_v4_memory_pool.py": (
        "get_extra_key_buffer",
        "get_extra_key_page_size",
        "get_extra_key_layout",
        "get_attention_compress_states",
        "get_index_k_with_scale_buffer",
        "low_ratio_index_k_is_split",
        "uniform_fp8",
    ),
    "srt/mem_cache/deepseek_v4_compress_state.py": (
        "kv_score_buffer",
        "kv_score",
        "ring_size",
    ),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/model_executor/forward_batch_info.py": ("encoder_swa_replay",),
    "srt/speculative/ragged_verify.py": ("RaggedVerifyMode", "read_ragged_verify_mode"),
    "srt/kernel_plugins/nvidia/binding.py|srt/megakernels/binding.py": (
        "metadata",
        "kv_pool",
        "pool",
    ),
}


def reason(attn) -> str:
    """Why slot attn_compressor_fast cannot take this layer's compressor, or ""."""
    comp = getattr(attn, "compressor", None)
    if comp is None:
        return "no compressor"
    if attn.compress_ratio not in (1, 2):
        return f"compress ratio {attn.compress_ratio}"
    if not getattr(comp, "use_fused_compress", False):
        return "fused compressor disabled"
    if attn.compress_ratio == 2:
        if not getattr(comp, "use_fused_gate", False):
            return "compressor has no fused wkv_gate"
        w = comp.wkv_gate
    else:
        w = comp.wkv
    if w.bias is not None or w.weight.dtype != torch.bfloat16:
        return "compressor projection is not bias-free BF16"
    return ""


class StepCompressor:
    """Fast decode/verify compressor + fused index-K cache writer."""

    def __init__(self, device_index: int, page_size: int = DEFAULT_INDEX_K_PAGE_SIZE):
        fused_index_k.precompile(device_index, page_size=page_size, ratios=(1, 2))
        fused_compress_index_k.precompile(device_index, ratios=(1, 2))

    @staticmethod
    def run(attn, x, positions, fb, view) -> bool:
        """Run the fast compressor + index-K path. Returns ``True`` if handled,
        ``False`` to fall back to SGLang's ``view.low_ratio_sources``."""
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
            index_k_norm_rope_pack_store,
        )
        from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
            KVLayout,
            c1_decode_norm_rope_store,
            c2_decode_norm_rope_store,
        )
        from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.speculative.ragged_verify import (
            RaggedVerifyMode,
            read_ragged_verify_mode,
        )

        if fb.forward_mode.is_idle():
            return True
        if getattr(fb, "encoder_swa_replay", False):
            return True
        backend = get_attn_backend()
        if attn.layer_id == getattr(backend, "tail_source_kv_layer_id", None):
            return True

        rows = x.shape[0]
        if (
            rows == 0
            or rows > MAX_ROWS
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            return False

        ratio = attn.compress_ratio
        comp = attn.compressor
        if ratio not in (1, 2) or not getattr(comp, "use_fused_compress", False):
            return False

        if fb.forward_mode.is_decode():
            draft_len = 1
        elif (
            fb.forward_mode.is_target_verify()
            and not getattr(backend, "is_dspark_draft", False)
            and read_ragged_verify_mode() is not RaggedVerifyMode.COMPACT
            and getattr(backend, "speculative_num_draft_tokens", None) is not None
            and backend.speculative_num_draft_tokens > 1
            and rows == fb.batch_size * backend.speculative_num_draft_tokens
        ):
            draft_len = backend.speculative_num_draft_tokens
        else:
            return False

        pool = view.kv_pool.pool
        layer_id = attn.layer_id
        indexer = getattr(attn, "indexer", None)
        owns_k = indexer is not None and indexer.owns_k
        if owns_k and pool.low_ratio_index_k_is_split(layer_id):
            return False

        kv_cache = pool.get_extra_key_buffer(layer_id)
        if kv_cache is None:
            return False
        page_size = pool.get_extra_key_page_size(layer_id)
        kv_layout = (
            KVLayout.UNIFORM_FP8
            if pool.uniform_fp8
            else pool.get_extra_key_layout(layer_id)
        )
        core = view.metadata.core_metadata
        req, pos = indexer_mod.request_rows(view, fb, rows)
        pos = indexer_mod.positions_for(pos, positions)
        if pos.shape[0] < rows:
            n = pos.shape[0]
            x, req, pos = x[:n], req[:n], pos[:n]
            rows = n
        freqs_cis = torch.view_as_real(attn.freqs_cis).flatten(-2)

        if ratio == 1:
            proj = tiny_gemm_bf16(x, comp.wkv.weight)
            out_loc = core.c1_out_loc
            state = None
        else:
            state = pool.get_attention_compress_states(layer_id)
            proj = tiny_gemm_bf16(x, comp.wkv_gate.weight, out_dtype=torch.float32)
            out_loc = core.c2_out_loc

        if owns_k:
            assert out_loc is not None
            index_k_cache = pool.get_index_k_with_scale_buffer(layer_id)
            ik_page_bytes = index_k_cache.shape[1]
            ik_page_size = ik_page_bytes // fused_index_k.SLOT_BYTES
            lid = fused_compress_index_k.layout_id(kv_layout)
            use_fused_compress_ik = (
                ik_page_bytes % fused_index_k.SLOT_BYTES == 0
                and kv_cache.dtype in (torch.uint8, torch.float8_e4m3fn)
                and kv_cache.is_contiguous()
                and indexer.wk.bias is None
                and indexer.wk.weight.dtype == torch.bfloat16
                and fused_compress_index_k.supports(
                    rows,
                    tuple(indexer.wk.weight.shape),
                    ratio,
                    page_size,
                    kv_layout,
                )
                and (
                    not torch.cuda.is_current_stream_capturing()
                    or fused_compress_index_k.is_loaded(proj.device.index, ratio, lid)
                )
            )
            if use_fused_compress_ik:
                fused_compress_index_k.fused_compress_index_k(
                    proj,
                    comp.norm.weight.data,
                    comp.norm.eps,
                    freqs_cis,
                    pos,
                    core.raw_out_loc,
                    kv_cache,
                    indexer.wk.weight,
                    indexer.k_norm.weight.data,
                    indexer.k_norm.eps,
                    out_loc,
                    index_k_cache,
                    ratio=ratio,
                    kv_page_size=page_size,
                    kv_layout=kv_layout,
                    kv_state=state.kv_score_buffer.kv_score
                    if state is not None
                    else None,
                    req=req if state is not None else None,
                    ring_size=state.ring_size if state is not None else 1,
                    draft_len=draft_len,
                )
                return True

        if ratio == 1:
            latent = c1_decode_norm_rope_store(
                proj,
                comp.norm.weight.data,
                pos,
                core.raw_out_loc,
                comp.norm.eps,
                freqs_cis,
                kv_cache,
                page_size=page_size,
                layout=kv_layout,
            )
        else:
            assert state is not None
            latent = c2_decode_norm_rope_store(
                proj,
                state.kv_score_buffer.kv_score,
                comp.norm.weight.data,
                pos,
                req,
                core.raw_out_loc,
                comp.norm.eps,
                freqs_cis,
                kv_cache,
                page_size=page_size,
                ring_size=state.ring_size,
                draft_len=draft_len,
                layout=kv_layout,
            )

        if owns_k:
            pos_i64 = pos.dtype == torch.int64
            use_fused = (
                ik_page_bytes % fused_index_k.SLOT_BYTES == 0
                and indexer.wk.bias is None
                and indexer.wk.weight.dtype == torch.bfloat16
                and fused_index_k.supports(
                    latent.shape[0], tuple(indexer.wk.weight.shape), ratio
                )
                and (
                    not torch.cuda.is_current_stream_capturing()
                    or fused_index_k.is_loaded(
                        latent.device.index, ik_page_size, ratio, pos_i64
                    )
                )
            )
            if use_fused:
                fused_index_k.fused_index_k(
                    latent,
                    indexer.wk.weight,
                    indexer.k_norm.weight.data,
                    indexer.k_norm.eps,
                    freqs_cis,
                    pos,
                    out_loc,
                    index_k_cache,
                    ratio=ratio,
                )
            else:
                index_k_norm_rope_pack_store(
                    indexer.forward_wk(latent),
                    indexer.k_norm.weight.data,
                    indexer.k_norm.eps,
                    freqs_cis,
                    pos,
                    out_loc,
                    index_k_cache,
                    ratio=ratio,
                )
        return True
