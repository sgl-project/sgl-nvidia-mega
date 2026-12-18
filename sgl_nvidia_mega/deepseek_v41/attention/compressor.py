# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot attn_compressor_fast: low-latency ratio-1 / -2 compressor + index-K cache write
for decode and static target-verify steps (1-24 rows).

Plugs into SGLang's ``DeepseekV4AttnBackend.forward_low_ratio_sources`` via the
``compressor_ops`` binding so SGLang retains all skip checks (idle, encoder SWA replay,
tail-source layer, CP, prefill graph, ragged verify, split index-K) and fallbacks:

- ``project`` runs ``wkv`` / ``wkv_gate`` on SGLang's ``tiny_gemm_bf16`` (one SM103
  tensor-core cluster launch with PDL, no ``splitKreduce``; not bitwise with cuBLAS due
  to FP32 summation order, ~2e-6 relative error);
- ``fused_compress_and_index_k`` fuses pair-pool + RMSNorm + main-KV RoPE/quant/paged
  store and index-K ``wk`` + ``k_norm`` + RoPE + two-stage FP4 pack + 68B cache store
  into one zero-cluster SM103 kernel (``sm103/attention/fused_compress_index_k.py``,
  bitwise identical to ``c1/c2_decode_norm_rope_store`` + ``fused_index_k`` on
  ``KVLayout.V41_NEW`` and ``KVLayout.V41_FP4_NEW``);
- ``fused_index_k`` fuses ``wk`` + ``k_norm`` + RoPE + FP4 pack + 68B store on other
  layouts (``sm103/attention/fused_index_k.py``, bitwise identical to
  ``index_k_norm_rope_pack_store(tiny_gemm_bf16(latent, wk), ...)``).

Build checks both fused kernels bit for bit against SGLang's kernels.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sgl_nvidia_mega.deepseek_v41 import arch

# sm103's kernels (the slot's SLOT_ARCHES; no sm107 build)
fused_compress_index_k = arch.kernels("attention.fused_compress_index_k")
fused_index_k = arch.kernels("attention.fused_index_k")

logger = logging.getLogger(__name__)

MAX_ROWS = 24

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/gemm/tiny_gemm.py": (
        "tiny_gemm_bf16",
        "tiny_gemm_bf16(out_dtype)",
    ),
    "kernels/ops/attention/dsv4/fp4_indexer_rope.py": ("index_k_norm_rope_pack_store",),
    "kernels/ops/attention/dsv4/low_ratio_compress.py": (
        "KVLayout",
        "c1_decode_norm_rope_store",
        "c2_decode_norm_rope_store",
    ),
    "srt/layers/attention/deepseek_v4_backend.py": (
        "forward_low_ratio_sources(compressor_ops)",
    ),
    "srt/layers/attention/dsv4/dsv41_sparse.py": (
        "use_fused_compress",
        "use_fused_gate",
        "wkv_gate",
        "wkv",
        "norm",
        "eps",
        "wk",
        "k_norm",
    ),
    "srt/mem_cache/deepseek_v4_memory_pool.py": ("DSV41_INDEX_PAGE_SIZE",),
}

SGLANG_REQUIRES = {
    "srt/layers/attention/deepseek_v4_backend.py:forward_low_ratio_sources(compressor_ops)": (
        "sglang#56899"
    ),
}


def _index_k_page_size() -> int:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DSV41_INDEX_PAGE_SIZE

    return int(DSV41_INDEX_PAGE_SIZE)


def reason(attn) -> str:
    """Why slot attn_compressor_fast cannot take this layer's compressor, or ""."""
    comp = attn.compressor
    if comp is None:
        return "no compressor"
    if attn.compress_ratio not in (1, 2):
        return f"compress ratio {attn.compress_ratio}"
    if not comp.use_fused_compress:
        return "fused compressor disabled"
    if attn.compress_ratio == 2:
        if not comp.use_fused_gate:
            return "compressor has no fused wkv_gate"
        w = comp.wkv_gate
    else:
        w = comp.wkv
    if w.bias is not None or w.weight.dtype != torch.bfloat16:
        return "compressor projection is not bias-free BF16"
    return ""


class StepCompressor:
    """Fast decode/verify compressor + fused index-K cache writer implementing SGLang's
    ``LowRatioCompressorOps`` protocol."""

    def __init__(self, device_index: int, page_size: Optional[int] = None):
        if page_size is None:
            page_size = _index_k_page_size()
        self.page_size = page_size
        fused_index_k.precompile(device_index, page_size=page_size, ratios=(1, 2))
        fused_compress_index_k.precompile(device_index, ratios=(1, 2))
        self.check(device_index, page_size=page_size)
        logger.info(
            "NVIDIA megakernel: slot attn_compressor_fast compiled and checked "
            "bit for bit for index-K page_size=%d (steps with any other page size "
            "or unloaded kernel decline to SGLang)",
            page_size,
        )

    @staticmethod
    def check(device_index: int, page_size: Optional[int] = None) -> None:
        """Verify ``fused_index_k`` and ``fused_compress_index_k`` bit for bit against
        SGLang's reference kernels across ratios 1 and 2 and supported KV layouts."""
        if page_size is None:
            page_size = _index_k_page_size()
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
            index_k_norm_rope_pack_store,
        )
        from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
            KVLayout,
            c1_decode_norm_rope_store,
            c2_decode_norm_rope_store,
        )
        from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

        dev = torch.device("cuda", device_index)
        gen = torch.Generator(device=dev).manual_seed(43)
        rows = 6
        pages = max(4, (256 + page_size - 1) // page_size)
        norm_w = (1.0 + 0.1 * torch.randn(512, device=dev, generator=gen)).bfloat16()
        knorm_w = (1.0 + 0.1 * torch.randn(128, device=dev, generator=gen)).bfloat16()
        wk = (torch.randn(128, 512, device=dev, generator=gen) * 0.1).bfloat16()
        freqs = torch.randn(256, 64, dtype=torch.float32, device=dev, generator=gen)
        pos = torch.arange(100, 100 + rows, dtype=torch.int64, device=dev)
        req = torch.zeros(rows, dtype=torch.int64, device=dev)
        ring_size = 8

        for ratio in (1, 2):
            if ratio == 1:
                proj = (
                    torch.randn(rows, 512, device=dev, generator=gen) * 0.3
                ).bfloat16()
                raw_loc = torch.tensor(
                    [20, 21, 22, 23, 24, 0], dtype=torch.int64, device=dev
                )
                ik_loc = raw_loc
            else:
                proj = (
                    torch.randn(
                        rows, 1024, dtype=torch.float32, device=dev, generator=gen
                    )
                    * 0.3
                )
                raw_loc = torch.tensor(
                    [-1, 202, -1, 206, -1, 0], dtype=torch.int64, device=dev
                )
                ik_loc = torch.tensor(
                    [-1, 101, -1, 103, -1, 0], dtype=torch.int64, device=dev
                )

            st_init = (
                torch.randn(
                    (2 * ring_size, 1024),
                    dtype=torch.float32,
                    device=dev,
                    generator=gen,
                )
                * 0.2
            )
            for kv_layout, kv_bytes in (
                (KVLayout.V41_NEW, 528),
                (KVLayout.V41_FP4_NEW, 288),
            ):
                kv_ref = torch.full(
                    (pages, page_size * kv_bytes), 0x5A, dtype=torch.uint8, device=dev
                )
                kv_opt = kv_ref.clone()
                ik_sgl = torch.full(
                    (pages, page_size * fused_index_k.SLOT_BYTES),
                    0xA5,
                    dtype=torch.uint8,
                    device=dev,
                )
                ik_ref = ik_sgl.clone()
                ik_opt = ik_sgl.clone()
                st_ref = st_init.clone()
                st_opt = st_init.clone()

                if ratio == 1:
                    lat_ref = c1_decode_norm_rope_store(
                        proj,
                        norm_w,
                        pos,
                        raw_loc,
                        1e-6,
                        freqs,
                        kv_ref,
                        page_size=page_size,
                        layout=kv_layout,
                    )
                else:
                    lat_ref = c2_decode_norm_rope_store(
                        proj,
                        st_ref,
                        norm_w,
                        pos,
                        req,
                        raw_loc,
                        1e-6,
                        freqs,
                        kv_ref,
                        page_size=page_size,
                        ring_size=ring_size,
                        draft_len=rows,
                        layout=kv_layout,
                    )
                index_k_norm_rope_pack_store(
                    tiny_gemm_bf16(lat_ref, wk),
                    knorm_w,
                    1e-6,
                    freqs,
                    pos,
                    ik_loc,
                    ik_sgl,
                    ratio=ratio,
                )
                fused_index_k.fused_index_k(
                    lat_ref, wk, knorm_w, 1e-6, freqs, pos, ik_loc, ik_ref, ratio=ratio
                )
                fused_compress_index_k.fused_compress_index_k(
                    proj,
                    norm_w,
                    1e-6,
                    freqs,
                    pos,
                    raw_loc,
                    kv_opt,
                    wk,
                    knorm_w,
                    1e-6,
                    ik_loc,
                    ik_opt,
                    ratio=ratio,
                    kv_page_size=page_size,
                    kv_layout=kv_layout,
                    kv_state=st_opt if ratio == 2 else None,
                    req=req if ratio == 2 else None,
                    ring_size=ring_size if ratio == 2 else 1,
                    draft_len=rows if ratio == 2 else 1,
                )
                torch.cuda.synchronize(dev)
                if not torch.equal(ik_ref, ik_sgl):
                    raise RuntimeError(
                        f"NVIDIA megakernel: slot attn_compressor_fast: fused_index_k "
                        f"differs from SGLang at ratio={ratio}, layout={kv_layout}"
                    )
                if not torch.equal(kv_opt, kv_ref) or not torch.equal(ik_opt, ik_ref):
                    raise RuntimeError(
                        f"NVIDIA megakernel: slot attn_compressor_fast: "
                        f"fused_compress_index_k differs from SGLang at ratio={ratio}, "
                        f"layout={kv_layout}"
                    )
                if ratio == 2 and not torch.equal(
                    st_opt.view(torch.int32), st_ref.view(torch.int32)
                ):
                    raise RuntimeError(
                        f"NVIDIA megakernel: slot attn_compressor_fast: "
                        f"fused_compress_index_k state differs at layout={kv_layout}"
                    )

    @staticmethod
    def project(layer, x: torch.Tensor) -> Optional[torch.Tensor]:
        """Project ``x`` with ``tiny_gemm_bf16`` for 1-MAX_ROWS BF16 contiguous inputs,
        else return ``None`` to fall back to SGLang's projection."""
        from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

        rows = x.shape[0]
        if (
            rows == 0
            or rows > MAX_ROWS
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            return None
        comp = layer.compressor
        if layer.compress_ratio == 1:
            return tiny_gemm_bf16(x, comp.wkv.weight)
        if layer.compress_ratio == 2:
            return tiny_gemm_bf16(x, comp.wkv_gate.weight, out_dtype=torch.float32)
        return None

    @staticmethod
    def fused_compress_and_index_k(
        *,
        layer,
        projected: torch.Tensor,
        freqs_cis: torch.Tensor,
        pos: torch.Tensor,
        req: torch.Tensor,
        raw_out_loc: torch.Tensor,
        out_loc: torch.Tensor,
        kv_cache: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_size: int,
        kv_layout,
        kv_score: Optional[torch.Tensor],
        ring_size: int,
        draft_len: int,
    ) -> bool:
        """Run the single-launch fused compressor + index-K kernel when supported."""
        rows = projected.shape[0]
        ratio = layer.compress_ratio
        comp = layer.compressor
        indexer = layer.indexer
        ik_page_bytes = index_k_cache.shape[1]
        lid = fused_compress_index_k.layout_id(kv_layout)
        if not (
            0 < rows <= MAX_ROWS
            and projected.is_contiguous()
            and ik_page_bytes % fused_index_k.SLOT_BYTES == 0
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
            and fused_compress_index_k.is_loaded(projected.device.index, ratio, lid)
        ):
            return False
        fused_compress_index_k.fused_compress_index_k(
            projected,
            comp.norm.weight.data,
            comp.norm.eps,
            freqs_cis,
            pos,
            raw_out_loc,
            kv_cache,
            indexer.wk.weight,
            indexer.k_norm.weight.data,
            indexer.k_norm.eps,
            out_loc,
            index_k_cache,
            ratio=ratio,
            kv_page_size=page_size,
            kv_layout=kv_layout,
            kv_state=kv_score,
            req=req if kv_score is not None else None,
            ring_size=ring_size,
            draft_len=draft_len,
        )
        return True

    @staticmethod
    def fused_index_k(
        *,
        layer,
        latent: torch.Tensor,
        freqs_cis: torch.Tensor,
        pos: torch.Tensor,
        out_loc: torch.Tensor,
        index_k_cache: torch.Tensor,
    ) -> bool:
        """Run the fused index-K projection + norm + RoPE + FP4 pack + store kernel."""
        rows = latent.shape[0]
        ratio = layer.compress_ratio
        indexer = layer.indexer
        ik_page_bytes = index_k_cache.shape[1]
        ik_page_size = ik_page_bytes // fused_index_k.SLOT_BYTES
        pos_i64 = pos.dtype == torch.int64
        if not (
            0 < rows <= MAX_ROWS
            and ik_page_bytes % fused_index_k.SLOT_BYTES == 0
            and indexer.wk.bias is None
            and indexer.wk.weight.dtype == torch.bfloat16
            and fused_index_k.supports(rows, tuple(indexer.wk.weight.shape), ratio)
            and fused_index_k.is_loaded(
                latent.device.index, ik_page_size, ratio, pos_i64
            )
        ):
            return False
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
        return True
