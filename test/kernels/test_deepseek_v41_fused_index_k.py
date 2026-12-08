# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SM103 fused index-K projection + k_norm + RoPE + two-stage FP4 pack + 68B cache store
(sm103/attention/fused_index_k.py) and slot attn_compressor_fast chain parity."""

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.sm103.attention import fused_index_k

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="requires SM100+ CUDA device",
)


@pytest.mark.parametrize("rows", [1, 2, 4, 6, 8, 16, 24])
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("page_size", [64, 128])
def test_fused_index_k_matches_sglang_bitwise(rows, ratio, pos_dtype, page_size):
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
        index_k_norm_rope_pack_store,
    )
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

    torch.manual_seed(rows * 31 + ratio * 7 + page_size)
    dev = "cuda"
    latent = torch.randn(rows, 512, dtype=torch.bfloat16, device=dev) * 0.5
    wk = torch.randn(128, 512, dtype=torch.bfloat16, device=dev) * 0.1
    knorm_w = torch.randn(128, dtype=torch.bfloat16, device=dev) + 1.0
    freqs = torch.randn(4096, 64, dtype=torch.float32, device=dev)
    positions = torch.arange(100, 100 + rows, dtype=pos_dtype, device=dev)
    # Mix valid slots, incomplete-group (-1), and padding (0) slots.
    loc = torch.tensor(
        [
            -1
            if (ratio == 2 and i % 2 == 0)
            else (0 if i == rows - 1 and rows > 4 else page_size + i * 3 + 1)
            for i in range(rows)
        ],
        dtype=torch.int64,
        device=dev,
    )
    num_pages = 4
    cache_ref = torch.zeros(
        (num_pages, page_size * fused_index_k.SLOT_BYTES), dtype=torch.uint8, device=dev
    )
    cache_opt = torch.zeros_like(cache_ref)

    index_k_norm_rope_pack_store(
        tiny_gemm_bf16(latent, wk),
        knorm_w,
        1e-6,
        freqs,
        positions,
        loc,
        cache_ref,
        ratio=ratio,
    )
    fused_index_k.fused_index_k(
        latent,
        wk,
        knorm_w,
        1e-6,
        freqs,
        positions,
        loc,
        cache_opt,
        ratio=ratio,
    )
    torch.cuda.synchronize()
    assert torch.equal(cache_ref, cache_opt)


def test_fused_index_k_all_inactive_and_graph_capture():
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
        index_k_norm_rope_pack_store,
    )
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

    torch.manual_seed(42)
    dev = "cuda"
    rows, page_size = 6, 128
    latent = torch.randn(rows, 512, dtype=torch.bfloat16, device=dev) * 0.5
    wk = torch.randn(128, 512, dtype=torch.bfloat16, device=dev) * 0.1
    knorm_w = torch.randn(128, dtype=torch.bfloat16, device=dev) + 1.0
    freqs = torch.randn(4096, 64, dtype=torch.float32, device=dev)
    positions = torch.arange(200, 200 + rows, dtype=torch.int64, device=dev)
    loc_inactive = torch.tensor([-1, 0, -1, 0, -1, 0], dtype=torch.int64, device=dev)
    loc_active = torch.tensor(
        [-1, 130, -1, 131, -1, 132], dtype=torch.int64, device=dev
    )

    fused_index_k.precompile(torch.cuda.current_device(), page_size=page_size)
    assert fused_index_k.is_loaded(torch.cuda.current_device(), page_size, 2, True)

    cache_ref = torch.full((4, page_size * 68), 0xA5, dtype=torch.uint8, device=dev)
    cache_opt = cache_ref.clone()
    fused_index_k.fused_index_k(
        latent, wk, knorm_w, 1e-6, freqs, positions, loc_inactive, cache_opt, ratio=2
    )
    torch.cuda.synchronize()
    assert torch.equal(cache_ref, cache_opt)

    # Capture + replay inside CUDA graph matches eager stock path bit for bit.
    cache_ref.zero_()
    cache_opt.zero_()
    index_k_norm_rope_pack_store(
        tiny_gemm_bf16(latent, wk),
        knorm_w,
        1e-6,
        freqs,
        positions,
        loc_active,
        cache_ref,
        ratio=2,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused_index_k.fused_index_k(
            latent, wk, knorm_w, 1e-6, freqs, positions, loc_active, cache_opt, ratio=2
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cache_ref, cache_opt)


def test_c2_and_c1_fast_chain_parity():
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
        index_k_norm_rope_pack_store,
    )
    from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
        KVLayout,
        c1_decode_norm_rope_store,
        c2_decode_norm_rope_store,
    )
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

    torch.manual_seed(7)
    dev = "cuda"
    rows, hidden, ring_size = 6, 5120, 8
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device=dev) * 0.1
    w1024 = torch.randn(1024, hidden, dtype=torch.bfloat16, device=dev) * 0.05
    w512 = torch.randn(512, hidden, dtype=torch.bfloat16, device=dev) * 0.05
    wk = torch.randn(128, 512, dtype=torch.bfloat16, device=dev) * 0.1
    norm_w = torch.ones(512, dtype=torch.bfloat16, device=dev)
    knorm_w = torch.ones(128, dtype=torch.bfloat16, device=dev)
    freqs = torch.randn(4096, 64, dtype=torch.float32, device=dev)
    pos = torch.arange(100, 100 + rows, dtype=torch.int64, device=dev)
    req = torch.zeros(rows, dtype=torch.int64, device=dev)
    raw_loc = torch.tensor([-1, 130, -1, 131, -1, 132], dtype=torch.int64, device=dev)
    loc_c1 = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int64, device=dev)

    # c2 chain: projection matches within ~1e-5 relative error, active latents match closely.
    p_ref = torch.mm(x, w1024.t(), out_dtype=torch.float32)
    p_opt = tiny_gemm_bf16(x, w1024, out_dtype=torch.float32)
    assert ((p_ref - p_opt).abs().max() / p_ref.abs().max()).item() < 1e-4

    kv_ref = torch.zeros((4, 128 * 528), dtype=torch.uint8, device=dev)
    kv_opt = torch.zeros_like(kv_ref)
    ik_ref = torch.zeros((4, 128 * 68), dtype=torch.uint8, device=dev)
    ik_opt = torch.zeros_like(ik_ref)
    lat_ref = c2_decode_norm_rope_store(
        p_ref,
        torch.zeros((4 * ring_size, 1024), dtype=torch.float32, device=dev),
        norm_w,
        pos,
        req,
        raw_loc,
        1e-6,
        freqs,
        kv_ref,
        page_size=128,
        ring_size=ring_size,
        draft_len=rows,
        layout=KVLayout.V41_NEW,
    )
    lat_opt = c2_decode_norm_rope_store(
        p_opt,
        torch.zeros((4 * ring_size, 1024), dtype=torch.float32, device=dev),
        norm_w,
        pos,
        req,
        raw_loc,
        1e-6,
        freqs,
        kv_opt,
        page_size=128,
        ring_size=ring_size,
        draft_len=rows,
        layout=KVLayout.V41_NEW,
    )
    active = raw_loc > 0
    torch.testing.assert_close(lat_opt[active], lat_ref[active], rtol=1e-2, atol=1e-2)
    index_k_norm_rope_pack_store(
        tiny_gemm_bf16(lat_opt, wk), knorm_w, 1e-6, freqs, pos, raw_loc, ik_ref, ratio=2
    )
    fused_index_k.fused_index_k(
        lat_opt, wk, knorm_w, 1e-6, freqs, pos, raw_loc, ik_opt, ratio=2
    )
    torch.cuda.synchronize()
    assert torch.equal(ik_ref, ik_opt)

    # c1 chain: projection + fused_index_k parity.
    p1_ref = torch.mm(x, w512.t())
    p1_opt = tiny_gemm_bf16(x, w512)
    assert (p1_ref.float() - p1_opt.float()).abs().max().item() < 5e-3
    lat1_opt = c1_decode_norm_rope_store(
        p1_opt,
        norm_w,
        pos,
        loc_c1,
        1e-6,
        freqs,
        torch.zeros((4, 128 * 528), dtype=torch.uint8, device=dev),
        page_size=128,
        layout=KVLayout.V41_NEW,
    )
    ik_ref.zero_()
    ik_opt.zero_()
    index_k_norm_rope_pack_store(
        tiny_gemm_bf16(lat1_opt, wk), knorm_w, 1e-6, freqs, pos, loc_c1, ik_ref, ratio=1
    )
    fused_index_k.fused_index_k(
        lat1_opt, wk, knorm_w, 1e-6, freqs, pos, loc_c1, ik_opt, ratio=1
    )
    torch.cuda.synchronize()
    assert torch.equal(ik_ref, ik_opt)
