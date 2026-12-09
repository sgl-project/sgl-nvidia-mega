# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fixed launch config for the RoPE calls of FusedQKNorm._forward_triton (per-row arithmetic unchanged).

install() registers one HookRegistry AROUND hook on FusedQKNorm._forward_triton
(sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store). RoPE calls (the SWA layers) run ``_forward_triton_rope``:
SGLang 1207's ``_forward_triton`` body with BLOCK_M / NUM_WARPS below (the served ``_triton_config`` picks 4 rows below
1024 rows, else 8 / 16 / 32; the row reduction is over head_dim inside one row, so BLOCK_M only changes rows per
program) and ``_qk_rms_norm_fwd_kernel_rd1a``, which issues the POS / COS_SIN / CACHE_LOC loads (graph inputs, never
written by the PDL predecessor qkv GEMM) before gdc_wait; QKV loads stay after it. Every other call runs the stock
method.
"""

from __future__ import annotations

import triton
import triton.language as tl

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/attention/muse_spark_qk_norm_rope_store.py": ("is_arch_support_pdl",),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


FP8_E4M3_MAX = 448.0
BLOCK_M = 4  # rows per program on RoPE calls
NUM_WARPS = 4


@triton.jit
def _qk_rms_norm_fwd_kernel_rd1a(
    QKV,
    Q_OUT,
    K_OUT,
    POS,
    COS_SIN,
    K_CACHE,
    V_CACHE,
    CACHE_LOC,
    eps,
    stride_qkv,
    n_rows,
    kv_capacity,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_KV_STORE: tl.constexpr,
    FP8_KV_STORE: tl.constexpr,
    PAGE: tl.constexpr = 1,  # HND page size; 1 = slot rows (1207)
    USE_PDL: tl.constexpr = False,
    FP8_MAX: tl.constexpr = FP8_E4M3_MAX,
):
    # SGLang 1207 (11249fb587ad) _qk_rms_norm_fwd_kernel, statement for statement, with the graph-input loads above the
    # wait. 1207 differs from the 1119 base by the HND page layout (PAGE, kv_dst) only.
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BD)
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    if HAS_KV_STORE:
        HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    else:
        HEADS: tl.constexpr = NUM_Q_HEADS + NUM_KV_HEADS
    token = rows // HEADS
    head = rows % HEADS
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS
    # ---- R-D1a: graph inputs before the dependency wait
    if HAS_ROPE:
        pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
        freq = cols // 2
        cs_mask = row_mask[:, None] & (cols < D)[None, :]
        cos = tl.load(
            COS_SIN + pos[:, None] * D + freq[None, :], mask=cs_mask, other=1.0
        )
        sin = tl.load(
            COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=cs_mask, other=0.0
        )
    if HAS_KV_STORE:
        loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    src = token * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
    x = raw.to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) / D
    rstd = tl.rsqrt(var + eps)
    x = x * rstd[:, None]

    if HAS_ROPE:
        x = x.to(QKV.dtype.element_ty).to(tl.float32)
        partner_cols = cols ^ 1
        xp = tl.load(
            QKV + src[:, None] + partner_cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        xp = (xp * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        is_even = (cols % 2 == 0)[None, :]
        x = tl.where(is_even, x * cos - xp * sin, xp * sin + x * cos)
    if FP8_KV_STORE:
        x = x.to(QKV.dtype.element_ty).to(tl.float32)
    if HAS_KV_STORE:
        x = tl.where(is_v[:, None], raw.to(tl.float32), x)
        if FP8_KV_STORE:
            x = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX)
        kv_mask = mask & (loc != 0)[:, None]
        kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
        # HND: [page, head, offset, D]; PAGE == 1 is the slot-row layout (1207).
        kv_dst = (
            (loc // PAGE) * (NUM_KV_HEADS * PAGE * D)
            + kv_head * (PAGE * D)
            + (loc % PAGE) * D
        )
        tl.store(
            K_CACHE + kv_dst[:, None] + cols[None, :], x, mask=kv_mask & is_k[:, None]
        )
        tl.store(
            V_CACHE + kv_dst[:, None] + cols[None, :], x, mask=kv_mask & is_v[:, None]
        )

    q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
    k_dst = tl.where(is_k, (token * NUM_KV_HEADS + head - NUM_Q_HEADS) * D, 0)
    tl.store(Q_OUT + q_dst[:, None] + cols[None, :], x, mask=mask & is_q[:, None])
    tl.store(K_OUT + k_dst[:, None] + cols[None, :], x, mask=mask & is_k[:, None])


_TARGET = "sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store.FusedQKNorm._forward_triton"


def _forward_triton_rope(self, qkv, positions, cos_sin_cache, kv_store):
    """SGLang 1207 (11249fb587ad) FusedQKNorm._forward_triton with BLOCK_M / NUM_WARPS and the early-load kernel;
    everything else as the stock method."""
    import sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store as qkn
    import torch

    tokens = qkv.shape[0]
    d = self._head_dim
    fp8_kv = kv_store is not None and kv_store[0].dtype == torch.float8_e4m3fn
    q_out = torch.empty(
        tokens,
        self._num_q_heads * d,
        dtype=torch.float8_e4m3fn if fp8_kv else qkv.dtype,
        device=qkv.device,
    )
    k_out = torch.empty(
        tokens, self._num_kv_heads * d, dtype=qkv.dtype, device=qkv.device
    )
    has_kv = kv_store is not None
    heads = self._num_q_heads + self._num_kv_heads * (2 if has_kv else 1)
    n_rows = tokens * heads
    block_m, num_warps = BLOCK_M, NUM_WARPS
    has_rope = positions is not None
    pdl = {"USE_PDL": True, "launch_pdl": True} if qkn.is_arch_support_pdl() else {}
    if has_rope:
        assert cos_sin_cache.is_contiguous() and positions.is_contiguous()
    if has_kv:
        k_cache, v_cache, cache_loc = kv_store
        assert k_cache.is_contiguous() and v_cache.is_contiguous()
        cache_loc = cache_loc.contiguous()
        page = k_cache.shape[2] if k_cache.dim() == 4 else 1
    _qk_rms_norm_fwd_kernel_rd1a[(triton.cdiv(n_rows, block_m),)](
        qkv,
        q_out,
        k_out,
        positions if has_rope else qkv,
        cos_sin_cache if has_rope else qkv,
        k_cache if has_kv else qkv,
        v_cache if has_kv else qkv,
        cache_loc if has_kv else qkv,
        self._eps,
        qkv.stride(0),
        n_rows,
        k_cache.shape[0] * page if has_kv else 0,
        self._num_q_heads,
        self._num_kv_heads,
        d,
        triton.next_power_of_2(d),
        block_m,
        HAS_ROPE=has_rope,
        HAS_KV_STORE=has_kv,
        FP8_KV_STORE=fp8_kv,
        PAGE=page if has_kv else 1,
        num_warps=num_warps,
        **pdl,
    )
    return q_out, k_out


def _forward_triton_around(
    original, self, qkv, positions=None, cos_sin_cache=None, kv_store=None
):
    """AROUND FusedQKNorm._forward_triton: the fixed launch config on RoPE calls only."""
    if positions is not None:
        return _forward_triton_rope(self, qkv, positions, cos_sin_cache, kv_store)
    return original(self, qkv, positions, cos_sin_cache, kv_store)


_state = {}


def install():
    if _state.get("installed"):
        return _state
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(_TARGET, _forward_triton_around, HookType.AROUND)
    _state.update(installed=True)
    return _state
