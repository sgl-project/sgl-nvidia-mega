# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Per-head q/k RMS norm (+ interleaved rope) + FP8 quant of q + FP8 paged K/V-cache store, one kernel.

Stock prefill (Muse Spark, FP8 KV, TRT-LLM MHA backend) runs two kernels per layer:
  1. FusedQKNorm (Triton `_qk_rms_norm_fwd_kernel`) inside the captured graph segment: reads q, k (bf16, strided slices
     of qkv), writes contiguous bf16 q_out, k_out;
  2. `fused_fp8_qkv_kv_cache` inside the eager attention break: reads q_out, k_out, v, writes fp8 q and the fp8 K/V cache.
This kernel reads q, k, v straight from qkv and writes only the fp8 q and the fp8 cache rows (252 MB at M=32k TP4 vs
~550 MB for the pair). Token-major tiles: [BT tokens, heads, 64]; cos/sin loaded once per token (32 freqs), rope pairs
handled in registers (no partner reload).

Numerics follow the stock pair step by step: fp32 sum of squares / D, rsqrt(var + eps), x * rstd; with rope: round to
bf16, rotate in fp32 (same expressions), round to bf16; without rope: round to bf16; then clamp to +-448 and convert
to e4m3 (RN, as the stock cast). V: bf16 -> clamp -> e4m3. Slot 0 (CUDA-graph padding row) is skipped like the stock
fused store. Only the fp32 reduction order can differ from the stock Triton tile.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

FP8_MAX = tl.constexpr(448.0)


@triton.jit
def _ld_pairs(
    ptr, H: tl.constexpr, BT: tl.constexpr, D: tl.constexpr, m3, SPLIT: tl.constexpr
):
    """[BT, H, D] bf16 rows at ptr ([BT, H, 1] base pointers) -> (even, odd) fp32 [BT, H, D/2], mean square [BT, H]."""
    if SPLIT:
        c = tl.arange(0, D)
        x = tl.load(ptr + c[None, None, :], mask=m3, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=2) / D
        xe, xo = tl.split(tl.reshape(x, [BT, H, D // 2, 2]))
    else:
        c2 = tl.arange(0, D // 2)
        xe = tl.load(ptr + 2 * c2[None, None, :], mask=m3, other=0.0).to(tl.float32)
        xo = tl.load(ptr + 2 * c2[None, None, :] + 1, mask=m3, other=0.0).to(tl.float32)
        var = (tl.sum(xe * xe, axis=2) + tl.sum(xo * xo, axis=2)) / D
    return xe, xo, var


@triton.jit
def _st_pairs(
    ptr,
    xe,
    xo,
    H: tl.constexpr,
    BT: tl.constexpr,
    D: tl.constexpr,
    m3,
    SPLIT: tl.constexpr,
):
    if SPLIT:
        c = tl.arange(0, D)
        x = tl.reshape(tl.join(xe, xo), [BT, H, D])
        tl.store(ptr + c[None, None, :], x.to(ptr.dtype.element_ty), mask=m3)
    else:
        c2 = tl.arange(0, D // 2)
        tl.store(ptr + 2 * c2[None, None, :], xe.to(ptr.dtype.element_ty), mask=m3)
        tl.store(ptr + 2 * c2[None, None, :] + 1, xo.to(ptr.dtype.element_ty), mask=m3)


@triton.jit
def _qk_fold_kernel(
    QKV,
    Q_OUT,
    K_CACHE,
    V_CACHE,
    CACHE_LOC,
    POS,
    COS_SIN,
    n_tokens,
    stride_qkv,
    stride_kc,
    stride_vc,
    eps,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    USE_PDL: tl.constexpr,
    SPLIT: tl.constexpr,
    CS3D: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    t = pid * BT + tl.arange(0, BT)  # [BT]
    tmask = t < n_tokens
    t64 = t.to(tl.int64)
    HD2: tl.constexpr = D // 2
    c2 = tl.arange(0, HD2)  # pair index (freq)
    hq = tl.arange(0, NQ)
    hk = tl.arange(0, NKV)
    loc = tl.load(CACHE_LOC + t, mask=tmask, other=0).to(tl.int64)
    live = tmask & (loc != 0)
    if HAS_ROPE:
        pos = tl.load(POS + t, mask=tmask, other=0).to(tl.int64)
        if CS3D:
            # per-(token, head) loads in the q tile's own layout (L1 hits; no broadcast layout conversion)
            cp = (
                COS_SIN
                + pos[:, None, None] * D
                + c2[None, None, :]
                + 0 * hq[None, :, None]
            )
            cos = tl.load(cp, mask=tmask[:, None, None], other=1.0)
            sin = tl.load(cp + HD2, mask=tmask[:, None, None], other=0.0)
            ckp = (
                COS_SIN
                + pos[:, None, None] * D
                + c2[None, None, :]
                + 0 * hk[None, :, None]
            )
            kcos = tl.load(ckp, mask=tmask[:, None, None], other=1.0)
            ksin = tl.load(ckp + HD2, mask=tmask[:, None, None], other=0.0)
        else:
            cos = tl.load(
                COS_SIN + pos[:, None] * D + c2[None, :], mask=tmask[:, None], other=1.0
            )  # [BT, D/2]
            sin = tl.load(
                COS_SIN + pos[:, None] * D + HD2 + c2[None, :],
                mask=tmask[:, None],
                other=0.0,
            )
            cos = cos[:, None, :]
            sin = sin[:, None, :]
            kcos = cos
            ksin = sin

    # ---- q: [BT, NQ, D/2] even / odd lanes
    qb = QKV + t64[:, None, None] * stride_qkv + hq[None, :, None] * D
    m3 = tmask[:, None, None]
    xe, xo, var = _ld_pairs(qb, NQ, BT, D, m3, SPLIT)
    rstd = tl.rsqrt(var + eps)[:, :, None]
    xe = (xe * rstd).to(tl.bfloat16).to(tl.float32)
    xo = (xo * rstd).to(tl.bfloat16).to(tl.float32)
    if HAS_ROPE:
        ye = xe * cos - xo * sin
        yo = xe * sin + xo * cos
        xe = ye.to(tl.bfloat16).to(tl.float32)
        xo = yo.to(tl.bfloat16).to(tl.float32)
    xe = tl.minimum(tl.maximum(xe, -FP8_MAX), FP8_MAX)
    xo = tl.minimum(tl.maximum(xo, -FP8_MAX), FP8_MAX)
    qo = Q_OUT + t64[:, None, None] * (NQ * D) + hq[None, :, None] * D
    _st_pairs(qo, xe, xo, NQ, BT, D, m3, SPLIT)

    # ---- k: [BT, NKV, D/2]
    kb = QKV + t64[:, None, None] * stride_qkv + (NQ * D) + hk[None, :, None] * D
    ke, ko, kvar = _ld_pairs(kb, NKV, BT, D, m3, SPLIT)
    krstd = tl.rsqrt(kvar + eps)[:, :, None]
    ke = (ke * krstd).to(tl.bfloat16).to(tl.float32)
    ko = (ko * krstd).to(tl.bfloat16).to(tl.float32)
    if HAS_ROPE:
        ze = ke * kcos - ko * ksin
        zo = ke * ksin + ko * kcos
        ke = ze.to(tl.bfloat16).to(tl.float32)
        ko = zo.to(tl.bfloat16).to(tl.float32)
    ke = tl.minimum(tl.maximum(ke, -FP8_MAX), FP8_MAX)
    ko = tl.minimum(tl.maximum(ko, -FP8_MAX), FP8_MAX)
    lm = live[:, None, None]
    kc = K_CACHE + loc[:, None, None] * stride_kc + hk[None, :, None] * D
    _st_pairs(kc, ke, ko, NKV, BT, D, lm, SPLIT)

    # ---- v: raw -> fp8
    vb = QKV + t64[:, None, None] * stride_qkv + (NQ + NKV) * D + hk[None, :, None] * D
    ve, vo, _ = _ld_pairs(vb, NKV, BT, D, m3, SPLIT)
    ve = tl.minimum(tl.maximum(ve, -FP8_MAX), FP8_MAX)
    vo = tl.minimum(tl.maximum(vo, -FP8_MAX), FP8_MAX)
    vc = V_CACHE + loc[:, None, None] * stride_vc + hk[None, :, None] * D
    _st_pairs(vc, ve, vo, NKV, BT, D, lm, SPLIT)


BT = 1  # tokens per program


def qk_fold(
    qkv_base: torch.Tensor,
    stride_qkv: int,
    n: int,
    nq: int,
    nkv: int,
    d: int,
    eps: float,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_loc: torch.Tensor,
    positions: torch.Tensor | None,
    cos_sin: torch.Tensor | None,
    pdl: bool = False,
) -> torch.Tensor:
    """qkv_base: any tensor whose data_ptr is row 0 col 0 of qkv (row stride `stride_qkv` elements; q | k | v columns
    adjacent). k_cache / v_cache: [slots, nkv * d] fp8 rows (row stride may exceed nkv * d). Returns fp8 q [n, nq * d]."""
    assert k_cache.dtype == torch.float8_e4m3fn and v_cache.dtype == torch.float8_e4m3fn
    assert (
        k_cache.stride(-1) == 1
        and v_cache.stride(-1) == 1
        and k_cache.shape[-1] == nkv * d
    )
    q_out = torch.empty((n, nq * d), dtype=torch.float8_e4m3fn, device=qkv_base.device)
    has_rope = positions is not None
    # B300 sweep at M=32k: rope best = strided pair loads + per-head cos/sin, 4 warps (84 us);
    # NoPE best = contiguous loads + split, 2 warps (63 us).
    split = not has_rope
    cs3d = has_rope
    num_warps = 4 if has_rope else 2
    if has_rope:
        assert (
            cos_sin.dtype == torch.float32
            and cos_sin.is_contiguous()
            and cos_sin.shape[-1] == d
        )
        positions = positions.contiguous()
    cache_loc = cache_loc.contiguous()
    extra = {"launch_pdl": True} if pdl else {}
    _qk_fold_kernel[(triton.cdiv(n, BT),)](
        qkv_base,
        q_out,
        k_cache,
        v_cache,
        cache_loc,
        positions if has_rope else cache_loc,
        cos_sin if has_rope else q_out,
        n,
        stride_qkv,
        k_cache.stride(0),
        v_cache.stride(0),
        eps,
        NQ=nq,
        NKV=nkv,
        D=d,
        BT=BT,
        HAS_ROPE=has_rope,
        USE_PDL=pdl,
        SPLIT=split,
        CS3D=cs3d,
        num_warps=num_warps,
        **extra,
    )
    return q_out
