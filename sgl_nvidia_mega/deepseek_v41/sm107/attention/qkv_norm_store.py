# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from an internal DSV4.1 Rubin tree's python/sglang/kernels/ops/layernorm/qkv_norm_store.py
# (Apache-2.0), itself over SGLang's rmsnorm_mxfp8 and its fused_k_norm_rope_flashmla
# (python/sglang/kernels/jit/csrc/deepseek_v4/main_norm_rope.cuh, Apache-2.0, SGLang Team).
"""The q-LoRA norm + MXFP8 of ``q_norm_quant.rmsnorm_mxfp8`` and the window KV store of
SGLang's ``fused_k_norm_rope_flashmla`` (V4 layout) in one launch (QKV_NORM_STORE, from
internal DSV4.1 Rubin work; chain.ChainOps ``qkv_norm_store``): programs [0, GQ) are
``_rmsnorm_mxfp8_kernel``'s programs, programs [GQ, GQ + M) each store one row's KV.
Both halves are bitwise their standalone kernels: the q half keeps Triton's layout and op
sequence (8 warps), the KV half the CUDA kernel's (256 threads x 2 values, fma partials,
the warp butterfly then the 8 warp sums, IEEE divide by 448).

PDL: every program lets the dependents (wq_b, which streams its weights before its wait)
launch at entry, so the query chain no longer waits for the KV stores to
start. This step's window rows may then still be landing when swap-AB, which gathers the
window KV before its PDL wait (slot kv_before_wait), launches: it gathers the window's
newest tile, which holds all of them, after its wait (``swa_head_after_wait``, routed by
``chain.stores_window_early``). The window's other tiles and every other reader of this
step's rows see them through the PDL waits.

``kv_store_fp8`` launches the KV programs alone (KV_STORE_EARLY_TRIGGER, from internal
work; chain.ChainOps ``kv_store``, 6-8 rows): the window KV store where the q norm runs
apart, bitwise SGLang's store, with the same entry trigger and the same pairing.
SGLang's store lets its dependents launch only after its loads and norm."""

from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

_WARPS = 8
KV_DIM = 512
_NUM_WARPS = gl.constexpr(_WARPS)
_NOPE_DIM = gl.constexpr(448)
_KV_DATA_BYTES = gl.constexpr(576)  # 448 fp8 + 64 bf16
_KV_SCALE_BYTES = gl.constexpr(8)  # 7 ue8m0 scales, one pad byte
# the q rows this launch serves (rmsnorm_mxfp8's plain 128x4 scales: one 128-row atom)
MAX_ROWS = 8


def page_stride(page_size: int) -> int:
    """The V4 window cache's bytes per page (584 per token, rounded up to 576)."""
    return -(-584 * page_size // 576) * 576


@gluon.jit
def _gdc_wait():
    gl.inline_asm_elementwise(
        "griddepcontrol.wait; // $0", "=r", [], dtype=gl.int32, is_pure=False, pack=1
    )


@gluon.jit
def _gdc_launch_dependents():
    gl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; // $0",
        "=r",
        [],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _ue8m0_scale(amax):
    # q_norm_quant.ue8m0_scale
    normalized = amax * (1.0 / 448.0)
    bits = normalized.to(gl.int32, bitcast=True)
    exponent = (bits >> 23) & 255
    mantissa = bits & 0x7FFFFF
    bump = (mantissa != 0) & ~((exponent == 0) & (mantissa <= 0x400000))
    sf = gl.where(normalized <= 0, 0, gl.minimum(exponent + bump.to(gl.int32), 254))
    inv = gl.where(sf == 0, 0, ((254 - sf) << 23)).to(gl.float32, bitcast=True)
    return sf, inv


@gluon.jit
def _q_row(
    X,
    W,
    Y,
    Q,
    S,
    row,
    SX: gl.constexpr,
    K: gl.constexpr,
    EPS: gl.constexpr,
    BLOCK: gl.constexpr,
    GROUPS: gl.constexpr,
    USE_GDC: gl.constexpr,
):
    # _rmsnorm_mxfp8_kernel's live-row branch, in the layout Triton picks for it
    lay: gl.constexpr = gl.BlockedLayout([8], [32], [_NUM_WARPS], [0])
    h = gl.arange(0, BLOCK, lay)
    weight = gl.load(W + h, h < K, 0).to(gl.float32)
    if USE_GDC:
        _gdc_wait()
    v = gl.load(X + row * SX + h, h < K, 0).to(gl.float32)
    inv = gl.rsqrt(gl.sum(v * v, 0) / K + EPS)
    y = (v * inv * weight).to(gl.bfloat16)
    gl.store(Y + row * K + h, y, h < K)
    # mxfp8_epilogue over all groups: amax and the per-element conversion are
    # order-free, so any layout does
    GP: gl.constexpr = BLOCK // 32
    blay: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [_NUM_WARPS, 1], [1, 0])
    vv = gl.convert_layout(gl.reshape(y.to(gl.float32), (GP, 32)), blay)
    g = gl.arange(0, GP, gl.SliceLayout(1, blay))
    e = gl.arange(0, 32, gl.SliceLayout(0, blay))
    gmask = g < GROUPS
    idx = g[:, None] * 32 + e[None, :]
    amax = gl.max(gl.abs(vv), 1)
    sf, scale = _ue8m0_scale(amax)
    q = gl.minimum(gl.maximum(vv * scale[:, None], -448.0), 448.0).to(gl.float8e4nv)
    gl.store(Q + row * K + idx, q, gmask[:, None])
    off = (g // 4) * 512 + ((row % 32) * 4 + ((row // 32) % 4)) * 4 + (g % 4)
    gl.store(S + off, sf.to(gl.uint8), gmask)


@gluon.jit
def _q_pad(S, row, M: gl.constexpr, GROUPS: gl.constexpr, USE_GDC: gl.constexpr):
    # _rmsnorm_mxfp8_kernel's padding branch (plain scales): S may still be read by the
    # previous grid's consumer
    if USE_GDC:
        _gdc_wait()
    off = (row - M) * 512 + gl.arange(
        0, 512, gl.BlockedLayout([2], [32], [_NUM_WARPS], [0])
    )
    pad_row = ((off // 4) % 4) * 32 + ((off // 16) % 32)
    gl.store(
        S + off, gl.zeros_like(off).to(gl.uint8), (off < GROUPS * 128) & (pad_row >= M)
    )


@gluon.jit
def _div_448_rn(a):
    # IEEE divide, as the CUDA store's `fmaxf(1e-4f, amax) / FP8_E4M3_MAX` compiles
    return gl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, 0f43E00000;",
        "=r,r",
        [a],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _kv_row(
    X,
    KVW,
    FREQS,
    POS,
    LOC,
    CACHE,
    r,
    SX: gl.constexpr,
    KV_OFF: gl.constexpr,
    KV_EPS: gl.constexpr,
    PAGE: gl.constexpr,
    PAGE_STRIDE: gl.constexpr,
    USE_GDC: gl.constexpr,
):
    # fused_k_norm_rope_flashmla, V4 layout: thread t holds dims 2t, 2t + 1, so warp w
    # holds dims 64w .. 64w + 63
    lay: gl.constexpr = gl.BlockedLayout([1, 2], [32, 1], [_NUM_WARPS, 1], [1, 0])
    t = gl.arange(0, 256, gl.SliceLayout(1, lay))
    c = gl.arange(0, 2, gl.SliceLayout(0, lay))
    d = t[:, None] * 2 + c[None, :]
    # the CUDA store's load order: position before the wait, then out_loc, input, weight
    # and freqs together
    pos = gl.load(POS + r).to(gl.int64)
    rope_lane = t >= 224
    tt = gl.maximum(t - 224, 0)
    if USE_GDC:
        _gdc_wait()
    loc = gl.load(LOC + r)
    x = gl.load(X + r * SX + KV_OFF + d).to(gl.float32)
    w = gl.load(KVW + d).to(gl.float32)
    fr = gl.load(FREQS + pos * 64 + tt * 2, rope_lane, 0.0)
    fi = gl.load(FREQS + pos * 64 + tt * 2 + 1, rope_lane, 0.0)
    x0, x1 = gl.split(x)
    # sum = fma(x1, x1, fma(x0, x0, 0)), then the warp butterfly 16..1 and the 8 warp
    # sums butterfly 4..1
    total = gl.sum(gl.fma(x1, x1, gl.fma(x0, x0, 0.0)), 0)
    nf = gl.rsqrt(gl.fma(total, 1.0 / 512.0, KV_EPS))
    y = x * nf * w
    if loc >= 0:
        y0, y1 = gl.split(y)
        # RoPE on dims 448 .. 511 (warp 7): re = fma(y0, fr, -(y1 * fi)),
        # im = fma(y0, fi, y1 * fr), as the CUDA store's V4 RoPE compiles
        re = gl.fma(y0, fr, -(y1 * fi))
        im = gl.fma(y0, fi, y1 * fr)
        rope = gl.convert_layout(gl.join(re, im), lay).to(gl.bfloat16)
        # nope (dims < 448): per 64-dim group, scale = ue8m0 round-up of
        # max(1e-4, amax) / 448
        grp = t // 32
        # the per-warp max (one group per warp) by lane shuffles only, as warp::reduce_max
        wl: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [_NUM_WARPS, 1], [1, 0])
        a = gl.convert_layout(
            gl.reshape(gl.maximum(gl.abs(y0), gl.abs(y1)), (_NUM_WARPS, 32)), wl
        )
        am = gl.max(a, 1)[:, None] + gl.zeros_like(a)
        amax = gl.convert_layout(gl.reshape(am, (256,)), gl.SliceLayout(1, lay))
        raw = _div_448_rn(gl.maximum(amax, 1e-4)).to(gl.int32, bitcast=True)
        ue8 = ((raw >> 23) & 0xFF) + ((raw & 0x7FFFFF) != 0).to(gl.int32)
        inv = ((254 - ue8) << 23).to(gl.float32, bitcast=True)
        q8 = gl.maximum(gl.minimum(y * inv[:, None], 448.0), -448.0).to(gl.float8e4nv)
        base = CACHE + (loc // PAGE).to(gl.int64) * PAGE_STRIDE
        slot = (loc % PAGE).to(gl.int64)
        data = base + slot * _KV_DATA_BYTES
        is_nope = d < _NOPE_DIM
        gl.store((data + d).to(gl.pointer_type(gl.float8e4nv)), q8, is_nope)
        gl.store(
            (data + _NOPE_DIM + (d - _NOPE_DIM) * 2).to(gl.pointer_type(gl.bfloat16)),
            rope,
            d >= _NOPE_DIM,
        )
        gl.store(
            base + PAGE * _KV_DATA_BYTES + slot * _KV_SCALE_BYTES + grp,
            ue8.to(gl.uint8),
            (t < 224) & (t % 32 == 0),
        )


@gluon.jit
def _qkv_norm_store_kernel(
    X,
    W,
    Y,
    Q,
    S,
    KVW,
    FREQS,
    POS,
    LOC,
    CACHE,
    SX: gl.constexpr,
    M: gl.constexpr,
    K: gl.constexpr,
    EPS: gl.constexpr,
    BLOCK: gl.constexpr,
    GROUPS: gl.constexpr,
    GQ: gl.constexpr,
    KV_OFF: gl.constexpr,
    KV_EPS: gl.constexpr,
    PAGE: gl.constexpr,
    PAGE_STRIDE: gl.constexpr,
    USE_GDC: gl.constexpr,
):
    pid = gl.program_id(0)
    if USE_GDC:
        # every program lets wq_b launch now and stream its weights (module docstring)
        _gdc_launch_dependents()
    if pid < GQ:
        if pid < M:
            _q_row(X, W, Y, Q, S, pid, SX, K, EPS, BLOCK, GROUPS, USE_GDC)
        else:
            _q_pad(S, pid, M, GROUPS, USE_GDC)
    else:
        _kv_row(
            X,
            KVW,
            FREQS,
            POS,
            LOC,
            CACHE,
            pid - GQ,
            SX,
            KV_OFF,
            KV_EPS,
            PAGE,
            PAGE_STRIDE,
            USE_GDC,
        )


def qkv_norm_store_mxfp8(
    qkv_a: torch.Tensor,
    q_rank: int,
    q_weight: torch.Tensor,
    q_eps: float,
    kv_weight: torch.Tensor,
    kv_eps: float,
    freqs_real: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    *,
    pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``q_norm_quant.rmsnorm_mxfp8(qkv_a[:, :q_rank], q_weight, q_eps, pdl=pdl)`` plus
    SGLang's ``fused_k_norm_rope_flashmla(qkv_a[:, q_rank:], kv_weight, kv_eps, ...)``
    into the V4-layout window cache, in one launch, at 1-8 rows. ``freqs_real`` is
    ``[positions, 64]`` fp32 (``view_as_real`` of freqs_cis); rows with ``out_loc < 0``
    store nothing."""
    m, width = qkv_a.shape
    k = q_rank
    assert width == k + KV_DIM and 0 < m <= MAX_ROWS and k % 32 == 0
    assert qkv_a.stride(1) == 1
    assert qkv_a.dtype == q_weight.dtype == kv_weight.dtype == torch.bfloat16
    assert freqs_real.dtype == torch.float32 and freqs_real.shape[-1] == 64
    assert freqs_real.is_contiguous()
    assert positions.shape == (m,) and positions.dtype in (torch.int32, torch.int64)
    assert out_loc.shape == (m,) and out_loc.dtype == torch.int32
    assert kvcache.dtype == torch.uint8 and kvcache.stride(1) == 1
    assert kvcache.stride(0) == page_stride(page_size)
    y = torch.empty((m, k), dtype=torch.bfloat16, device=qkv_a.device)
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=qkv_a.device)
    s = torch.empty((k // 32) * 128, dtype=torch.uint8, device=qkv_a.device)
    gq = m + triton.cdiv(s.numel(), 512)
    _qkv_norm_store_kernel[(gq + m,)](
        qkv_a,
        q_weight,
        y,
        q,
        s,
        kv_weight,
        freqs_real,
        positions,
        out_loc,
        kvcache,
        SX=qkv_a.stride(0),
        M=m,
        K=k,
        EPS=q_eps,
        BLOCK=triton.next_power_of_2(k),
        GROUPS=k // 32,
        GQ=gq,
        KV_OFF=k,
        KV_EPS=kv_eps,
        PAGE=page_size,
        PAGE_STRIDE=page_stride(page_size),
        USE_GDC=pdl,
        num_warps=_WARPS,
        enable_fp_fusion=False,
        **({"launch_pdl": True} if pdl else {}),
    )
    return y, q, s


@gluon.jit
def _kv_store_kernel(
    X,
    KVW,
    FREQS,
    POS,
    LOC,
    CACHE,
    SX: gl.constexpr,
    KV_OFF: gl.constexpr,
    KV_EPS: gl.constexpr,
    PAGE: gl.constexpr,
    PAGE_STRIDE: gl.constexpr,
    USE_GDC: gl.constexpr,
):
    if USE_GDC:
        # KV_STORE_EARLY_TRIGGER: the dependents launch now (module docstring)
        _gdc_launch_dependents()
    _kv_row(
        X,
        KVW,
        FREQS,
        POS,
        LOC,
        CACHE,
        gl.program_id(0),
        SX,
        KV_OFF,
        KV_EPS,
        PAGE,
        PAGE_STRIDE,
        USE_GDC,
    )


def kv_store_fp8(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    kv_eps: float,
    freqs_real: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    *,
    pdl: bool = True,
) -> None:
    """SGLang's ``fused_k_norm_rope_flashmla(kv, kv_weight, kv_eps, ...)`` into the
    V4-layout window cache, as QKV_NORM_STORE's KV programs alone: one program per row,
    any row count. ``kv`` is ``[rows, 512]`` BF16 with unit inner stride (the KV columns
    of the fused wqkv_a output, say); ``freqs_real`` is ``[positions, 64]`` fp32; rows
    with ``out_loc < 0`` store nothing."""
    m = kv.shape[0]
    assert kv.ndim == 2 and kv.shape[1] == KV_DIM and kv.stride(1) == 1
    assert kv.dtype == kv_weight.dtype == torch.bfloat16
    assert freqs_real.dtype == torch.float32 and freqs_real.shape[-1] == 64
    assert freqs_real.is_contiguous()
    assert positions.shape == (m,) and positions.dtype in (torch.int32, torch.int64)
    assert out_loc.shape == (m,) and out_loc.dtype == torch.int32
    assert kvcache.dtype == torch.uint8 and kvcache.stride(1) == 1
    assert kvcache.stride(0) == page_stride(page_size)
    if m == 0:
        return
    _kv_store_kernel[(m,)](
        kv,
        kv_weight,
        freqs_real,
        positions,
        out_loc,
        kvcache,
        SX=kv.stride(0),
        KV_OFF=0,
        KV_EPS=kv_eps,
        PAGE=page_size,
        PAGE_STRIDE=page_stride(page_size),
        USE_GDC=pdl,
        num_warps=_WARPS,
        enable_fp_fusion=False,
        **({"launch_pdl": True} if pdl else {}),
    )
