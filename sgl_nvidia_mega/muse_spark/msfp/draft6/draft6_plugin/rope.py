# SPDX-License-Identifier: Apache-2.0
"""DRAFT-6 rung 1c-b: SGLang 1119's table QK RMSNorm + neox RoPE Triton kernel
(sglang/kernels/ops/attention/table_qk_norm_rope.py, the match_cuda=False / kv_out=None / 1-D positions path the DFlash
drafter takes), copied verbatim, plus PDL:
  launched with launch_pdl=True; tl.extra.cuda.gdc_wait() at entry (its qkv input is the preceding GEMM's output), then
  tl.extra.cuda.gdc_launch_dependents() so the next kernel (draft5's fused attention, PDL-launched: cluster setup and,
  with preKV, the cached K / V tile loads run before its griddepcontrol.wait, which still waits for this grid to complete
  and flush) starts while this one runs.
Same arithmetic and the same expression forms as stock (the kernel comment's codegen caveat is kept), so the result is
expected bitwise stock (Q1): checked by the lab chain (chk vs A) and d6_attv_test before use."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/models/dflash.py": ("DFlashAttention",),
}


@triton.jit
def _d6_table_qk_norm_rope_kernel(
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    pos_ptr,
    row_stride,
    q_size,
    NHQ: tl.constexpr,
    NH: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    BF16_TABLE: tl.constexpr,
    HEADS_PER_PROGRAM: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * HEADS_PER_PROGRAM + tl.arange(0, HEADS_PER_PROGRAM)

    HALF: tl.constexpr = D // 2
    half_ar = tl.arange(0, HALF)[None, :]
    d_ar = tl.arange(0, D)[None, :]
    pos = tl.load(pos_ptr + t).to(tl.int64)
    cos = tl.load(cos_sin_ptr + pos * D + half_ar)
    sin = tl.load(cos_sin_ptr + pos * D + HALF + half_ar)

    is_q = (heads < NHQ)[:, None]
    # Equal to heads * D, but that form changes Triton's codegen and breaks bit-exactness.
    col0 = tl.where(heads < NHQ, heads * D, q_size + (heads - NHQ) * D).to(tl.int64)
    row = (qkv_ptr + t * row_stride + col0)[:, None]
    mask = (heads < NH)[:, None]

    x = tl.load(row + d_ar, mask=mask, other=0).to(tl.float32)
    ms = tl.sum(x * x, 1) / D
    inv = (1.0 / tl.sqrt(ms + EPS))[:, None]
    w1 = tl.where(
        is_q, tl.load(q_weight_ptr + half_ar), tl.load(k_weight_ptr + half_ar)
    ).to(tl.float32)
    w2 = tl.where(
        is_q,
        tl.load(q_weight_ptr + HALF + half_ar),
        tl.load(k_weight_ptr + HALF + half_ar),
    ).to(tl.float32)
    x1 = tl.load(row + half_ar, mask=mask, other=0).to(tl.float32) * inv * w1
    x2 = tl.load(row + HALF + half_ar, mask=mask, other=0).to(tl.float32) * inv * w2
    x1 = x1.to(tl.bfloat16)
    x2 = x2.to(tl.bfloat16)
    if not BF16_TABLE:
        x1 = x1.to(tl.float32)
        x2 = x2.to(tl.float32)
        cos = cos.to(tl.float32)
        sin = sin.to(tl.float32)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    tl.store(row + half_ar, o1.to(tl.bfloat16), mask=mask)
    tl.store(row + HALF + half_ar, o2.to(tl.bfloat16), mask=mask)


def eligible(
    qkv,
    positions,
    q_weight,
    k_weight,
    cos_sin_cache,
    match_cuda=False,
    axis_map=None,
    kv_out=None,
):
    """None if this call is the drafter's stock path (match_cuda False, no kv_out, 1-D positions, bf16 qkv with unit
    column stride, contiguous weights and table), else the reason it is not."""
    if match_cuda or axis_map is not None or kv_out is not None:
        return "mode"
    if (
        qkv.dtype != torch.bfloat16
        or qkv.ndim != 2
        or qkv.stride(1) != 1
        or not qkv.is_cuda
    ):
        return "qkv"
    if positions.ndim != 1 or positions.stride(0) != 1:
        return "positions"
    if not (
        q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and cos_sin_cache.is_contiguous()
    ):
        return "contig"
    return None


def table_qk_norm_rope_pdl(
    qkv,
    positions,
    q_weight,
    k_weight,
    cos_sin_cache,
    num_q_heads,
    num_k_heads,
    head_dim,
    eps,
    use_gdc=True,
):
    """In place, as stock table_qk_norm_rope_ (match_cuda=False): grid (T, heads), one head per program, 4 warps."""
    T = qkv.shape[0]
    if T == 0:
        return
    num_heads = num_q_heads + num_k_heads
    kw = {"launch_pdl": True} if use_gdc else {}
    _d6_table_qk_norm_rope_kernel[(T, num_heads)](
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        qkv.stride(0),
        num_q_heads * head_dim,
        NHQ=num_q_heads,
        NH=num_heads,
        D=head_dim,
        EPS=eps,
        BF16_TABLE=cos_sin_cache.dtype == torch.bfloat16,
        HEADS_PER_PROGRAM=1,
        USE_GDC=bool(use_gdc),
        num_warps=4,
        **kw,
    )


def preload(model):
    """JIT-compile the PDL copy at draft load for every drafter attention shape (constexprs NHQ / NH / D / EPS /
    BF16_TABLE), on a 1-token scratch qkv (the module's weights and rotary table are only read), so no Triton compile
    lands in graph capture. Returns the shapes compiled."""
    from sglang.srt.models.dflash import DFlashAttention

    done = set()
    for _, mod in model.named_modules():
        if not (
            isinstance(mod, DFlashAttention)
            and getattr(mod, "use_table_qk_norm_rope", False)
        ):
            continue
        cs = mod.rotary_emb.cos_sin_cache
        key = (
            int(mod.num_heads),
            int(mod.num_kv_heads),
            int(mod.head_dim),
            float(mod.q_norm.variance_epsilon),
            cs.dtype,
            cs.device,
        )
        if key in done:
            continue
        nq, nk, d, eps = key[:4]
        qkv = torch.zeros(1, (nq + 2 * nk) * d, dtype=torch.bfloat16, device=cs.device)
        pos = torch.zeros(1, dtype=torch.int64, device=cs.device)
        table_qk_norm_rope_pdl(
            qkv,
            pos,
            mod.q_norm.weight,
            mod.k_norm.weight,
            cs,
            nq,
            nk,
            d,
            eps,
            use_gdc=True,
        )
        done.add(key)
    if done:
        torch.cuda.synchronize()
    return done
