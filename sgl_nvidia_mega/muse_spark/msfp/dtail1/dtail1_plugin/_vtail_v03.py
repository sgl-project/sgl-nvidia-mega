# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Shared vocab-parallel verify tail kernels (vendored from the AGGDEC-4 vtail v0.3 kernels): the local stage of the
verify tail that vts.py (small M) and vtl.py (large M) build on.

Every rank keeps its fp32 vocab shard [M, S]:
  1. softcap the shard into a left-padded buffer [M, off_r + S] (pad = -inf) and write per-1024-col argmax partials
     (same softcap expression as the stock kernels): _sc_pad_argmax_kernel;
  2. radix_topk(64) on the padded shard (the same flashinfer kernel as stock), done by the caller;
  3. pack (value bits, global col) + the local argmax into int64 [M, K+1]: _pack_kernel; the caller all-gathers it
     and merges it (vts.py / vtl.py).
The argmax matches sglang's sampling argmax (strict `>` scan: NaN never wins, ties and +-0 take the lowest index,
all -inf/NaN -> 0). filtered_topk_min_rows gives the row count from which flashinfer's deterministic fp32 top-k runs
FilteredTopK (the large-M path).
"""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice

K_LOCAL = 64
BLOCK = 1024  # softcap / argmax partial block (columns)


@triton.jit
def _sc_pad_argmax_kernel(
    x_ptr,
    x_stride,
    out_ptr,
    out_stride,
    out_off,
    pv_ptr,
    pi_ptr,
    ncols,
    NB,
    softcapping_value,
    BLOCK_SIZE: tl.constexpr,
    APPLY_SOFTCAP: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    pid = tl.program_id(0)
    cols = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ncols
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask).to(tl.float32)
    if APPLY_SOFTCAP:
        # identical to sglang softcap_inplace_logits_kernel / _gathered_softcap_logits_kernel
        x = x / softcapping_value
        x = libdevice.tanh(x)
        x = x * softcapping_value
    tl.store(out_ptr + row * out_stride + out_off + cols, x, mask=mask)
    xm = tl.where(mask & (x == x), x, -float("inf"))
    top = tl.max(xm, axis=0)
    idx = tl.min(tl.where(xm == top, cols.to(tl.int32), 2147483647), axis=0)
    tl.store(pv_ptr + row * NB + pid, top)
    tl.store(pi_ptr + row * NB + pid, idx)


@triton.jit
def _ord_key(bits):
    # bits: int64 holding a uint32 fp32 bit pattern -> uint32 ordered key (flashinfer / sglang to_ordered), as int64
    neg = (bits >> 31) & 1
    return tl.where(neg == 1, (~bits) & 0xFFFFFFFF, bits | 0x80000000)


@triton.jit
def _pack_kernel(
    tv_ptr,
    ti_ptr,
    pv_ptr,
    pi_ptr,
    pay_ptr,
    flag_ptr,
    off,
    base,
    NB,
    K: tl.constexpr,
    NBP: tl.constexpr,
    PAYW: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, K)
    v = tl.load(tv_ptr + row * K + j)
    li = tl.load(ti_ptr + row * K + j)
    g = li - off + base
    bits = v.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    tl.store(pay_ptr + row * PAYW + j, (bits << 32) | (g & 0xFFFFFFFF))
    bad = tl.sum((li < off).to(tl.int32), axis=0)
    b = tl.arange(0, NBP)
    bm = b < NB
    pv = tl.load(pv_ptr + row * NB + b, mask=bm, other=-float("inf"))
    pi = tl.load(pi_ptr + row * NB + b, mask=bm, other=2147483647)
    top = tl.max(pv, axis=0)
    ai = tl.min(tl.where(pv == top, pi, 2147483647), axis=0).to(tl.int64) + base
    tb = top.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    tb = tl.where(
        (tb & 0x7FFFFFFF) == 0, 0, tb
    )  # -0 and +0 key as +0 (they tie under `>`)
    akey = (_ord_key(tb) - 2147483648) * 4294967296 + (4294967295 - ai)
    tl.store(pay_ptr + row * PAYW + K, akey)
    if bad > 0:
        tl.atomic_add(flag_ptr, bad)


def filtered_topk_min_rows(V):
    """flashinfer ShouldUseFilteredTopK, fp32 + deterministic, max_len > 16384 (FLASHINFER_TOPK_ALGO unset)."""
    if V <= 16384:
        return 1
    return min(64, max(16, V // 4096))
