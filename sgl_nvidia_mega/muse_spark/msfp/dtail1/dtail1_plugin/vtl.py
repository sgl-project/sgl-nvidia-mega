# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""vtail-L (DTAIL-1): the vts vocab-parallel verify tail extended to LARGE M (M >= flashinfer's FilteredTopK row
threshold, 49 rows at V 202048, i.e. B7+ at block 8), where stock top-k runs FilteredTopK instead of the multi-CTA
radix path. Same local stage / exchange / sparse sampler as vts.py; only the pad offset and the merge order change.

Exactness (Q1), from AGGDEC-4 vtail v0.3 (aggdec4_plugin/vtail.py, agg_tp4_decode.md s6/s12; validated W=4 there):
  FilteredTopK (fp32, deterministic, sorted) selects the top-k under order A = (ordered key desc, i % 1024 asc,
  i // 1024 asc) and outputs it sorted by (ordered key desc, index asc). Left-padding rank r's shard by
  off_r = (r * S) % 1024 keeps (g % 1024) and shifts (g // 1024), so the local FilteredTopK ranks the shard under the
  same order A (the local call is FilteredTopK too: max_len = off_r + S > 16384 and M >= 16). The global top-k under A
  is the top-k under A of the union of the local top-64s; _merge_sort_kernel reproduces the stock output order.
  With VtsBuffers(C = V): off = ((r * S) % V) % 1024 = (r * S) % 1024 (C % S == 0 holds since V = W * S).
"""

from __future__ import annotations

import triton
import triton.language as tl

from ._vtail_v03 import K_LOCAL, _ord_key  # noqa: F401


@triton.jit
def _merge_sort_kernel(
    pay_ptr,
    M,
    out_v_ptr,
    out_i_ptr,
    out_am_ptr,
    W: tl.constexpr,
    K: tl.constexpr,
    KSEL: tl.constexpr,
    PAYW: tl.constexpr,
):
    """Global top-KSEL under order A from the W x K local candidates, in stock FilteredTopK output order (key desc,
    index asc); plus the global sampling argmax. Vendored verbatim from aggdec4_plugin/vtail.py (AGGDEC-4)."""
    row = tl.program_id(0).to(tl.int64)
    n = tl.arange(0, W * K)
    w = (n // K).to(tl.int64)
    j = n % K
    pay = tl.load(pay_ptr + (w * M + row) * PAYW + j)
    bits = (pay >> 32) & 0xFFFFFFFF
    g = pay & 0xFFFFFFFF
    od = _ord_key(bits) - 2147483648
    prio = ((g & 1023) << 8) | (g >> 10)
    key_a = od * 4294967296 + (4294967295 - prio)
    sa = tl.sort(key_a, 0, descending=True)
    thr = tl.max(tl.where(n == KSEL - 1, sa, -9223372036854775807), axis=0)
    kb = tl.where(
        key_a >= thr, od * 4294967296 + (4294967295 - g), -9223372036854775807
    )
    sb = tl.sort(kb, 0, descending=True)
    odb = sb >> 32
    gb = 4294967295 - (sb & 0xFFFFFFFF)
    ordered = odb + 2147483648
    vb = tl.where(ordered >= 2147483648, ordered ^ 0x80000000, (~ordered) & 0xFFFFFFFF)
    v = vb.to(tl.int32).to(tl.float32, bitcast=True)
    m = n < KSEL
    tl.store(out_v_ptr + row * KSEL + n, v, mask=m)
    tl.store(out_i_ptr + row * KSEL + n, gb, mask=m)
    a = tl.arange(0, W).to(tl.int64)
    ak = tl.load(pay_ptr + (a * M + row) * PAYW + K)
    best = tl.max(ak, axis=0)
    ab = (best >> 32) + 2147483648
    gbest = 4294967295 - (best & 0xFFFFFFFF)
    gbest = tl.where(ab == 0x007FFFFF, 0, gbest)
    tl.store(out_am_ptr + row, gbest)


def merge_stage_L(gathered, M, world, ksel, out, num_warps=4):
    out_v, out_i, out_am = out
    _merge_sort_kernel[(M,)](
        gathered,
        M,
        out_v,
        out_i,
        out_am,
        W=world,
        K=K_LOCAL,
        KSEL=ksel,
        PAYW=K_LOCAL + 1,
        num_warps=num_warps,
    )
    return out_v, out_i, out_am
