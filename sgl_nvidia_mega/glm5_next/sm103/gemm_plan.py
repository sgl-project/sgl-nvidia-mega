# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Calibrated GB300 (SM103, 152 SM) small-M BF16 GEMM dispatch plan for GLM-5.3-Flash
(hidden_size=4096) across TP2, TP4, and TP8.

Covers dense and LM-head BF16 projections where SM103 CuTe DSL TGV tactics beat cuBLAS
at low token counts, and explicitly routes shapes back to cuBLAS at row counts where
cuBLAS wins (for example ``kda_o_proj`` at M >= 17 on TP4 and TP8).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

SPLITK = "splitk"
TGV = "tgv"
CUBLAS = "cublas"

# The GPU the plan was calibrated on: (compute capability, SMs).
MEASURED_DEVICE = ((10, 3), 152)
# Largest row count any range serves.
MAX_M = 64
# 8 GPCs on GB300 (SM103); a split-K cluster fits one wave within SMs - (split_k - 1) * GPCS.
GPCS = 8
SPLITK_CTA_K = 128

ROLE_DTYPES: Dict[str, str] = {
    "kda_qkvbfg": "bfloat16",
    "kda_o_proj": "bfloat16",
    "mla_q_b": "bfloat16",
    "mla_o_proj": "bfloat16",
    "indexer_wq_b": "bfloat16",
    "shared_gate_up": "bfloat16",
    "shared_down": "bfloat16",
    "eh_proj": "bfloat16",
    "lm_head": "bfloat16",
    "router": "float32",
}
ROLES = tuple(ROLE_DTYPES)


@dataclass(frozen=True)
class Range:
    """Rows [m_lo, m_hi] of a role's weight shape and the kernel serving them."""

    m_lo: int
    m_hi: int
    kernel: str  # TGV, SPLITK, or CUBLAS
    # TGV: (tactic_id,) or () for default ladder; SPLITK: (mma_m, mma_n, split_k, ab_stages).
    tactic: Tuple[int, ...] = ()


@dataclass(frozen=True)
class Entry:
    """A role's calibrated ranges at one per-rank weight shape (N, K)."""

    role: str
    shape: Tuple[int, int]
    ranges: Tuple[Range, ...]
    preferred: bool = True


def _tgv(m_lo: int, m_hi: int, tactic: Optional[int] = None) -> Range:
    return Range(
        m_lo=m_lo,
        m_hi=m_hi,
        kernel=TGV,
        tactic=(tactic,) if tactic is not None else (),
    )


def _cublas(m_lo: int, m_hi: int) -> Range:
    return Range(m_lo=m_lo, m_hi=m_hi, kernel=CUBLAS)


def _sk(m_lo: int, m_hi: int, *tactic: int) -> Range:
    return Range(m_lo=m_lo, m_hi=m_hi, kernel=SPLITK, tactic=tactic)


# GLM-5.3-Flash per-rank BF16 shapes (hidden_size=4096) calibrated on GB300 (SM103, 152 SMs).
PLAN: Tuple[Entry, ...] = (
    # TP2 KDA fused QKV + b/f/g projection (12576 x 4096)
    Entry(
        "kda_qkvbfg",
        (12576, 4096),
        (_tgv(1, 3, 11), _tgv(4, 16, 12), _tgv(17, 32, 26)),
    ),
    # TP8 KDA fused QKV + b/f/g projection (3336 x 4096)
    Entry(
        "kda_qkvbfg",
        (3336, 4096),
        (_tgv(17, 32, 21),),
    ),
    # TP2 LM head shard (77440 x 4096)
    Entry(
        "lm_head",
        (77440, 4096),
        (_tgv(1, 16, 12), _tgv(17, 32, 21)),
    ),
    # TP4 LM head shard (38720 x 4096)
    Entry(
        "lm_head",
        (38720, 4096),
        (_tgv(1, 32, 1),),
    ),
    # TP2 shared expert gate_up projection (2048 x 4096)
    Entry(
        "shared_gate_up",
        (2048, 4096),
        (_tgv(1, 16, 21),),
    ),
    # TP8 shared expert gate_up projection (512 x 4096)
    Entry(
        "shared_gate_up",
        (512, 4096),
        (_tgv(1, 32, 18),),
    ),
    # TP4 KDA o_proj and row-parallel eh_proj shard (4096 x 2048):
    # TGV tactic 21 wins for M <= 16; force cuBLAS for M >= 17.
    Entry(
        "kda_o_proj",
        (4096, 2048),
        (_tgv(1, 16, 21), _cublas(17, 64)),
    ),
    # TP8 KDA / MLA o_proj (4096 x 1024):
    # TGV tactics 2 (M <= 6) and 16 (7 <= M <= 16) beat cuBLAS; cuBLAS wins for M >= 17.
    Entry(
        "kda_o_proj",
        (4096, 1024),
        (_tgv(1, 6, 2), _tgv(7, 16, 16), _cublas(17, 64)),
    ),
    # TP8 MLA q_b projection (2048 x 1536)
    Entry(
        "mla_q_b",
        (2048, 1536),
        (_tgv(1, 16, 5), _tgv(17, 32, 18)),
    ),
    # TP2 row-parallel eh_proj shard (4096 x 4096)
    Entry(
        "eh_proj",
        (4096, 4096),
        (_tgv(1, 16),),
    ),
    # Replicated eh_proj (4096 x 8192, kept replicated on TP8)
    Entry(
        "eh_proj",
        (4096, 8192),
        (_tgv(17, 32, 21),),
    ),
    # Router logits (288 x 4096, FP32): Split-K option above tiny-router threshold.
    Entry(
        "router",
        (288, 4096),
        (_sk(17, 48, 64, 8, 4, 12),),
        preferred=False,
    ),
)

# Measured TP4 (one tray) entries for the per-rank shapes the calibrated plan lacked (GB300: cold L2
# (weights rotated over > 2.5x L2), 40 back-to-back calls per CUDA graph, PDL, median of 15 replays;
# best of TGV tactics 0..28 at M=1 and M=6). Off unless SGLANG_NVIDIA_MEGA_GEMM_PLAN_TP4_SHAPES=1.
#
# IMPORTANT: these entries are the best *TGV* tactics, which matter only off the graph path.
# Under CUDA-graph capture SGLang serves every bias-free M <= 16 BF16 linear through FlashInfer's
# autotuned cute-dsl mm_bf16, and that kernel beat every TGV tactic and cuBLAS on every shape
# (us, M=1/M=6): qkvbfg FI 8.22/8.61 vs TGV 8.85/8.93; q_b 2.72/2.84 vs 2.84/3.12; gate_up
# 2.49/2.58 vs 4.43/4.56; down 1.77/1.68 vs 1.98/2.09; o_proj 3.41/3.27 vs 3.72/3.73; MLA o_proj
# 5.22/5.61 vs 6.29/6.33; lm_head 44.25/44.46 vs 47.10/47.85, so graph-captured calls stay on
# FlashInfer. The lm_head is routed to FlashInfer by SGLANG_NVIDIA_MEGA_LM_HEAD_FI.
# Note: the plan is keyed on (N, K) only, so one entry serves every role with that shape
# (MLA q_b and the replicated indexer wq_b are both 4096 x 1536 at TP4; MLA o_proj at TP4 is
# 4096 x 4096 like the TP2 eh_proj entry above, whose default ladder picks tactic 18, the
# measured best at M=1 and within 1% at M=6). lm_head 38720 x 4096 and KDA o_proj 4096 x 2048
# keep their calibrated tactics (measured best within 0.3-2%).
TP4_SHAPES_ENV = "SGLANG_NVIDIA_MEGA_GEMM_PLAN_TP4_SHAPES"
TP4_SHAPES: Tuple[Entry, ...] = (
    # TP4 KDA fused QKV + b/f/g (6416 x 4096): M=1 tgv18 8.85 us, M=6 tgv3 8.93 us (cuBLAS 10.6/10.2).
    Entry(
        "kda_qkvbfg",
        (6416, 4096),
        (_tgv(1, 1, 18), _tgv(2, 16, 3)),
    ),
    # TP4 MLA q_b / indexer wq_b (4096 x 1536): tgv18 2.84/3.12 us (cuBLAS 6.06/5.35).
    Entry(
        "mla_q_b",
        (4096, 1536),
        (_tgv(1, 16, 18),),
    ),
    # TP4 shared expert gate_up (1024 x 4096): tgv18 4.43/4.56 us (cuBLAS 5.67/6.08).
    Entry(
        "shared_gate_up",
        (1024, 4096),
        (_tgv(1, 16, 18),),
    ),
    # TP4 shared expert down (4096 x 512): M=1 tgv0 1.98 us, M=6 tgv3 2.09 us (cuBLAS 3.10/2.99).
    Entry(
        "shared_down",
        (4096, 512),
        (_tgv(1, 1, 0), _tgv(2, 16, 3)),
    ),
)


# Measured TP2 (one worker on 2 GPUs) entries (same method).
# Off unless SGLANG_NVIDIA_MEGA_GEMM_PLAN_TP2_SHAPES=1. Same caveat as TP4: FlashInfer
# mm_bf16 beat every TGV tactic on every TP2 shape (qkvbfg 15.30/15.68 vs 16.71/16.91; MLA o_proj
# 10.28/10.42 vs 11.85/11.90; q_b 8192x1536 4.13/4.22 vs 4.60/4.93; lm_head 85.75/88.11 vs
# 88.58/90.43). TP2 kda_qkvbfg (12576 x 4096) keeps its calibrated tactics (within 0.2-1%).
TP2_SHAPES_ENV = "SGLANG_NVIDIA_MEGA_GEMM_PLAN_TP2_SHAPES"
TP2_SHAPES: Tuple[Entry, ...] = (
    # TP2 MLA q_b (8192 x 1536): tgv18 4.60/4.93 us (cuBLAS 5.75/5.73).
    Entry(
        "mla_q_b",
        (8192, 1536),
        (_tgv(1, 16, 18),),
    ),
    # Replicated indexer wq_b (4096 x 1536): tgv18 2.81/3.09 us (cuBLAS 6.03/5.28).
    Entry(
        "indexer_wq_b",
        (4096, 1536),
        (_tgv(1, 16, 18),),
    ),
    # TP2 MLA o_proj (4096 x 8192): tgv3 11.85/11.90 us (ladder tgv18 12.07/11.91, cuBLAS 13.4/13.6);
    # M 17-32 keeps the calibrated replicated-eh_proj tactic.
    Entry(
        "mla_o_proj",
        (4096, 8192),
        (_tgv(1, 16, 3), _tgv(17, 32, 21)),
    ),
    # TP2 lm_head (77440 x 4096): M=1 tgv18 88.58 us, M=6 tgv3 90.43 us (calibrated tgv12
    # 90.88/91.71); M 17-32 keeps the calibrated tactic. Superseded by SGLANG_NVIDIA_MEGA_LM_HEAD_FI.
    Entry(
        "lm_head",
        (77440, 4096),
        (_tgv(1, 1, 18), _tgv(2, 16, 3), _tgv(17, 32, 21)),
    ),
    # TP2 shared expert down (4096 x 1024): M=1 tgv18 2.40 us, M=6 tgv17 2.52 us (calibrated TP8
    # entry tgv2 2.57/2.87). M >= 17 keeps the calibrated TP8 cuBLAS range.
    Entry(
        "shared_down",
        (4096, 1024),
        (_tgv(1, 1, 18), _tgv(2, 16, 17), _cublas(17, 64)),
    ),
)


def _env_on(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes")


if _env_on(TP4_SHAPES_ENV):
    PLAN = PLAN + TP4_SHAPES
if _env_on(TP2_SHAPES_ENV):
    PLAN = PLAN + TP2_SHAPES

# Shape-indexed view for fast TGV dispatch overrides in SGLang BF16 GEMM paths.
TGV_SHAPE_INDEX: Dict[Tuple[int, int], Tuple[Range, ...]] = {
    e.shape: e.ranges for e in PLAN if e.preferred
}

# Named numerical tolerances against cuBLAS on the same GPU and inputs.
TOLERANCES: Dict[str, float] = {
    "ll.gemm.bf16.rel": 6e-4,
    "ll.gemm.router.rel": 5e-6,
}


def entry(
    role: str, shape: Tuple[int, int], plan: Tuple[Entry, ...] = PLAN
) -> Optional[Entry]:
    """Return the plan entry for ``role`` at per-rank weight ``shape``, or None."""
    target = tuple(shape)
    for e in plan:
        if e.role == role and e.shape == target:
            return e
    return None


def range_at(e: Entry, m: int) -> Optional[Range]:
    """Return the active Range in ``e`` covering row count ``m``, or None."""
    for r in e.ranges:
        if r.m_lo <= m <= min(r.m_hi, MAX_M):
            return r
    return None


def tgv_decision(m: int, n: int, k: int) -> Optional[bool]:
    """Return True (use TGV), False (force cuBLAS), or None (default dispatch)."""
    if m <= 0 or k % 8 != 0:
        return False
    ranges = TGV_SHAPE_INDEX.get((n, k))
    if ranges is None:
        return None
    for r in ranges:
        if r.m_lo <= m <= r.m_hi:
            if r.kernel == TGV:
                return True
            if r.kernel == CUBLAS:
                return False
    return None


def tgv_tactic(m: int, n: int, k: int) -> Optional[int]:
    """Return calibrated SM103 TGV tactic ID for ``(m, n, k)``, or None for default ladder."""
    ranges = TGV_SHAPE_INDEX.get((n, k))
    if ranges is None:
        return None
    for r in ranges:
        if r.m_lo <= m <= r.m_hi and r.kernel == TGV:
            return r.tactic[0] if r.tactic else None
    return None


def splitk_ctas(tactic: Tuple[int, ...], m: int, n: int) -> int:
    """CTAs of a split-K grid: mma_m tiles N, mma_n tiles M, split_k per tile."""
    mma_m, mma_n, split_k, _ = tactic
    return -(-n // mma_m) * -(-m // mma_n) * split_k


def splitk_fits_one_wave(
    tactic: Tuple[int, ...], m: int, n: int, sms: int, gpcs: int = GPCS
) -> bool:
    return splitk_ctas(tactic, m, n) <= sms - (tactic[2] - 1) * gpcs


def kernel_name(r: Range) -> str:
    if r.kernel == TGV:
        return f"{TGV}({r.tactic[0]})" if r.tactic else TGV
    if r.kernel == CUBLAS:
        return CUBLAS
    mma_m, mma_n, split_k, stages = r.tactic
    return f"{mma_m}x{mma_n}/k{split_k}/s{stages}"


def m_ranges(ms) -> str:
    """Format sorted row counts as compact ranges, e.g. (1, 2, 3, 5) -> '1-3,5'."""
    ms = sorted(ms)
    if not ms:
        return ""
    out, start, prev = [], ms[0], ms[0]
    for m in ms[1:]:
        if m != prev + 1:
            out.append((start, prev))
            start = m
        prev = m
    out.append((start, prev))
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)
