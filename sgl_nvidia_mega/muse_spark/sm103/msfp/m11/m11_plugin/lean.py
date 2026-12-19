# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""MEGA-11 lean.py: GEMM-1 g1 (cluster/gemm1/g1_splitk.py, md5 31091f54) + lever d knobs: per-phase timer stamps
(stamp=True: %globaltimer + %clock64 per CTA into an Int64 buffer) and need-sized dynamic SMEM (lean_smem=True,
so CTAs can co-reside with the PDL predecessor / successor). Kernel math unchanged (bitwise == g1).

GEMM-1 (msfp): Blackwell small/medium-M BF16 GEMM with an in-kernel cluster split-K
*reduce-scatter*. Derived from FlashInfer 0.7.4 dense_bf16_gemm_sm100_splitk.py (Apache-2.0).

Changes vs upstream: public M up to 256 (kernel-N tiles 8..256), cluster split-K up to 8, and the
DSMEM reduction is a reduce-scatter: the CTA's output tile is cut into split_k column chunks
(token ranges); rank j owns chunk j, every rank pushes its partials for the other chunks to their
owners with st.async, and each owner sums, casts and stores its own chunk. The mailbox is
(split_k-1)/split_k of one FP32 tile instead of (split_k-1) whole tiles, and the reduction traffic is
spread over all ranks instead of funnelling into rank 0.

Each cluster rank accumulates an exact K slice in FP32. The public
``A[M, K] @ B[K, N]`` problem is swapped internally, so tile dimensions below
use kernel coordinates: kernel-M carries public N and kernel-N carries public M.
"""

from __future__ import annotations

import dataclasses
import functools

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch as _torch
from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

#: Per-CTA SMEM capacity reported by CuTeDSL on SM100/SM103.
_SMEM_CAPACITY_BYTES = utils.get_smem_capacity_in_bytes("sm_100")

#: K extent of one CTA tile.
_CTA_K = 128

#: Kernel-M tiles; 64 increases CTA count for low-M decode shapes.
_SUPPORTED_MMA_M = (64, 128)

#: Kernel-N carries public M, which is limited to 32.
_SUPPORTED_MMA_N = (8, 16, 32, 48, 64, 96, 128, 144, 160, 192, 256)

#: Physical cluster-K sizes; split 1 compiles out the DSMEM path.
_SUPPORTED_SPLIT_K = (1, 2, 4, 8)

#: Largest public M this low-M policy serves.
_MAX_M = 4096

#: Bytes per FP32 partial exchanged through DSMEM.
_FP32_BYTES = 4

#: DSMEM mailbox base alignment, in bytes.
_MAILBOX_ALIGN_BYTES = 128

#: Size and alignment of one mbarrier, in bytes.
_MBARRIER_BYTES = 8

#: Size and alignment of the TMEM base pointer slot.
_TMEM_POINTER_BYTES = 4

#: Bytes per BF16/FP16 element.
_AB_ELEMENT_BYTES = 2

#: Bytes per FP32 operand element that the MMA reads as TF32 (``tf32=True``).
_TF32_ELEMENT_BYTES = 4

#: Alignment of the A/B shared-memory buffers.
_AB_BUFFER_ALIGN_BYTES = 1024

#: A/B pipeline stage bounds. One stage is useful only for a single K tile.
_MIN_AB_STAGES = 1
_DEFAULT_MIN_AB_STAGES = 2
_MAX_AB_STAGES = 18


@dataclasses.dataclass(frozen=True)
class SplitKTactic:
    """One specialization; mma_m carries public N and mma_n carries public M."""

    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int
    #: GEMM-1: L2 bulk-prefetch distance (k-tiles) for the weight (A) stream; 0 = off.
    pf: int = 0
    #: GEMM-1: A (weight) K = kwrap * B (activation) K; B k-tiles wrap (K-stacked split-bf16 router).
    kwrap: int = 1
    #: MEGA-11: independent TMEM accumulators (k-blocks round-robin), summed in the epilogue. Breaks the
    #: same-accumulator MMA dependency chain at small N (Q2: fp32 accumulation order only).
    nacc: int = 1
    #: MEGA-11 d2: row-owner reduce-scatter epilogue. Rank j owns kernel rows [j*R, (j+1)*R) (R = mma_m / split_k)
    #: of the tile; every rank pushes each FP32 partial to its row's owner (st.async, scalar), owners sum the
    #: split_k slots in fixed order s = 0..split_k-1 and store. Lifts the column-chunk limit mma_n / split_k >= 8.
    ro: int = 0


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _smem_bytes(
    tactic: SplitKTactic,
    ab_stages: int,
    ab_element_bytes: int = _AB_ELEMENT_BYTES,
) -> int:
    """Mirror the device allocator's shared-memory layout."""
    cursor = (
        _align_up(
            tactic.mma_m * _CTA_K * ab_element_bytes * ab_stages,
            _AB_BUFFER_ALIGN_BYTES,
        )
        + tactic.mma_n * _CTA_K * ab_element_bytes * ab_stages
    )

    cursor = _align_up(cursor, _MBARRIER_BYTES)
    cursor += 2 * ab_stages * _MBARRIER_BYTES
    cursor += 3 * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES)
    cursor += _TMEM_POINTER_BYTES

    if tactic.split_k == 1:
        return cursor

    return (
        _align_up(
            _align_up(cursor, _MAILBOX_ALIGN_BYTES)
            + tactic.mma_m * tactic.mma_n * _FP32_BYTES,
            _MBARRIER_BYTES,
        )
        + _MBARRIER_BYTES
    )


def _epi_plan(tactic: SplitKTactic) -> tuple[int, int, int]:
    """(num_chunks, epi_n, values/thread/chunk) of the GEMM-1 chunked reduce-scatter epilogue."""
    s = tactic.split_k
    if getattr(tactic, "ro", 0):
        if tactic.mma_m % s:
            raise ValueError(
                f"row-owner epilogue: mma_m={tactic.mma_m} not divisible by split_k={s}"
            )
        nc = 1
        while (
            tactic.mma_m * (tactic.mma_n // nc)
        ) // 128 > 64 and tactic.mma_n // nc > 8:
            nc *= 2
        epi_n = tactic.mma_n // nc
        ve = tactic.mma_m * epi_n // 128
        if epi_n < 8 or ve < 4 or ve % 4:
            raise ValueError(f"epilogue chunk {tactic.mma_m}x{epi_n} unsupported")
        return nc, epi_n, ve
    if tactic.mma_n % s:
        raise ValueError(f"mma_n={tactic.mma_n} not divisible by split_k={s}")
    nc = s
    while (tactic.mma_m * (tactic.mma_n // nc)) // 128 > 64 and tactic.mma_n // nc > 8:
        nc *= 2
    epi_n = tactic.mma_n // nc
    ve = tactic.mma_m * epi_n // 128
    if epi_n < 8 or ve < 4 or ve % 4:
        raise ValueError(f"epilogue chunk {tactic.mma_m}x{epi_n} unsupported")
    return nc, epi_n, ve


def _max_ab_stages_for(
    tactic: SplitKTactic,
    smem_capacity: int,
    ab_element_bytes: int = _AB_ELEMENT_BYTES,
) -> int:
    return next(
        (
            stages
            for stages in range(_MAX_AB_STAGES, -1, -1)
            if _smem_bytes(tactic, stages, ab_element_bytes) <= smem_capacity
        ),
        0,
    )


def validate_tactic(
    tactic: SplitKTactic,
    m: int,
    n: int,
    k: int,
    *,
    smem_capacity: int = _SMEM_CAPACITY_BYTES,
    ab_element_bytes: int = _AB_ELEMENT_BYTES,
) -> None:
    """Reject a tactic that cannot serve ``(m, n, k)``."""
    if tactic.mma_m not in _SUPPORTED_MMA_M:
        raise ValueError(f"unsupported mma_m={tactic.mma_m}")
    if tactic.mma_n not in _SUPPORTED_MMA_N:
        raise ValueError(f"unsupported mma_n={tactic.mma_n}")
    if tactic.split_k not in _SUPPORTED_SPLIT_K:
        raise ValueError(f"unsupported split_k={tactic.split_k}")
    if not _MIN_AB_STAGES <= tactic.ab_stages <= _MAX_AB_STAGES:
        raise ValueError(
            f"ab_stages must be in [{_MIN_AB_STAGES}, {_MAX_AB_STAGES}], "
            f"got {tactic.ab_stages}"
        )
    _epi_plan(tactic)
    if not 1 <= m <= _MAX_M:
        raise ValueError(f"this low-M policy requires 1 <= M <= {_MAX_M}, got {m}")
    if n <= 0:
        raise ValueError(f"N must be positive, got {n}")
    if k <= 0 or k % _CTA_K or (k // _CTA_K) % tactic.split_k:
        raise ValueError(
            f"K={k} with CTA_K={_CTA_K} does not divide evenly across "
            f"split_k={tactic.split_k}"
        )
    smem_bytes = _smem_bytes(tactic, tactic.ab_stages, ab_element_bytes)
    if smem_bytes > smem_capacity:
        raise ValueError(
            f"tactic {tactic} needs {smem_bytes} B of shared memory but only "
            f"{smem_capacity} B are available; max ab_stages is "
            f"{_max_ab_stages_for(tactic, smem_capacity, ab_element_bytes)}"
        )


def autotune_tactics(
    m: int,
    n: int,
    k: int,
    *,
    smem_capacity: int = _SMEM_CAPACITY_BYTES,
) -> list[SplitKTactic]:
    """Return valid tactics in the shape-specific stage window."""
    device = _torch.cuda.current_device()
    split_ks: tuple[int, ...] = _SUPPORTED_SPLIT_K
    tactics: list[SplitKTactic] = []
    for mma_m in _SUPPORTED_MMA_M:
        for mma_n in _SUPPORTED_MMA_N:
            for split_k in split_ks:
                min_stages = _MIN_AB_STAGES if k == _CTA_K else _DEFAULT_MIN_AB_STAGES
                base = SplitKTactic(mma_m, mma_n, split_k, min_stages)
                try:
                    validate_tactic(base, m, n, k, smem_capacity=smem_capacity)
                except ValueError:
                    continue
                max_stages = _max_ab_stages_for(base, smem_capacity)
                # Short K favors shallow pipelines; for long K the in-flight
                # floor in _keep_autotune_tactic prunes the shallow stages.
                if k <= 4 * _CTA_K:
                    max_stages = min(max_stages, 6)
                # Retain a non-wrapping power-of-two ring for cheap stage indexing.
                stage_limit = 1 << (k // _CTA_K // split_k).bit_length()
                tactics.extend(
                    dataclasses.replace(base, ab_stages=ab_stages)
                    for ab_stages in range(
                        min(min_stages, stage_limit),
                        min(max_stages, stage_limit) + 1,
                    )
                )
    if not tactics:
        return tactics
    default = default_tactic(m, n, k)
    sm_count = _torch.cuda.get_device_properties(device).multi_processor_count
    return [
        t
        for t in tactics
        if t == default
        or _keep_autotune_tactic(t, default, tactics, m, n, k, device, sm_count)
    ]


@functools.cache
def _max_active_clusters(device_index: int, split_k: int) -> int:
    # HardwareInfo reads attributes of device_id (default 0) and loads its probe
    # kernel in the current context, so both must name the same device.
    with _torch.cuda.device(device_index):
        return utils.HardwareInfo(device_id=device_index).get_max_active_clusters(
            split_k
        )


# Weight bytes the ring should keep in flight per CTA (9 stages of a 64-row
# tile): with M <= 32 the weight stream is what the pipeline has to cover.
_WEIGHT_BYTES_IN_FLIGHT = 9 * 64 * _CTA_K * 2


def _keep_autotune_tactic(t, default, tactics, m, n, k, device, sm_count) -> bool:
    """Keep the tactics that can beat the default; see the rules below.

    The rules are the same on every GPU; SM count and cluster capacity are
    queried from the device.  Winners fill one co-resident wave (clusters must
    fit their GPC) and keep at least ~144 KB of weights in flight; GPUs with
    more bandwidth per SM want deeper rings, so every stage from that target up
    is kept.  A cold-L2 CUPTI sweep of every tactic (B200 and B300, M=1..32,
    N=128..8192, K=768..40960) kept the best tactic within 2.1% with only the
    target stage per config; the deeper stages only add tactics.
    """

    def tiles(x):
        return (m + x.mma_n - 1) // x.mma_n

    def grid(x):
        return (n + x.mma_m - 1) // x.mma_m * tiles(x) * x.split_k

    def fits(x):
        capacity = (
            sm_count if x.split_k == 1 else _max_active_clusters(device, x.split_k)
        )
        return grid(x) // x.split_k <= capacity

    def unpadded(x):
        # A narrower mma_n covering M with as many token tiles is pure padding.
        return not any(
            w < x.mma_n and (m + w - 1) // w == tiles(x) for w in _SUPPORTED_MMA_N
        )

    if not unpadded(t):
        return False
    cands = [x for x in tactics if unpadded(x)]
    # mma_m=128 halves the CTAs; it only won on long, wide shapes where the
    # 64-row tile at the same (mma_n, split_k) cannot fit one wave.
    if t.mma_m == 128 and (
        n < 2048
        or k < 2048
        or any(
            x.mma_m == 64 and (x.mma_n, x.split_k) == (t.mma_n, t.split_k) and fits(x)
            for x in cands
        )
    ):
        return False

    def fullest(mma_n):
        return max((grid(x) for x in cands if x.mma_n == mma_n and fits(x)), default=0)

    # A coarser mma_n saves a weight pass but halves the CTAs; keep it only
    # when its fullest one-wave grid still occupies >= 40% of the SMs.
    if t.mma_n > min(x.mma_n for x in cands) and fullest(t.mma_n) < 0.4 * sm_count:
        return False
    # Grid fill per mma_n: one-wave grids within 0.75x of the fullest; split 1
    # (no DSMEM reduction) down to 0.5x, and any split when the fullest grid
    # leaves each CTA <= 2 K blocks.  Without a one-wave grid keep the smallest.
    same_n = [x for x in cands if x.mma_n == t.mma_n]
    fitting = [x for x in same_n if fits(x)]
    if not fitting:
        if grid(t) != min(grid(x) for x in same_n):
            return False
    else:
        best = max(grid(x) for x in fitting)
        split = min(x.split_k for x in fitting if grid(x) == best)
        alpha = 0.5 if k // _CTA_K // split <= 2 else 0.75
        if not fits(t) or not (
            grid(t) >= alpha * best or (t.split_k == 1 and 2 * grid(t) >= best)
        ):
            return False
    # ab_stages: the shallowest window stage reaching the in-flight target and
    # every deeper one, else the deepest stage the window allows.
    window = sorted(
        x.ab_stages
        for x in tactics
        if x.mma_m == t.mma_m and (x.mma_n, x.split_k) == (t.mma_n, t.split_k)
    )
    deep = [s for s in window if t.mma_m * _CTA_K * 2 * s >= _WEIGHT_BYTES_IN_FLIGHT]
    return t.ab_stages >= (deep[0] if deep else window[-1])


def default_tactic(m: int, n: int, k: int) -> SplitKTactic:
    """Choose the default occupancy-oriented tactic."""
    if n <= 512:
        mma_m = 64
        mma_n = 16 if n == 512 and m > 24 else 8
        requested_split = 4
    else:
        mma_n = 8 if m <= 8 else 16 if m <= 16 else 32
        if n <= 3072:
            mma_m = 128 if m <= 16 else 64
            requested_split = 4 if m <= 16 else 2
        elif n < 8192:
            mma_m = 64
            requested_split = 2
        else:
            mma_m = 128 if k <= 1024 and m <= 24 else 64
            requested_split = 1

    if k <= 4 * _CTA_K:
        requested_split = 1
    split_k = next(
        split_k
        for split_k in reversed(_SUPPORTED_SPLIT_K)
        if split_k <= requested_split and (k // _CTA_K) % split_k == 0
    )
    tactic = SplitKTactic(mma_m, mma_n, split_k, _MIN_AB_STAGES)
    max_stages = _max_ab_stages_for(tactic, _SMEM_CAPACITY_BYTES)
    tactic = dataclasses.replace(
        tactic,
        ab_stages=(
            _MIN_AB_STAGES
            if k == _CTA_K
            else _DEFAULT_MIN_AB_STAGES
            if k <= 2 * _CTA_K and m > 8
            else min(max_stages, 6)
            if k <= 4 * _CTA_K
            else max_stages
        ),
    )
    validate_tactic(tactic, m, n, k)
    return tactic


__all__ = [
    "SplitKTactic",
    "autotune_tactics",
    "default_tactic",
    "prepare_splitk_dense",
    "run_splitk_dense",
]


@dsl_user_op
def _map_shared_rank(
    smem_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """Map an SMEM pointer into a peer CTA's address space."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                smem_ptr.toint(loc=loc, ip=ip).ir_value(),
                peer_cta_rank_in_cluster.ir_value(),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _store_shared_remote_v4(
    value0,
    value1,
    value2,
    value3,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Publish four FP32 partials into a peer's SMEM, crediting 16 bytes."""
    llvm.inline_asm(
        None,
        [
            _map_shared_rank(
                smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
            ).ir_value(),
            value0.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value1.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value2.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value3.bitcast(Int32).ir_value(loc=loc, ip=ip),
            _map_shared_rank(
                mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
            ).ir_value(),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _store_shared_remote_f32(
    value0,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """MEGA-11: publish one FP32 partial into a peer's SMEM, crediting 4 bytes."""
    llvm.inline_asm(
        None,
        [
            _map_shared_rank(
                smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
            ).ir_value(),
            value0.bitcast(Int32).ir_value(loc=loc, ip=ip),
            _map_shared_rank(
                mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
            ).ir_value(),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [$0], $1, [$2];",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _mbarrier_wait_acquire_cluster(
    mbar_ptr: cute.Pointer,
    phase: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """``cute.arch.mbarrier_wait`` with ``.acquire.cluster`` semantics.

    The peers' ``st.async`` complete-tx operations release at cluster scope; the
    default ``.acquire.cta`` wait does not synchronize with other CTAs' threads.
    """
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint(loc=loc, ip=ip).ir_value(),
            phase.ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "P1, [$0], $1, 10000000;\n\t"
        "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tcgen05_fence(*, before: bool, loc=None, ip=None) -> None:
    """``tcgen05.fence::{before,after}_thread_sync`` around an mbarrier hand-off of
    tcgen05 work (PTX ISA canonical tcgen05 synchronization patterns)."""
    llvm.inline_asm(
        None,
        [],
        f"tcgen05.fence::{'before' if before else 'after'}_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prefetch_l2_line(addr, *, loc=None, ip=None) -> None:
    """GEMM-1: ``prefetch.global.L2`` of one 128-B line (LSU path; a hint, no SMEM, does not queue on the TMA unit).
    Used to run the weight stream ahead of the TMA ring. (A 256-B ``cp.async.bulk.prefetch`` per row starved the TMA
    unit: 4x slower, measured.)"""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _gtimer(*, loc=None, ip=None):
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _clk64(*, loc=None, ip=None):
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %clock64;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


#: Stamp slots per CTA (globaltimer in [0, NSLOT), clock64 in [NSLOT, 2 NSLOT)).
NSLOT = 16
#: slot ids
(
    S_ENTRY,
    S_CLW,
    S_BWAIT,
    S_MMA0,
    S_MMAL,
    S_EPI,
    S_RED,
    S_STORE,
    S_AISS,
    S_MMAC,
    S_BISS,
) = range(11)


#: Rank that gathers partials and stores the output.
OWNER_RANK = 0


class SplitKDenseGemmKernel:
    """Standalone BF16/FP16 GEMM with a cluster-local split-K reduction."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        use_pdl: bool,
        has_bias: bool,
        stamp: bool = False,
        smem_bytes: int | None = None,
    ) -> None:
        self.stamp = stamp
        # Dynamic SMEM requested at launch: the per-CTA capacity unless given.
        self.smem_bytes = smem_bytes if smem_bytes is not None else _SMEM_CAPACITY_BYTES
        self.acc_dtype = cutlass.Float32
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.num_ab_stage = tactic.ab_stages
        self.split_k = tactic.split_k
        self.pf = tactic.pf
        self.kwrap = tactic.kwrap
        self.nacc = tactic.nacc
        assert 8 % tactic.nacc == 0 and tactic.nacc * tactic.mma_n <= 512, tactic
        self.tmem_cols = 256 if tactic.nacc * tactic.mma_n <= 256 else 512
        self.use_pdl = use_pdl
        self.has_bias = has_bias

        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.cluster_shape = (1, tactic.split_k, 1)

        if has_bias:
            raise ValueError("GEMM-1 split-K variant has no bias path")
        self.num_chunks, self.epi_n, self.ve = _epi_plan(tactic)
        self.ro = int(getattr(tactic, "ro", 0))
        if self.ro:
            # mailbox [S][R][mma_n] FP32 (R = rows per owner); slot s holds rank s's partials of my rows
            self.rpo = tactic.mma_m // tactic.split_k
            self.chunks_per_rank = 1
            self.slot_elements = self.rpo * tactic.mma_n
        else:
            self.rpo = 0
            chunks_per_rank = self.num_chunks // tactic.split_k
            self.chunks_per_rank = chunks_per_rank
            self.slot_elements = chunks_per_rank * self.epilog_threads * self.ve
        self.mailbox_elements = tactic.split_k * self.slot_elements
        self.chunked_red = (
            tactic.split_k > 1 and not self.ro
        )  # the GEMM-1 column-chunk reduce
        self.nc_phase2 = 0 if self.ro else self.num_chunks
        self.expected_transaction_bytes = (
            (tactic.split_k - 1) * self.slot_elements * _FP32_BYTES
        )

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        bias: cute.Tensor,
        st: cute.Tensor,
        stream: _cuda.CUstream,
    ):
        # Grid-y packs output-N tile and cluster rank.
        self.kernel(a, b, c, bias, st).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        mA: cute.Tensor,  # (Gemm_M, Gemm_K, Gemm_L), K-major
        mB: cute.Tensor,  # (Gemm_N, Gemm_K, Gemm_L), K-major
        mC: cute.Tensor,  # (Gemm_M, Gemm_N, Gemm_L), M-major
        mBias: cute.Tensor,  # Broadcast bias; dead when has_bias=False
        mSt: cute.Tensor,  # Int64 stamps [grid * 2 * NSLOT]; dead when stamp=False
    ):
        """Allocate storage and dispatch the specialized warps."""
        stages = self.num_ab_stage

        ab_dtype = mA.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(mA).mma_major_mode(),
            utils.LayoutEnum.from_tensor(mB).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        gdim = cute.arch.grid_dim()
        sbase = ((block_idx[2] * gdim[1] + block_idx[1]) * gdim[0] + bidx) * (2 * NSLOT)
        if cutlass.const_expr(self.stamp):
            if cute.arch.thread_idx()[0] == 0:
                mSt[sbase + S_ENTRY] = _gtimer()
                mSt[sbase + NSLOT + S_ENTRY] = _clk64()

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_a(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )

        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=self.nacc
        )
        c_tiler_mn = (self.cta_m, self.cta_n)

        bar_full = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_TMEM_POINTER_BYTES,
        ).iterator

        if cutlass.const_expr(self.split_k > 1):
            mailbox = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(self.mailbox_elements),
                alignment=_MAILBOX_ALIGN_BYTES,
            )
            bar_reduce = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
        else:
            # Dummy operands for the compile-time-elided reduction.
            mailbox = sA
            bar_reduce = bar_mma_epilog

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)

                if cutlass.const_expr(self.split_k > 1):
                    # Owner arrival plus peer transaction-byte credits.
                    cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            # Publish peer barriers before cross-CTA stores.
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        # Host validation guarantees an equal, tail-free K partition.
        k_tile_count = cute.size(mA, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()
        if cutlass.const_expr(self.stamp):
            if cute.arch.thread_idx()[0] == 0:
                mSt[sbase + S_CLW] = _gtimer()
                mSt[sbase + NSLOT + S_CLW] = _clk64()

        # Warp 3 is idle; warps 4-7 run the epilogue.
        if warp_idx == 0:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mA, (self.cta_m, self.cta_k), (bidx, None, l_idx)),
                sA,
                cute_ext.get_cta_v_map_ab(mA, mnk_tiler, tiled_mma, "A"),
                k_tile_start,
                k_tile_count,
                True,
                cutlass.Int64(cute.size(mA, mode=[1])) * 2,
                cute.size(mA, mode=[0]) - bidx * self.cta_m,
                mSt,
                sbase,
            )
        elif warp_idx == 1:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start,
                k_tile_count,
                False,
                cutlass.Int64(0),
                cute.size(mB, mode=[1]) // self.cta_k,
                mSt,
                sbase,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
                mSt,
                sbase,
            )
        elif warp_idx >= 4:
            self.epilog_warp(
                bar_tma_epilog,
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mBias, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                split_rank,
                mSt,
                sbase,
                cute.size(mC, mode=[0]) - bidx * self.cta_m,
                cute.size(mC, mode=[1]) - n_idx * self.cta_n,
            )

    @cute.experimental.jit
    def dma_warp(
        self,
        bar_full,
        bar_empty,
        bar_tma_epilog,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        is_a: cutlass.Constexpr,
        row_bytes: cutlass.Int64,
        rows_valid: cutlass.Int32,
        mSt: cute.Tensor,
        sbase: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a and self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.stamp and not is_a):
            if cute.arch.lane_idx() == 0:
                mSt[sbase + S_BWAIT] = _gtimer()
                mSt[sbase + NSLOT + S_BWAIT] = _clk64()

        if cutlass.const_expr(is_a and self.pf > 0):
            # Weight-stream L2 prefetch prologue (independent of the previous kernel,
            # so under PDL it also runs ahead of griddepcontrol.wait).
            lane = cute.arch.lane_idx()
            for kt0 in cutlass.range(self.pf, unroll=1):
                if kt0 < k_tile_count:
                    self._pf_tile(
                        g_tile, k_tile_start + kt0, lane, row_bytes, rows_valid
                    )

        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            if cutlass.const_expr(is_a and self.pf > 0):
                if k_tile + self.pf < k_tile_count:
                    self._pf_tile(
                        g_tile,
                        k_tile_start + k_tile + self.pf,
                        lane,
                        row_bytes,
                        rows_valid,
                    )
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type,
                        cute.slice_(s_tile.layout, (None, None, None, 0)),
                    ),
                )
            kt_g = k_tile_start + k_tile
            if cutlass.const_expr((not is_a) and self.kwrap > 1):
                kt_g = (
                    kt_g % rows_valid
                )  # rows_valid carries B's k-tile count for the B producer
            cute_ext.tma_load(
                g_tile[None, None, kt_g],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

        if cutlass.const_expr(self.stamp):
            if cute.arch.lane_idx() == 0:
                if cutlass.const_expr(is_a):
                    mSt[sbase + S_AISS] = _gtimer()
                    mSt[sbase + NSLOT + S_AISS] = _clk64()
                else:
                    mSt[sbase + S_BISS] = _gtimer()
                    mSt[sbase + NSLOT + S_BISS] = _clk64()
        if cutlass.const_expr(is_a and self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(not is_a and self.has_bias):
            cute.arch.mbarrier_arrive(bar_tma_epilog)
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def _pf_tile(self, g_tile, kt, lane, row_bytes, rows_valid):
        base = g_tile[None, None, kt].iterator.toint()
        for r in cutlass.range_constexpr(self.cta_m // 32):
            row = lane + 32 * r
            if row < rows_valid:
                a0 = base + cutlass.Int64(row) * row_bytes
                for c in cutlass.range_constexpr(self.cta_k * 2 // 128):
                    _prefetch_l2_line(a0 + c * 128)

    @cute.experimental.jit
    def _drain_producer(
        self,
        bar_empty,
        empty_phase: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        bar_full,
        bar_empty,
        bar_mma_epilog,
        bar_tmem_alloc,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: cutlass.Int32,
        mSt: cute.Tensor,
        sbase: cutlass.Int32,
    ):
        num_tmem_cols = self.tmem_cols
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accs = []
        for a_i in cutlass.range_constexpr(self.nacc):
            accs.append(cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, a_i])
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            cute.arch.mbarrier_wait(bar_full + stage, full_phase)
            _tcgen05_fence(before=False)
            if cutlass.const_expr(self.stamp):
                if cute.arch.lane_idx() == 0:
                    if k_tile == 0:
                        mSt[sbase + S_MMA0] = _gtimer()
                        mSt[sbase + NSLOT + S_MMA0] = _clk64()
                    if k_tile == k_tile_count - 1:
                        mSt[sbase + S_MMAL] = _gtimer()
                        mSt[sbase + NSLOT + S_MMAL] = _clk64()
            for k_block in cutlass.range_constexpr(mma_inst_tile_k):
                if cutlass.const_expr(k_block < self.nacc):
                    mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                else:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                cute_ext.dot(
                    mma_atom,
                    cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                    cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                    accs[k_block % self.nacc],
                )
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1

        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        if cutlass.const_expr(self.stamp):
            if cute.arch.lane_idx() == 0:
                mSt[sbase + S_MMAC] = _gtimer()
                mSt[sbase + NSLOT + S_MMAC] = _clk64()
        # The release arrival must land in phase 1. Made while phase 0 is still
        # open, it counts toward phase 0, and the parity-1 wait can then pass
        # before the epilogue has read TMEM.
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _tcgen05_fence(before=False)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_tma_epilog,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        gBias_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: cutlass.Int32,
        mSt: cute.Tensor,
        sbase: cutlass.Int32,
        m_lim: cutlass.Int32,
        n_lim: cutlass.Int32,
    ):
        # Wait until MMA publishes the TMEM base pointer.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _tcgen05_fence(before=False)

        # GEMM-1: chunked epilogue. The tile's kernel-N (token) extent is cut into
        # num_chunks column chunks of epi_n; rank r owns chunks [r*CPR, (r+1)*CPR).
        epi_tile = (self.cta_m, self.epi_n)
        acc_epis = []
        for a_i in cutlass.range_constexpr(self.nacc):
            acc_view_i = cute.make_tensor(
                cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
                acc_layout,
            )[((None, None), 0, 0, a_i)]
            acc_epis.append(cute.flat_divide(acc_view_i, epi_tile))
        acc_epi = acc_epis[0]
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_epi[None, None, 0, 0],
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        rD = cute_ext.allocate(
            c_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        rTmp = cute_ext.allocate(
            self.acc_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        VE = cutlass.const_expr(self.ve)
        CPR = cutlass.const_expr(self.chunks_per_rank)
        NC = cutlass.const_expr(self.num_chunks)
        S = cutlass.const_expr(self.split_k)
        NCP2 = cutlass.const_expr(self.nc_phase2)
        assert cute.size(rmem_layout) == self.ve

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _tcgen05_fence(before=False)
        if cutlass.const_expr(self.stamp):
            if epi_tid == 0:
                mSt[sbase + S_EPI] = _gtimer()
                mSt[sbase + NSLOT + S_EPI] = _clk64()

        if cutlass.const_expr(self.ro):
            # MEGA-11 d2 row-owner reduce-scatter (SplitKTactic.ro). Mailbox slot s = [col][r] FP32 (r fastest).
            R = cutlass.const_expr(self.rpo)
            NN = cutlass.const_expr(self.cta_n)
            SLOT = cutlass.const_expr(self.slot_elements)
            cD = cute.flat_divide(
                cute.make_identity_tensor((self.cta_m, self.cta_n)), epi_tile
            )
            # Phase 1: every partial goes to its row's owner: own rows by st.shared, others by st.async.
            for c in cutlass.range_constexpr(NC):
                cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, c], rAcc)
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(self.nacc > 1):
                    for a_i in cutlass.range_constexpr(1, self.nacc):
                        cute_ext.partition_and_copy(
                            thr_t2r, acc_epis[a_i][None, None, 0, c], rTmp
                        )
                        cute.arch.fence_view_async_tmem_load()
                        for v in cutlass.range_constexpr(VE):
                            rAcc[v] = rAcc[v] + rTmp[v]
                tCc = thr_t2r.partition_D(cD[None, None, 0, c])
                for v in cutlass.range_constexpr(VE):
                    crd = tCc[v]
                    row = crd[0]
                    col = crd[1]
                    owner = row // R
                    off = (
                        split_rank * SLOT + col * R + (row - owner * R)
                    )  # slot layout [col][r]
                    if cutlass.const_expr(S > 1):
                        if owner == split_rank:
                            mailbox[off] = rAcc[v]
                        else:
                            _store_shared_remote_f32(
                                rAcc[v], mailbox.iterator + off, bar_reduce, owner
                            )
                    else:
                        mailbox[off] = rAcc[v]
            cute.arch.barrier(barrier_id=2, number_of_threads=self.epilog_threads)
            if cutlass.const_expr(S > 1):
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                _mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
            if cutlass.const_expr(self.stamp):
                if epi_tid == 0:
                    mSt[sbase + S_RED] = _gtimer()
                    mSt[sbase + NSLOT + S_RED] = _clk64()
            # Phase 2: my R x mma_n rows; slots summed in fixed order s = 0..S-1; consecutive threads on
            # consecutive kernel rows (contiguous public-N addresses).
            J = cutlass.const_expr(
                (self.rpo * self.cta_n + self.epilog_threads - 1) // self.epilog_threads
            )
            rS = cute.make_rmem_tensor((J,), self.acc_dtype)
            rB = cute.make_rmem_tensor((J,), c_dtype)
            for j in cutlass.range_constexpr(J):
                idx = epi_tid + j * self.epilog_threads
                acc = cutlass.Float32(0.0)
                if idx < R * NN:
                    acc = mailbox[
                        idx
                    ]  # slot [col][r]: consecutive threads on consecutive words
                    for s in cutlass.range_constexpr(1, S):
                        acc = acc + mailbox[s * SLOT + idx]
                rS[j] = acc
            rB.store(rS.load().to(c_dtype))
            for j in cutlass.range_constexpr(J):
                idx = epi_tid + j * self.epilog_threads
                if idx < R * NN:
                    col = idx // R
                    r = idx - col * R
                    grow = split_rank * R + r
                    if grow < m_lim:
                        if col < n_lim:
                            gD_tile[(grow, col)] = rB[j]
        if cutlass.const_expr(self.chunked_red):
            # Phase 1: push this rank's partials of every chunk another rank owns.
            # Mailbox layout per slot: [chunk_local][VE/4][thread][4] (conflict-free v4).
            for c in cutlass.range_constexpr(NC):
                owner = c // CPR
                if split_rank != Int32(owner):
                    cute_ext.partition_and_copy(
                        thr_t2r, acc_epi[None, None, 0, c], rAcc
                    )
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(self.nacc > 1):
                        for a_i in cutlass.range_constexpr(1, self.nacc):
                            cute_ext.partition_and_copy(
                                thr_t2r, acc_epis[a_i][None, None, 0, c], rTmp
                            )
                            cute.arch.fence_view_async_tmem_load()
                            for v in cutlass.range_constexpr(VE):
                                rAcc[v] = rAcc[v] + rTmp[v]
                    for v in cutlass.range_constexpr(0, VE, 4):
                        _store_shared_remote_v4(
                            rAcc[v],
                            rAcc[v + 1],
                            rAcc[v + 2],
                            rAcc[v + 3],
                            mailbox.iterator
                            + split_rank * self.slot_elements
                            + (c % CPR) * (self.epilog_threads * VE)
                            + (v // 4) * (self.epilog_threads * 4)
                            + epi_tid * 4,
                            bar_reduce,
                            Int32(owner),
                        )
            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_reduce, self.expected_transaction_bytes
                )
            _mbarrier_wait_acquire_cluster(bar_reduce, Int32(0))
            if cutlass.const_expr(self.stamp):
                if epi_tid == 0:
                    mSt[sbase + S_RED] = _gtimer()
                    mSt[sbase + NSLOT + S_RED] = _clk64()

        # Phase 2: reduce, cast and store the chunks this rank owns.
        for c in cutlass.range_constexpr(NCP2):
            owner = c // CPR
            if split_rank == Int32(owner):
                cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, c], rAcc)
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(self.nacc > 1):
                    for a_i in cutlass.range_constexpr(1, self.nacc):
                        cute_ext.partition_and_copy(
                            thr_t2r, acc_epis[a_i][None, None, 0, c], rTmp
                        )
                        cute.arch.fence_view_async_tmem_load()
                        for v in cutlass.range_constexpr(VE):
                            rAcc[v] = rAcc[v] + rTmp[v]
                if cutlass.const_expr(S > 1):
                    for s in cutlass.range_constexpr(S):
                        if split_rank != Int32(s):
                            for v in cutlass.range_constexpr(VE):
                                rAcc[v] = (
                                    rAcc[v]
                                    + mailbox[
                                        s * self.slot_elements
                                        + (c % CPR) * (self.epilog_threads * VE)
                                        + (v // 4) * (self.epilog_threads * 4)
                                        + epi_tid * 4
                                        + (v % 4)
                                    ]
                                )
                rD.store(rAcc.load().to(c_dtype))
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, c])
        if cutlass.const_expr(self.stamp):
            if epi_tid == 0:
                mSt[sbase + S_STORE] = _gtimer()
                mSt[sbase + NSLOT + S_STORE] = _clk64()

        _tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        # The reduction mbarrier covers remote stores; no cluster barrier needed.


_SUPPORTED_TORCH_DTYPES = (_torch.bfloat16, _torch.float16)

#: Operand dtype of a ``tf32=True`` call: FP32 that the MMA reads as TF32.
_TF32_TORCH_DTYPES = (_torch.float32,)


@cute.experimental.jit
def _bmm_no_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    st: cute.Tensor,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        st,
        stream,
    )


@cute.experimental.jit
def _bmm_tf32(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    st: cute.Tensor,
    stream: _cuda.CUstream,
):
    c = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        cute.make_tensor(
            cute.recast_ptr(a.iterator, dtype=cutlass.TFloat32),
            cute.select(a.layout, mode=[1, 2, 0]),
        ),
        cute.make_tensor(
            cute.recast_ptr(b.iterator, dtype=cutlass.TFloat32),
            cute.select(b.layout, mode=[2, 1, 0]),
        ),
        c,
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[0, 1, 2])),
        st,
        stream,
    )


@cute.experimental.jit
def _bmm_bias(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    bias: cute.Tensor,
    stream: _cuda.CUstream,
):
    gemm_op(
        cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0])),
        cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0])),
        cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0])),
        cute.make_tensor(bias.iterator, cute.select(bias.layout, mode=[1, 2, 0])),
        stream,
    )


def _from_dlpack_dynamic(tensor, leading_dim: int, assumed_align: int = 32):
    return from_dlpack(
        tensor.detach(), assumed_align=assumed_align
    ).mark_layout_dynamic(leading_dim=leading_dim)


def _detect_leading_dim(tensor: _torch.Tensor) -> int:
    # Ignore synthetic batch stride, including 1x1.
    for dim, stride in enumerate(tensor.stride()[1:], start=1):
        if stride == 1:
            return dim
    raise ValueError("tensor has no stride-1 dimension")


def _make_layout_tensor(
    shape: tuple[int, ...], dtype: _torch.dtype, leading_dim: int
) -> _torch.Tensor:
    permutation = [dim for dim in range(len(shape)) if dim != leading_dim] + [
        leading_dim
    ]
    return _torch.empty(
        tuple(shape[dim] for dim in permutation), dtype=dtype, device="cuda"
    ).permute([permutation.index(dim) for dim in range(len(shape))])


def _make_compile_repr_tensors(
    dtype: _torch.dtype,
    has_bias: bool,
    a_leading: int,
    b_leading: int,
    c_leading: int,
    out_dtype=None,
):
    m, n, k, batch = 64, 8, _CTA_K, 1
    tensors = tuple(
        _from_dlpack_dynamic(_make_layout_tensor(shape, dt, leading_dim), leading_dim)
        for shape, leading_dim, dt in (
            ((batch, n, k), a_leading, dtype),
            ((batch, k, m), b_leading, dtype),
            ((batch, n, m), c_leading, out_dtype or dtype),
        )
    )
    if not has_bias:
        return (*tensors, None)
    return (
        *tensors,
        _from_dlpack_dynamic(
            _torch.empty((n,), dtype=dtype, device="cuda").as_strided(
                size=(batch, n, m), stride=(0, 1, 0)
            ),
            1,
            2,
        ),
    )


def _to_cute_swap(a, b, out, bias):
    tensors = (
        b.unsqueeze(0).transpose(-2, -1),
        a.unsqueeze(0).transpose(-2, -1),
        out.unsqueeze(0).transpose(-2, -1),
    )
    leading_dims = tuple(_detect_leading_dim(tensor) for tensor in tensors)
    return (
        *(
            _from_dlpack_dynamic(tensor, leading_dim)
            for tensor, leading_dim in zip(tensors, leading_dims, strict=True)
        ),
        _from_dlpack_dynamic(
            bias.as_strided(size=tensors[2].shape, stride=(0, 1, 0)), 1, 2
        )
        if bias is not None
        else None,
        leading_dims,
    )


@functools.cache
def _get_compiled_splitk_kernel(
    device_index: int,
    dtype,
    tactic: SplitKTactic,
    use_pdl: bool,
    has_bias: bool,
    leading_dims: tuple[int, int, int],
    out_dtype=None,
    stamp: bool = False,
    smem_bytes: int | None = None,
    tf32: bool = False,
):
    if has_bias:
        raise ValueError("lean.py: no bias path")
    dtypes = _TF32_TORCH_DTYPES if tf32 else _SUPPORTED_TORCH_DTYPES
    if dtype not in dtypes:
        raise ValueError(f"split-K dense GEMM supports {dtypes}; got {dtype}")

    with _torch.cuda.device(device_index):
        compile_tensors = _make_compile_repr_tensors(
            dtype, has_bias, *leading_dims, out_dtype=out_dtype
        )
        st = _from_dlpack_dynamic(
            _torch.empty(64, dtype=_torch.int64, device="cuda"), 0, 16
        )
        return cute_ext.compile(
            _bmm_tf32 if tf32 else _bmm_no_bias,
            SplitKDenseGemmKernel(
                tactic=tactic,
                use_pdl=use_pdl,
                has_bias=has_bias,
                stamp=stamp,
                smem_bytes=smem_bytes,
            ),
            *compile_tensors[:3],
            st,
            _cuda.CUstream(_torch.cuda.current_stream().cuda_stream),
        )


def _validate_runtime_tensors(
    a, b, bias, out, kwrap: int = 1, dtypes: tuple = _SUPPORTED_TORCH_DTYPES
) -> tuple[int, int, int]:
    tensors = (a, b, out) + ((bias,) if bias is not None else ())
    if any(not isinstance(tensor, _torch.Tensor) for tensor in tensors):
        raise ValueError("a, b, out, and bias must be torch tensors")
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        raise ValueError("split-K dense GEMM accepts only 2D tensors")
    if a.device.type != "cuda" or any(tensor.device != a.device for tensor in tensors):
        raise ValueError("all tensors must be on the same CUDA device")
    if (
        a.dtype not in dtypes
        or any(tensor.dtype != a.dtype for tensor in tensors if tensor is not out)
        or out.dtype not in (a.dtype, _torch.float32)
    ):
        raise ValueError(f"a, b, and bias must share one dtype of {dtypes}")
    if any(
        not (tensor.is_contiguous() or tensor.t().is_contiguous())
        for tensor in (a, b, out)
    ):
        raise ValueError(
            "a, b, and out must be dense row-major or column-major matrices"
        )
    if any(tensor.data_ptr() % 32 for tensor in (a, b, out)):
        raise ValueError("a, b, and out must be 32-byte aligned")

    m, k = a.shape
    k = k * kwrap
    if b.shape[0] != k:
        raise ValueError(
            f"incompatible shapes: a is {tuple(a.shape)}, b is {tuple(b.shape)}"
        )
    n = b.shape[1]
    if out.shape != (m, n):
        raise ValueError(f"out must have shape {(m, n)}, got {tuple(out.shape)}")
    if bias is not None and (
        bias.ndim != 1 or bias.shape[0] != n or not bias.is_contiguous()
    ):
        raise ValueError(
            f"bias must be contiguous with shape {(n,)}, "
            f"got shape {tuple(bias.shape)} and stride {bias.stride()}"
        )

    return m, n, k


def _compiled_for(a, b, bias, out, pdl, tactic, stamp, lean_smem, tf32):
    """(the compiled kernel, its cute tensors) for these operands; compiles on the first call."""
    element_bytes = _TF32_ELEMENT_BYTES if tf32 else _AB_ELEMENT_BYTES
    dtypes = _TF32_TORCH_DTYPES if tf32 else _SUPPORTED_TORCH_DTYPES
    validate_tactic(
        tactic,
        *_validate_runtime_tensors(a, b, bias, out, tactic.kwrap, dtypes),
        ab_element_bytes=element_bytes,
    )
    tensors = _to_cute_swap(a, b, out, bias)
    compiled = _get_compiled_splitk_kernel(
        device_index=a.get_device(),
        dtype=a.dtype,
        tactic=tactic,
        use_pdl=pdl,
        has_bias=bias is not None,
        leading_dims=tensors[4],
        out_dtype=out.dtype,
        stamp=stamp,
        smem_bytes=(_smem_bytes(tactic, tactic.ab_stages, element_bytes) + 1024)
        if lean_smem
        else None,
        tf32=tf32,
    )
    return compiled, tensors


def prepare_splitk_dense(
    a,
    b,
    out,
    pdl: bool,
    tactic: SplitKTactic,
    lean_smem: bool = False,
    tf32: bool = False,
) -> None:
    """Compile the kernel ``run_splitk_dense`` launches for these operands (no bias, no stamps), without launching."""
    with _torch.cuda.device(a.device):
        _compiled_for(a, b, None, out, pdl, tactic, False, lean_smem, tf32)


def run_splitk_dense(
    a,
    b,
    bias,
    out,
    pdl: bool,
    tactic: SplitKTactic,
    st=None,
    lean_smem: bool = False,
    tf32: bool = False,
):
    """Run ``A[M,K] @ B[K,N]`` with the ``mm_bf16`` layouts. st: Int64 stamp buffer (>= grid * 2 * NSLOT) or None.
    lean_smem: request only the SMEM this tactic needs (+1 KiB alignment slack) instead of the full capacity.
    tf32: FP32 ``a`` / ``b`` / ``out`` that the MMA reads as TF32 (4-byte SMEM operands)."""
    with _torch.cuda.device(a.device):
        compiled, tensors = _compiled_for(
            a, b, bias, out, pdl, tactic, st is not None, lean_smem, tf32
        )
        if st is None:
            st = _dummy_st(a.device)
        compiled(
            *tensors[:3],
            _from_dlpack_dynamic(st, 0, 16),
            _cuda.CUstream(_torch.cuda.current_stream(a.device).cuda_stream),
        )
    return out


@functools.cache
def _dummy_st_cached(dev_index: int):
    return _torch.zeros(64, dtype=_torch.int64, device=f"cuda:{dev_index}")


def _dummy_st(device):
    return _dummy_st_cached(
        device.index if device.index is not None else _torch.cuda.current_device()
    )


def grid_ctas(m: int, n: int, tactic: SplitKTactic) -> int:
    """CTAs launched for public [m, k] @ [k, n] (kernel-M = n, kernel-N = m)."""
    return -(-n // tactic.mma_m) * -(-m // tactic.mma_n) * tactic.split_k
