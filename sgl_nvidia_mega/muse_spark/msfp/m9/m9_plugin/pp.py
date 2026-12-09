# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""a2-P: RWP two-window placement + trtllm-gen routing metadata in ONE single-CTA CuTe DSL kernel.

The R side chain without it (MoE side stream, per layer), under MUSE_VR_RWP=1 with m9 RK-TC + RSIDE:

    RK-TC router -> route_warp -> rwp.place_ (Triton) -> populate_routing_metadata (FlashInfer cluster kernel)

The FC1 on the main stream waits for it, and the chain is fully critical at B2-B8. `place_populate` does the last
two launches in one. It is pure integer work on at most 512 (T x 8) packed ids, so it is bitwise identical by
construction:
  1. One thread per packed slot, `(expert << 16) | bf16 weight`; padded rows carry expert -1.
  2. Per-block presence words (smem atomic OR).
  3. Warp 0 does RWP's ring math (arc loads, the smallest feasible max T, the balanced flow x[b]) and the census
     atomics, with the same integer formulas as rwp._rwp_place_kernel.
  4. Rewrite each id into this rank's window id space and store it back in place.
  5. Histogram the 64 local window experts (smem atomic add). The within-expert slot order is atomic, like the
     stock kernel. Any order is valid, because FC1/FC2 rows are independent and the finalize sums each token's k
     slots in k order.
  6. Warp 0 runs the exclusive scan of per-expert CTA counts (tile_n is a power of two) and writes the CTA ->
     expert / mn-limit maps, the tile padding (-1), the padded total and the CTA count. Threads 64..255 zero the
     non-local expert counts.
  7. Write the expanded -> permuted and permuted -> token maps, and the BF16 weights (the packed low half).

Restricted to what the served RSIDE slot uses: one tile, local offset 0, 64 local experts, top-k 8, 256 window ids,
T <= 64. `supported(md, n)` says when; callers fall back to place_ + populate otherwise.
Launch: one CTA of 512 threads, PDL (griddepcontrol.wait first), so its launch overlaps route_warp's tail.
"""
# (no `from __future__ import annotations`: CuTe DSL evaluates the kernel annotations)

from functools import cache

import torch

TOP_K = 8
EXPERTS = 256
RANKS = 8
BLOCK = 32
NLOC = 64
NT = 512  # threads = max slots (T 64 x top-k 8)


def supported(md, n: int) -> bool:
    try:
        s = md.slots
        tile = int(s[0].tile_n)
    except Exception:  # noqa: BLE001
        return False
    return (
        len(s) == 1
        and tile > 0
        and tile & (tile - 1) == 0
        and int(md.local_expert_offset) == 0
        and int(md.num_local_experts) == NLOC
        and int(md.top_k) == TOP_K
        and int(md.num_experts) == EXPERTS
        and 0 < n <= NT
        and n % TOP_K == 0
        and s[0].expert_weights.dtype == torch.bfloat16
    )


def place_populate(
    packed: torch.Tensor,
    rank: int,
    mode: torch.Tensor,
    census: torch.Tensor,
    with_census: bool,
    md,
):
    """rwp.place_(packed, rank, mode, census, with_census) followed by populate_trtllm_moe_routing_metadata_(md, packed),
    in one launch on the current stream. packed: [T, 8] int32 contiguous, rewritten in place; returns it."""
    s = md.slots[0]
    n = packed.numel()
    tl2 = int(s.tile_n).bit_length() - 1
    f = _compile(
        n,
        tl2,
        bool(with_census),
        s.permuted_idx_to_token_idx.numel(),
        s.cta_idx_xy_to_batch_idx.numel(),
    )
    f(
        packed.view(-1),
        mode.view(-1),
        census.view(-1),
        s.total_num_padded_tokens,
        s.expanded_idx_to_permuted_idx,
        s.permuted_idx_to_token_idx,
        s.expert_weights.view(torch.int16).view(-1),
        s.num_tokens_per_expert,
        s.cta_idx_xy_to_batch_idx,
        s.cta_idx_xy_to_mn_limit,
        s.num_non_exiting_ctas,
        int(rank),
    )
    return packed


def precompile(md, n: int, with_census: bool):
    """JIT the kernel for this slot and token count (host only, no launch)."""
    s = md.slots[0]
    _compile(
        n,
        int(s.tile_n).bit_length() - 1,
        bool(with_census),
        s.permuted_idx_to_token_idx.numel(),
        s.cta_idx_xy_to_batch_idx.numel(),
    )


@cache
def _compile(n, tl2, with_census, n_p2t, n_cta):
    import cutlass
    import cutlass.cute as cute

    k = _kernel_type()(n, tl2, with_census)
    i32 = cutlass.Int32

    def t1(dtype, length):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (length,), stride_order=(0,), assumed_align=4
        )

    args = [
        t1(i32, n),
        t1(i32, 1),
        t1(i32, 5),
        t1(i32, 1),
        t1(i32, n),
        t1(i32, n_p2t),
        t1(cutlass.Int16, n),
        t1(i32, EXPERTS),
        t1(i32, n_cta),
        t1(i32, n_cta),
        t1(i32, 1),
        i32(0),
    ]
    return cute.compile(
        k,
        *args,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@cache
def _kernel_type():
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int16, Int32, Uint32

    class PP:
        def __init__(self, n, tl2, with_census):
            self.N, self.TL, self.CEN = n, tl2, with_census

        @cute.jit
        def __call__(
            self,
            mP,
            mMode,
            mCen,
            mTot,
            mE2P,
            mP2T,
            mEW,
            mCnt,
            mCB,
            mCM,
            mNC,
            rank: Int32,
            stream,
        ):
            self.kernel(
                mP, mMode, mCen, mTot, mE2P, mP2T, mEW, mCnt, mCB, mCM, mNC, rank
            ).launch(grid=[1, 1, 1], block=[NT, 1, 1], stream=stream, use_pdl=True)

        @cute.kernel
        def kernel(
            self,
            mP,
            mMode,
            mCen,
            mTot,
            mE2P,
            mP2T,
            mEW,
            mCnt,
            mCB,
            mCM,
            mNC,
            rank: Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            lane = tidx % 32
            warp = cute.arch.make_warp_uniform(tidx // 32)
            TL = self.TL
            TILE = 1 << TL

            smem = cutlass.utils.SmemAllocator()
            sWord = smem.allocate_tensor(Uint32, cute.make_layout((RANKS,)), 16)
            sX = smem.allocate_tensor(Int32, cute.make_layout((RANKS,)), 16)
            sCnt = smem.allocate_tensor(Int32, cute.make_layout((NLOC,)), 16)
            sOff = smem.allocate_tensor(Int32, cute.make_layout((NLOC,)), 16)
            if tidx < RANKS:
                sWord[tidx] = Uint32(0)
            if tidx < NLOC:
                sCnt[tidx] = Int32(0)
            cute.arch.griddepcontrol_wait()
            cute.arch.sync_threads()

            # 1-2: load, presence words
            p = Int32(-65536)
            if tidx < self.N:
                p = mP[tidx]
            hi = (p >> 16) & 0xFFFF  # expert id, or 0xFFFF for padded rows (expert -1)
            valid = Int32(0)
            if tidx < self.N:
                if hi < EXPERTS:
                    valid = Int32(1)
            gg = Int32(0)
            if valid == 1:
                gg = hi
            blk = gg >> 5
            ii = gg & 31
            if valid == 1:
                cute.arch.atomic_or(
                    sWord.iterator + blk, Uint32(1) << Uint32(ii), scope="cta"
                )
            cute.arch.sync_threads()

            # 3: ring placement (warp 0; lane r < 8 owns block r, lanes >= 8 mirror lane % 8)
            if warp == 0:
                r = lane % RANKS
                ld = Int32(cute.arch.popc(sWord[r]))
                arcs = []
                arc = Int32(0)
                need_max = Int32(0)
                for d in cutlass.range_constexpr(RANKS):
                    arc = arc + cute.arch.shuffle_sync(ld, (r + (RANKS - d)) % RANKS)
                    arcs.append(arc)
                    span = d + 1
                    need = (arc + span) // (span + 1)
                    if cutlass.const_expr(span == RANKS):
                        need = (arc + (RANKS - 1)) // RANKS
                    if need > need_max:
                        need_max = need
                t = need_max
                for off in cutlass.range_constexpr(5):
                    o = cute.arch.shuffle_sync_bfly(t, 1 << off)
                    if o > t:
                        t = o
                x_bal = Int32(0)
                for d in cutlass.range_constexpr(RANKS):
                    v = arcs[d] - (d + 1) * t
                    if v > x_bal:
                        x_bal = v
                x = Int32(0)
                if mMode[0] != 0:
                    x = x_bal
                if lane < RANKS:
                    sX[lane] = x
                if cutlass.const_expr(self.CEN):
                    xb_prev = cute.arch.shuffle_sync(x_bal, (r + RANKS - 1) % RANKS)
                    x_prev = cute.arch.shuffle_sync(x, (r + RANKS - 1) % RANKS)
                    f1 = ld
                    f2 = ld
                    f3 = ld - x_bal + xb_prev
                    f4 = ld - x + x_prev
                    for off in cutlass.range_constexpr(
                        3
                    ):  # lanes 0..7 (8 distinct blocks)
                        o1 = cute.arch.shuffle_sync_bfly(f1, 1 << off)
                        o2 = cute.arch.shuffle_sync_bfly(f2, 1 << off)
                        o3 = cute.arch.shuffle_sync_bfly(f3, 1 << off)
                        o4 = cute.arch.shuffle_sync_bfly(f4, 1 << off)
                        f1 = f1 + o1
                        if o2 > f2:
                            f2 = o2
                        if o3 > f3:
                            f3 = o3
                        if o4 > f4:
                            f4 = o4
                    if lane == 0:
                        cute.arch.atomic_add(
                            mCen.iterator + 0, Int32(1), sem="relaxed", scope="gpu"
                        )
                        cute.arch.atomic_add(
                            mCen.iterator + 1, f1, sem="relaxed", scope="gpu"
                        )
                        cute.arch.atomic_add(
                            mCen.iterator + 2, f2, sem="relaxed", scope="gpu"
                        )
                        cute.arch.atomic_add(
                            mCen.iterator + 3, f3, sem="relaxed", scope="gpu"
                        )
                        cute.arch.atomic_add(
                            mCen.iterator + 4, f4, sem="relaxed", scope="gpu"
                        )
            cute.arch.sync_threads()

            # 4: rewrite into the window id space
            out = p
            if valid == 1:
                word_s = sWord[blk]
                above = Int32(cute.arch.popc((word_s >> Uint32(ii)) >> Uint32(1)))
                inc = Int32(0)
                if above < sX[blk]:
                    inc = Int32(1)
                er = (blk + inc) % RANKS
                local = Int32(2 * BLOCK) + gg % (EXPERTS - 2 * BLOCK)
                if er == rank:
                    if blk == rank:
                        local = ii
                    else:
                        local = BLOCK + ii
                out = (local << 16) | (p & 0xFFFF)
            if tidx < self.N:
                mP[tidx] = out
                mEW[tidx] = Int16(out & 0xFFFF)

            # 5: local histogram
            e = (out >> 16) & 0xFFFF
            is_local = Int32(0)
            if valid == 1:
                if e < NLOC:
                    is_local = Int32(1)
            slot = Int32(0)
            if is_local == 1:
                slot = cute.arch.atomic_add(sCnt.iterator + e, Int32(1), scope="cta")
            if tidx >= NLOC:
                if tidx < EXPERTS:
                    mCnt[tidx] = Int32(0)
            cute.arch.sync_threads()

            # 6: scan + CTA maps (warp 0: experts 2 lane, 2 lane + 1)
            if warp == 0:
                e0 = lane * 2
                c0 = sCnt[e0]
                c1 = sCnt[e0 + 1]
                n0 = (c0 + (TILE - 1)) >> TL
                n1 = (c1 + (TILE - 1)) >> TL
                own = n0 + n1
                v = own
                for off in cutlass.range_constexpr(5):
                    y = cute.arch.shuffle_sync_up(v, 1 << off)
                    if lane >= (1 << off):
                        v = v + y
                excl = v - own
                total = cute.arch.shuffle_sync(v, 31)
                for h in cutlass.range_constexpr(2):
                    ee = e0 + h
                    c = c0
                    nc = n0
                    co = excl
                    if cutlass.const_expr(h == 1):
                        c = c1
                        nc = n1
                        co = excl + n0
                    mCnt[ee] = c
                    sOff[ee] = co << TL
                    for cta in range(nc):
                        mCB[co + cta] = ee
                        mn1 = (co + cta + 1) << TL
                        mn2 = (co << TL) + c
                        mn = mn1
                        if mn2 < mn1:
                            mn = mn2
                        mCM[co + cta] = mn
                        for j in range(mn, mn1):
                            mP2T[j] = Int32(-1)
                if lane == 0:
                    mTot[0] = total << TL
                    mNC[0] = total
            cute.arch.sync_threads()

            # 7: permutation maps
            if tidx < self.N:
                if is_local == 1:
                    pidx = sOff[e] + slot
                    mE2P[tidx] = pidx
                    mP2T[pidx] = tidx // TOP_K
                else:
                    mE2P[tidx] = Int32(-1)

    return PP
