# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SKEW-2 F1: RWP two-window placement (count rule or the cost-aware rule (a')) + trtllm-gen routing metadata in ONE
single-CTA CuTe DSL kernel, for T <= 256 (2048 slots).

It extends MEGA-10's m9 a2-P (``m9_plugin/pp.py``, T <= 64, count rule) to the fx-T verify widths T 96-256 and adds the
cost rule. Spec of both rules: ``cluster/skew2/cost_rule.py`` (the numpy reference; this kernel must match it bitwise
on the placed ids). With ``rule = count`` the placement is ``rwp._rwp_place_kernel``'s (mode word 0 / non-0).

Phases (one CTA, NT = 512 or 1024 threads, SPT = ceil(T * 8 / NT) <= 2 packed slots per thread):
  1. load the packed ids ``(expert << 16) | bf16``; per-block presence words (smem atomic OR); with the cost rule also
     per-expert token counts n_e (smem atomic add).
  2. cost rule only: c_e = CG * ceil(n_e / TILE) + CB per expert (threads 0..255), block loads (one warp per block).
  3. warp 0: the count rule's ring math (as rwp: need = ceil-feasible max, the balanced flow x[b]); cost rule: the
     continuous flow on the block loads in 1/840 units; census atomics.
  4. cost rule only: per expert (threads 0..255) its rank in the block by (c desc, index asc) and the cost of the
     experts ahead; movers of both rules; per-rank costs of both (smem atomics); warp 0 keeps the cost rule iff its
     max rank cost <= the count rule's.
  5. rewrite each id into this rank's window id space (own -> i, predecessor -> 32 + i, else 64 + e % 192) in place.
  6. local histogram of the 64 window experts, warp-0 scan, CTA -> expert / mn-limit maps, tile padding (-1), totals,
     then the expanded -> permuted / permuted -> token maps and the BF16 weights.
Q1 by construction (integer index work only). The within-expert slot order is atomic, like FlashInfer's kernel.
Launch: PDL (griddepcontrol.wait first), so its launch overlaps route_warp's tail.

v0.2 (``ver`` bits, compile-time; ver 0 = the v0.1 kernel unchanged), the T > 128 rung (v0.1 was +.4 / +.85 us vs the
stock populate at T128 / T192):
  bit 0 (presence): phase 1 stores 1 into a 256-word presence array (plain stores, no atomics) instead of N smem
        atomic ORs onto 8 words (256 serialized same-address atomics per word at T256); warp 0 builds the 8 block words
        with ballots at the start of phase 3.
  bit 1 (maps): warp 0 only scans; the CTA -> expert / mn-limit maps and the tile padding (-1) are written by all
        threads, NT / 64 per expert, in the same phase as the permutation maps (disjoint addresses; v0.1 ran them as
        serial per-lane loops in warp 0: up to 2 x (CTAs + 31) dependent stores per lane).
  bit 2 (hist): the local histogram's slot atomics are warp-aggregated (match.any: one atomic per expert per warp).
        Measured a LOSS (+.5 us at T16-64, +1.1 us T96/128, +2.6-3.2 us T160-256 vs bits 0+1 alone: match.any.sync
        costs more than the same-address contention it removes); not served. Served default: ver 3.
  Lab (lab/pp2v2_lab.py, graph-timed us/layer, v3 vs v0.1): T16 -.29, T32 -.19, T64 -.66, T96/128 -.64,
        T160 -.88, T192 -.93, T224 -1.12, T256 -1.23; v3 is below the stock populate at every T (-.11..-.67).
Every bit leaves the outputs identical up to the within-expert slot order (already atomic in v0.1 and FlashInfer).
"""

# (no `from __future__ import annotations`: CuTe DSL evaluates the kernel annotations)
from functools import cache

import torch

TOP_K = 8
EXPERTS = 256
RANKS = 8
BLOCK = 32
NLOC = 64
MAX_SLOTS = 4096  # FXT-10 12-04 (skew2v02p): 2048 -> 4096 (T <= 512)
CG, CB = (
    10,
    28,
)  # cost = CG * tiles + CB (SKEW-1 fit: b 3.8 us/expert, g 1.0 us/extra tile, in 0.1 us)
D840 = 840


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
        and 0 < n <= MAX_SLOTS
        and n % TOP_K == 0
        and s[0].expert_weights.dtype == torch.bfloat16
    )


def _nt(n: int) -> int:
    return 512 if n <= 512 else 1024


def place_populate(
    packed: torch.Tensor,
    rank: int,
    mode: torch.Tensor,
    census: torch.Tensor,
    with_census: bool,
    md,
    rule: int = 0,
    ver: int = 0,
):
    """rwp.place_ (rule 0 count / 1 cost) + populate_trtllm_moe_routing_metadata_(md, packed) in one launch on the
    current stream. packed: [T, 8] int32 contiguous, rewritten in place; returns it."""
    s = md.slots[0]
    n = packed.numel()
    tl2 = int(s.tile_n).bit_length() - 1
    f = _compile(
        n,
        tl2,
        bool(with_census),
        int(rule),
        s.permuted_idx_to_token_idx.numel(),
        s.cta_idx_xy_to_batch_idx.numel(),
        int(ver),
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


def precompile(md, n: int, with_census: bool, rule: int = 0, ver: int = 0):
    s = md.slots[0]
    _compile(
        n,
        int(s.tile_n).bit_length() - 1,
        bool(with_census),
        int(rule),
        s.permuted_idx_to_token_idx.numel(),
        s.cta_idx_xy_to_batch_idx.numel(),
        int(ver),
    )


@cache
def _compile(n, tl2, with_census, rule, n_p2t, n_cta, ver=0):
    import cutlass
    import cutlass.cute as cute

    k = _kernel_type()(n, tl2, with_census, rule, ver)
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

    class PP2:
        def __init__(self, n, tl2, with_census, rule, ver=0):
            self.N, self.TL, self.CEN, self.COST = n, tl2, with_census, rule == 1
            self.NT = _nt(n)
            self.SPT = (n + self.NT - 1) // self.NT
            self.VP, self.VM, self.VH = bool(ver & 1), bool(ver & 2), bool(ver & 4)
            self.KS = self.NT // NLOC  # bit 1: threads per local expert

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
            ).launch(grid=[1, 1, 1], block=[self.NT, 1, 1], stream=stream, use_pdl=True)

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
            NT = self.NT

            smem = cutlass.utils.SmemAllocator()
            sWord = smem.allocate_tensor(Uint32, cute.make_layout((RANKS,)), 16)
            sX = smem.allocate_tensor(Int32, cute.make_layout((RANKS,)), 16)
            sCnt = smem.allocate_tensor(Int32, cute.make_layout((NLOC,)), 16)
            sOff = smem.allocate_tensor(Int32, cute.make_layout((NLOC,)), 16)
            sN = smem.allocate_tensor(
                Int32, cute.make_layout((EXPERTS,)), 16
            )  # cost: tokens per expert, then c_e
            sMv = smem.allocate_tensor(
                Int32, cute.make_layout((EXPERTS,)), 16
            )  # cost: final mover flag
            sL = smem.allocate_tensor(
                Int32, cute.make_layout((RANKS,)), 16
            )  # cost: block loads
            sXc = smem.allocate_tensor(
                Int32, cute.make_layout((RANKS,)), 16
            )  # cost: flow x840
            sRC = smem.allocate_tensor(
                Int32, cute.make_layout((2 * RANKS,)), 16
            )  # cost: rank costs (cost, count)
            sMC = smem.allocate_tensor(
                Int32, cute.make_layout((2 * RANKS,)), 16
            )  # cost: movers per block (both)
            sUse = smem.allocate_tensor(Int32, cute.make_layout((1,)), 16)
            sXb = smem.allocate_tensor(
                Int32, cute.make_layout((RANKS,)), 16
            )  # cost: the count rule's x_bal
            sPres = smem.allocate_tensor(
                Int32, cute.make_layout((EXPERTS,)), 16
            )  # v0.2 bit 0: presence per expert
            sCo = smem.allocate_tensor(
                Int32, cute.make_layout((NLOC,)), 16
            )  # v0.2 bit 1: CTA offset per expert
            sNc = smem.allocate_tensor(
                Int32, cute.make_layout((NLOC,)), 16
            )  # v0.2 bit 1: CTAs per expert
            sC = smem.allocate_tensor(
                Int32, cute.make_layout((NLOC,)), 16
            )  # v0.2 bit 1: slots per expert
            if tidx < RANKS:
                sWord[tidx] = Uint32(0)
            if cutlass.const_expr(self.VP):
                if tidx < EXPERTS:
                    sPres[tidx] = Int32(0)
            if tidx < NLOC:
                sCnt[tidx] = Int32(0)
            if cutlass.const_expr(self.COST):
                if tidx < EXPERTS:
                    sN[tidx] = Int32(0)
                if tidx < 2 * RANKS:
                    sRC[tidx] = Int32(0)
                    sMC[tidx] = Int32(0)
            cute.arch.griddepcontrol_wait()
            cute.arch.sync_threads()

            # 1: load, presence words, (cost) token counts
            ps = []
            valids = []
            ggs = []
            for q in cutlass.range_constexpr(self.SPT):
                sl = tidx + q * NT
                p = Int32(-65536)
                if sl < self.N:
                    p = mP[sl]
                hi = (
                    p >> 16
                ) & 0xFFFF  # expert id, or 0xFFFF for padded rows (expert -1)
                valid = Int32(0)
                if sl < self.N:
                    if hi < EXPERTS:
                        valid = Int32(1)
                gg = Int32(0)
                if valid == 1:
                    gg = hi
                if valid == 1:
                    if cutlass.const_expr(self.VP):
                        sPres[gg] = Int32(1)
                    else:
                        cute.arch.atomic_or(
                            sWord.iterator + (gg >> 5),
                            Uint32(1) << Uint32(gg & 31),
                            scope="cta",
                        )
                    if cutlass.const_expr(self.COST):
                        cute.arch.atomic_add(sN.iterator + gg, Int32(1), scope="cta")
                ps.append(p)
                valids.append(valid)
                ggs.append(gg)
            cute.arch.sync_threads()

            # 2: (cost) c_e and block loads
            if cutlass.const_expr(self.COST):
                if tidx < EXPERTS:
                    ne = sN[tidx]
                    ce = Int32(0)
                    if ne > 0:
                        ce = Int32(CG) * ((ne + (TILE - 1)) >> TL) + Int32(CB)
                    sN[tidx] = ce
                cute.arch.sync_threads()
                if warp < RANKS:
                    v = sN[warp * BLOCK + lane]
                    for off in cutlass.range_constexpr(5):
                        v = v + cute.arch.shuffle_sync_bfly(v, 1 << off)
                    if lane == 0:
                        sL[warp] = v
                cute.arch.sync_threads()

            # 3: ring math (warp 0; lane r < 8 owns block r, lanes >= 8 mirror lane % 8)
            if warp == 0:
                r = lane % RANKS
                if cutlass.const_expr(self.VP):
                    wr = Uint32(0)
                    for b in cutlass.range_constexpr(RANKS):
                        bal = Uint32(
                            cute.arch.vote_ballot_sync(sPres[b * BLOCK + lane] != 0)
                        )
                        if r == b:
                            wr = bal
                    if lane < RANKS:
                        sWord[lane] = wr
                ld = Int32(cute.arch.popc(sWord[r]))
                if cutlass.const_expr(self.VP):
                    ld = Int32(cute.arch.popc(wr))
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
                    sXb[lane] = x_bal
                if cutlass.const_expr(self.COST):
                    lc = sL[r]
                    carcs = []
                    carc = Int32(0)
                    cmax = Int32(0)
                    for d in cutlass.range_constexpr(RANKS):
                        carc = carc + cute.arch.shuffle_sync(
                            lc, (r + (RANKS - d)) % RANKS
                        )
                        carcs.append(carc)
                        span = d + 1
                        cneed = (carc * D840) // (span + 1)
                        if cutlass.const_expr(span == RANKS):
                            cneed = (carc * D840) // RANKS
                        if cneed > cmax:
                            cmax = cneed
                    ct = cmax
                    for off in cutlass.range_constexpr(5):
                        o = cute.arch.shuffle_sync_bfly(ct, 1 << off)
                        if o > ct:
                            ct = o
                    cx = Int32(0)
                    for d in cutlass.range_constexpr(RANKS):
                        v = carcs[d] * D840 - (d + 1) * ct
                        if v > cx:
                            cx = v
                    if mMode[0] == 0:
                        cx = Int32(0)
                    if lane < RANKS:
                        sXc[lane] = cx
                if cutlass.const_expr(self.CEN):
                    if cutlass.const_expr(not self.COST):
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

            # 4: (cost) movers of both rules, rank costs, choice
            if cutlass.const_expr(self.COST):
                if tidx < EXPERTS:
                    e = tidx
                    b = e >> 5
                    i = e & 31
                    ce = sN[e]
                    cum = Int32(0)
                    for j in cutlass.range_constexpr(BLOCK):
                        cj = sN[b * BLOCK + j]
                        ahead = Int32(0)
                        if cj > ce:
                            ahead = Int32(1)
                        if cj == ce:
                            if j < i:
                                ahead = Int32(1)
                        cum = cum + ahead * cj
                    mvc = Int32(0)
                    if ce > 0:
                        if (Int32(2) * cum + ce) * Int32(D840 // 2) <= sXc[b]:
                            mvc = Int32(1)
                    w = sWord[b]
                    pres = Int32((w >> Uint32(i)) & Uint32(1))
                    above = Int32(cute.arch.popc((w >> Uint32(i)) >> Uint32(1)))
                    mvn = Int32(0)
                    if pres == 1:
                        if above < sX[b]:
                            mvn = Int32(1)
                    sMv[e] = mvc + 2 * mvn
                    if ce > 0:
                        cute.arch.atomic_add(
                            sRC.iterator + ((b + mvc) % RANKS), ce, scope="cta"
                        )
                        cute.arch.atomic_add(
                            sRC.iterator + (RANKS + (b + mvn) % RANKS), ce, scope="cta"
                        )
                    if mvc == 1:
                        cute.arch.atomic_add(sMC.iterator + b, Int32(1), scope="cta")
                    if mvn == 1:
                        cute.arch.atomic_add(
                            sMC.iterator + (RANKS + b), Int32(1), scope="cta"
                        )
                cute.arch.sync_threads()
                if warp == 0:
                    r = lane % RANKS
                    mc_ = sRC[r]
                    mn_ = sRC[RANKS + r]
                    for off in cutlass.range_constexpr(3):
                        o1 = cute.arch.shuffle_sync_bfly(mc_, 1 << off)
                        o2 = cute.arch.shuffle_sync_bfly(mn_, 1 << off)
                        if o1 > mc_:
                            mc_ = o1
                        if o2 > mn_:
                            mn_ = o2
                    use = Int32(0)
                    if mc_ <= mn_:
                        use = Int32(1)
                    if lane == 0:
                        sUse[0] = use
                    if cutlass.const_expr(self.CEN):
                        ld = Int32(cute.arch.popc(sWord[r]))
                        mvb = sMC[RANKS + r]
                        if use == 1:
                            mvb = sMC[r]
                        mvp = cute.arch.shuffle_sync(mvb, (r + RANKS - 1) % RANKS)
                        x_bal = sXb[
                            r
                        ]  # census f3 = the count rule's balanced max (as rwp)
                        xb_prev = cute.arch.shuffle_sync(x_bal, (r + RANKS - 1) % RANKS)
                        f1 = ld
                        f2 = ld
                        f3 = ld - x_bal + xb_prev
                        f4 = ld - mvb + mvp
                        for off in cutlass.range_constexpr(3):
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

            # 5: rewrite into the window id space; local histogram
            es = []
            locs = []
            slots_ = []
            for q in cutlass.range_constexpr(self.SPT):
                sl = tidx + q * NT
                p = ps[q]
                valid = valids[q]
                gg = ggs[q]
                blk = gg >> 5
                ii = gg & 31
                out = p
                if valid == 1:
                    inc = Int32(0)
                    if cutlass.const_expr(self.COST):
                        m = sMv[gg]
                        inc = (m >> 1) & 1
                        if sUse[0] == 1:
                            inc = m & 1
                    else:
                        word_s = sWord[blk]
                        above = Int32(
                            cute.arch.popc((word_s >> Uint32(ii)) >> Uint32(1))
                        )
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
                if sl < self.N:
                    mP[sl] = out
                    mEW[sl] = Int16(out & 0xFFFF)
                e = (out >> 16) & 0xFFFF
                is_local = Int32(0)
                if valid == 1:
                    if e < NLOC:
                        is_local = Int32(1)
                slot = Int32(0)
                if cutlass.const_expr(self.VH):
                    key = Int32(NLOC) + lane  # non-local lanes: a key of their own
                    if is_local == 1:
                        key = e
                    peers = Uint32(
                        cute.arch.match_sync(Uint32(0xFFFFFFFF), key, kind="any")
                    )
                    lt = Uint32(cute.arch.lanemask_lt())
                    below = Int32(cute.arch.popc(peers & lt))
                    leader = Int32(
                        cute.arch.popc((peers & (~peers + Uint32(1))) - Uint32(1))
                    )
                    base = Int32(0)
                    if is_local == 1:
                        if below == 0:
                            base = cute.arch.atomic_add(
                                sCnt.iterator + e,
                                Int32(cute.arch.popc(peers)),
                                scope="cta",
                            )
                    base = cute.arch.shuffle_sync(base, leader)
                    slot = base + below
                else:
                    if is_local == 1:
                        slot = cute.arch.atomic_add(
                            sCnt.iterator + e, Int32(1), scope="cta"
                        )
                es.append(e)
                locs.append(is_local)
                slots_.append(slot)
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
                    if cutlass.const_expr(self.VM):
                        sCo[ee] = co
                        sNc[ee] = nc
                        sC[ee] = c
                    else:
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

            # 6b (v0.2 bit 1): CTA maps and tile padding by all threads, KS threads per local expert
            if cutlass.const_expr(self.VM):
                KS = self.KS
                ex = tidx // KS
                k0 = tidx % KS
                co_ = sCo[ex]
                nc_ = sNc[ex]
                c_ = sC[ex]
                for k in range(k0, nc_, KS):
                    mCB[co_ + k] = ex
                    mn1_ = (co_ + k + 1) << TL
                    mn2_ = (co_ << TL) + c_
                    mn_ = mn1_
                    if mn2_ < mn1_:
                        mn_ = mn2_
                    mCM[co_ + k] = mn_
                for j in range((co_ << TL) + c_ + k0, (co_ + nc_) << TL, KS):
                    mP2T[j] = Int32(-1)

            # 7: permutation maps
            for q in cutlass.range_constexpr(self.SPT):
                sl = tidx + q * NT
                if sl < self.N:
                    if locs[q] == 1:
                        pidx = sOff[es[q]] + slots_[q]
                        mE2P[sl] = pidx
                        mP2T[pidx] = sl // TOP_K
                    else:
                        mE2P[sl] = Int32(-1)

    return PP2
