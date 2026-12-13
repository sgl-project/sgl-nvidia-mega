# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""ARFUSE-2 R1-wide (arow): persistent multi-row-per-CTA fused AR-o (2-shot push RS + owner reduce + AG) + the stock
norm-residual tail, for fx-T TP8 D at M305-512 (B38-64), where hop2aro's one-row-per-CTA grid cannot co-reside.

Fork of FXT-2 / HOP-2 aro.py (subclass; same push plane, epoch protocol, slot layout, remap and norm math):
  grid = G persistent CTAs of 256 threads (G <= resident CTAs: num_sm x min_blocks); CTA c owns rows c, c + G, ...
  1. RS push of ALL my rows first (stock thread map, owner = 2 q + h), so no CTA waits before every push is out.
  2. owner reduce of ALL my rows: rows in pairs, thread t takes row 2 p + t // 128 at slice vector j = t % 128 (all
     256 threads busy; aro used 128 of 256). Same per-element fp32 sum in rank order 0..7, one bf16 rounding,
     +0 -> 0x8000 remap; pushed to the 7 peers' half B, and to MY OWN inbox half B at src = rank (the hand-off to
     phase 3, whose thread for that vector differs), then half A re-armed.
  3. per row: stream prefetch (issued before the poll), gather all 8 owners' reduced vectors from half B (own one
     included), re-arm, then the stock norm_residual math in its thread map (roles 2 = the 512-thread stock tree).
  4. barrier, PDL trigger, one epoch commit per CTA (CTA 0 adds 2^32 - (G - 1)).
Numerics: Q1 by construction (identical per-element sums / rounding / remap and the identical norm chain; only which
thread computes an element differs). Lab exact mode checks it bitwise vs stock CA 2shot_push + stock norm.
Deadlock freedom: phase 1 never waits; phase 2 waits only on peers' phase 1; phase 3 only on peers' phase 2; every
CTA is resident (G <= resident capacity), so every wait is on work that is issued.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from . import aro as A
from .aro import (
    INV_H,
    NT,
    ROW_WORDS_BF16,
    SLICE_WORDS,
    WORLD,
    H,
    Q,
    _atom,
    _clock64,
    _commit_epoch,
    _gtimer,
    _hi,
    _lo,
    _st_u64,
    _vec_at,
    add_rn,
    f2u,
    fma_rn,
    mul_rn,
    pack_bf16x2,
    rsqrt_approx,
    u2f,
)


class AroWideKernel(A.AroKernel):
    def __init__(
        self,
        grid=152,
        roles=2,
        prefetch=False,
        gate_mode=0,
        min_blocks=1,
        w256=True,
        tree=True,
        router=True,
        use_pdl=True,
        spf=True,
        stamps=False,
        ssm=False,
    ):
        """spf: issue the row's stream loads before the half-B poll (else after it). stamps: thread 0 of each CTA
        (WS: comm 0 for 0-2, norm 256 for 3-4) writes (clock64, globaltimer) at 0 PDL wait, 1 P1 end, 2 P2 end,
        3 first row gathered, 4 end, to dbg[cta * 128 B]."""
        super().__init__(
            roles,
            prefetch,
            gate_mode,
            router,
            use_pdl,
            min_blocks,
            False,
            stamps,
            "full",
            w256,
            tree,
        )
        self.grid, self.spf, self.ssm = grid, spf, ssm
        self.kmax = -(-512 // grid)  # rows per CTA at max_rows 512
        self.smem_bytes = 512 + (self.kmax * H * 4 + 64 if ssm else 0)

    @cute.jit
    def __call__(
        self,
        partial_ptr: cute.Pointer,
        stream_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        ns_ptr: cute.Pointer,
        router_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        beta_ptr: cute.Pointer,
        prew_ptr: cute.Pointer,
        dbg_ptr: cute.Pointer,
        num_rows: Int32,
        post_eps: Float32,
        pre_eps: Float32,
        stream: cuda.CUstream,
        ar,
    ):
        self.kernel(
            partial_ptr,
            stream_ptr,
            out_ptr,
            ns_ptr,
            router_ptr,
            alpha_ptr,
            beta_ptr,
            prew_ptr,
            dbg_ptr,
            num_rows,
            post_eps,
            pre_eps,
            ar,
        ).launch(
            grid=[self.grid, 1, 1],
            block=[NT, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=self.min_blocks,
        )

    @cute.kernel
    def kernel(
        self,
        partial_ptr: cute.Pointer,
        stream_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        ns_ptr: cute.Pointer,
        router_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        beta_ptr: cute.Pointer,
        prew_ptr: cute.Pointer,
        dbg_ptr: cute.Pointer,
        num_rows: Int32,
        post_eps: Float32,
        pre_eps: Float32,
        ar,
    ):
        S = self.roles
        peers, counter, rank, slot_words, inbox = ar[0], ar[1], ar[2], ar[3], ar[4]
        tid = cute.arch.thread_idx()[0]
        cta = cute.arch.block_idx()[0]
        G = cute.arch.grid_dim()[0]
        h = tid // 128
        j = tid % 128
        lane = tid % 32
        warp = tid // 32
        half = slot_words // 2

        smem = utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        zl = 32 - 8 * self.roles
        red[8 * self.roles + tid % zl] = Float32(0.0)
        red[32 + 8 * self.roles + tid % zl] = Float32(0.0)
        if cutlass.const_expr(self.ssm):
            sbuf = smem.allocate_tensor(
                Uint32, cute.make_layout((self.kmax * H,)), byte_alignment=32
            )

        ld = _atom(cute.nvgpu.CopyUniversalOp())
        st = _atom(
            cute.nvgpu.CopyR2GOp(),
            cute.nvgpu.MemoryOrder.WEAK,
            cute.nvgpu.MemoryScope.CTA,
        )
        st_peer = _atom(
            cute.nvgpu.CopyR2GOp(),
            cute.nvgpu.MemoryOrder.RELAXED,
            cute.nvgpu.MemoryScope.SYS,
        )
        ld_peer = _atom(
            cute.nvgpu.CopyG2ROp(),
            cute.nvgpu.MemoryOrder.RELAXED,
            cute.nvgpu.MemoryScope.SYS,
        )

        # gate / pre-norm weights are column constants: one load per CTA serves every row
        al = cute.make_rmem_tensor(cute.make_layout((4, 2, Q)), Uint32)
        be = cute.make_rmem_tensor(cute.make_layout((4, 2, Q)), Uint32)
        pw = cute.make_rmem_tensor(cute.make_layout((4, Q)), Uint32)
        if cutlass.const_expr(self.prefetch):
            for q0 in cutlass.range_constexpr(Q):
                v0 = tid + NT * q0
                self._ld_f32(ld, alpha_ptr, v0 * 8, al, q0, True)
                self._ld_f32(ld, beta_ptr, v0 * 8, be, q0, True)
                cute.copy(ld, _vec_at(prew_ptr + v0 * 4), pw[None, q0])

        phase = cute.make_tensor(counter, cute.make_layout((2,)))
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.stamps):
            if tid == 0:
                _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 0, _clock64())
                _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 8, _gtimer())
        epoch = phase[1] & Uint32(1)
        ebase = Int32(epoch) * WORLD * slot_words
        nmine = (num_rows - cta + G - 1) // G

        # 1. reduce-scatter push of every row of this CTA
        part = cute.make_rmem_tensor(cute.make_layout((4, Q)), Uint32)
        pk = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        for k in cutlass.range(nmine):
            row1 = cta + k * G
            tok1 = row1 * SLICE_WORDS + j * 4
            for q in cutlass.range_constexpr(Q):
                cute.copy(
                    ld,
                    _vec_at(partial_ptr + (row1 * ROW_WORDS_BF16 + (tid + NT * q) * 4)),
                    part[None, q],
                )
            for q in cutlass.range_constexpr(Q):
                owner = 2 * q + h
                if owner != rank:
                    for a in cutlass.range_constexpr(4):
                        w = part[a, q]
                        if w == Uint32(0):
                            w = Uint32(0x8000)
                        pk[a] = w
                    off = ebase + rank * slot_words + tok1
                    for d in cutlass.range_constexpr(WORLD):
                        if owner == d:
                            cute.copy(st_peer, pk, _vec_at(peers[d] + off))

        if cutlass.const_expr(self.stamps):
            if tid == 0:
                _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 16, _clock64())
                _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 24, _gtimer())
        # 1b. (ssm) stage this CTA's stream rows in SMEM while the transport drains (HBM is idle under P1 / P2)
        if cutlass.const_expr(self.ssm):
            sr0 = cute.make_rmem_tensor(cute.make_layout((4, 2, Q)), Uint32)
            for kb in cutlass.range(nmine):
                rowb = cta + kb * G
                for q in cutlass.range_constexpr(Q):
                    self._ld_f32(
                        ld, stream_ptr, rowb * H + (tid + NT * q) * 8, sr0, q, False
                    )
                for q in cutlass.range_constexpr(Q):
                    for e in cutlass.range_constexpr(8):
                        sbuf[kb * H + (tid + NT * q) * 8 + e] = sr0[e % 4, e // 4, q]

        # 2. owner reduce, rows in pairs (thread half h takes row 2 p + h of this CTA)
        zero = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        zero.fill(0)
        vals = cute.make_rmem_tensor(cute.make_layout((4, WORLD)), Uint32)
        own = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        red4 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        for p in cutlass.range((nmine + 1) // 2):
            k2 = 2 * p + h
            if k2 < nmine:
                row2 = cta + k2 * G
                tok2 = row2 * SLICE_WORDS + j * 4
                cute.copy(
                    ld,
                    _vec_at(
                        partial_ptr + (row2 * ROW_WORDS_BF16 + (128 * rank + j) * 4)
                    ),
                    own,
                )
                ready = False
                while not ready:
                    for s in cutlass.range_constexpr(WORLD):
                        cute.copy(
                            ld_peer,
                            _vec_at(inbox + (ebase + s * slot_words + tok2)),
                            vals[None, s],
                        )
                    ready = True
                    for s in cutlass.range_constexpr(WORLD):
                        ok = (
                            (vals[0, s] != Uint32(0))
                            & (vals[1, s] != Uint32(0))
                            & (vals[2, s] != Uint32(0))
                            & (vals[3, s] != Uint32(0))
                        )
                        ready = ready & (ok | (rank == s))
                for a in cutlass.range_constexpr(4):
                    w0 = vals[a, 0]
                    if rank == 0:
                        w0 = own[a]
                    lo = _lo(w0)
                    hi = _hi(w0)
                    for s in cutlass.range_constexpr(1, WORLD):
                        ws = vals[a, s]
                        if rank == s:
                            ws = own[a]
                        lo = add_rn(lo, _lo(ws))
                        hi = add_rn(hi, _hi(ws))
                    r = pack_bf16x2(lo, hi)
                    if r == Uint32(0):
                        r = Uint32(0x8000)
                    red4[a] = r
                offb = ebase + rank * slot_words + half + tok2
                for d in cutlass.range_constexpr(WORLD):
                    if rank != d:
                        cute.copy(st_peer, red4, _vec_at(peers[d] + offb))
                cute.copy(
                    st_peer, red4, _vec_at(inbox + offb)
                )  # own hand-off (src = rank slot of my half B)
                for s in cutlass.range_constexpr(WORLD):
                    cute.copy(
                        st, zero, _vec_at(inbox + (ebase + s * slot_words + tok2))
                    )

        if cutlass.const_expr(self.stamps):
            if tid == 0:
                _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 32, _clock64())
                _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 40, _gtimer())
        # 3. per row: gather the 8 owners' reduced vectors, then the stock norm_residual math
        rowv = cute.make_rmem_tensor(cute.make_layout((4, Q)), Uint32)
        srm = cute.make_rmem_tensor(cute.make_layout((4, 2, Q)), Uint32)
        for k3 in cutlass.range(nmine):
            row3 = cta + k3 * G
            tok3 = row3 * SLICE_WORDS + j * 4
            if cutlass.const_expr(self.ssm):
                for q in cutlass.range_constexpr(Q):
                    for e in cutlass.range_constexpr(8):
                        srm[e % 4, e // 4, q] = sbuf[k3 * H + (tid + NT * q) * 8 + e]
            elif cutlass.const_expr(self.spf):
                for q in cutlass.range_constexpr(Q):
                    self._ld_f32(
                        ld, stream_ptr, row3 * H + (tid + NT * q) * 8, srm, q, False
                    )
            done = False
            while not done:
                for q in cutlass.range_constexpr(Q):
                    owner = 2 * q + h
                    cute.copy(
                        ld_peer,
                        _vec_at(inbox + (ebase + owner * slot_words + half + tok3)),
                        rowv[None, q],
                    )
                done = True
                for q in cutlass.range_constexpr(Q):
                    ok = (
                        (rowv[0, q] != Uint32(0))
                        & (rowv[1, q] != Uint32(0))
                        & (rowv[2, q] != Uint32(0))
                        & (rowv[3, q] != Uint32(0))
                    )
                    done = done & ok
            for q in cutlass.range_constexpr(Q):
                owner = 2 * q + h
                cute.copy(
                    st,
                    zero,
                    _vec_at(inbox + (ebase + owner * slot_words + half + tok3)),
                )
            if cutlass.const_expr(self.stamps):
                if (tid == 0) & (k3 == 0):
                    _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 48, _clock64())
                    _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 56, _gtimer())
            if cutlass.const_expr((not self.spf) and (not self.ssm)):
                for q in cutlass.range_constexpr(Q):
                    self._ld_f32(
                        ld, stream_ptr, row3 * H + (tid + NT * q) * 8, srm, q, False
                    )

            x = [[None] * 8 for _ in range(Q)]
            for q in cutlass.range_constexpr(Q):
                for a in cutlass.range_constexpr(4):
                    w = rowv[a, q]
                    x[q][2 * a] = _lo(w)
                    x[q][2 * a + 1] = _hi(w)
            accs = []
            for ks in cutlass.range_constexpr(S):
                acc = Float32(0.0)
                for pp in cutlass.range_constexpr(Q // S):
                    for e in cutlass.range_constexpr(8):
                        acc = fma_rn(x[ks + S * pp][e], x[ks + S * pp][e], acc)
                accs.append(acc)
            post_rstd = self._cta_sum(accs, red, 0, lane, warp, post_eps)
            if cutlass.const_expr(not self.prefetch):
                for q in cutlass.range_constexpr(Q):
                    v3 = tid + NT * q
                    self._ld_f32(ld, alpha_ptr, v3 * 8, al, q, True)
                    self._ld_f32(ld, beta_ptr, v3 * 8, be, q, True)
            ns = [[None] * 8 for _ in range(Q)]
            nsw = cute.make_rmem_tensor(cute.make_layout((4, 2)), Uint32)
            for q in cutlass.range_constexpr(Q):
                for a in cutlass.range_constexpr(4):
                    n0 = mul_rn(x[q][2 * a], post_rstd)
                    n1 = mul_rn(x[q][2 * a + 1], post_rstd)
                    nbw = pack_bf16x2(n0, n1)
                    nb = (_lo(nbw), _hi(nbw))
                    for b in cutlass.range_constexpr(2):
                        e = 2 * a + b
                        sv = u2f(srm[e % 4, e // 4, q])
                        ga = u2f(al[e % 4, e // 4, q])
                        gb = u2f(be[e % 4, e // 4, q])
                        if cutlass.const_expr(self.gate_mode == 0):
                            val = fma_rn(ga, sv, mul_rn(gb, nb[b]))
                        elif cutlass.const_expr(self.gate_mode == 1):
                            val = fma_rn(gb, nb[b], mul_rn(ga, sv))
                        else:
                            val = add_rn(mul_rn(ga, sv), mul_rn(gb, nb[b]))
                        ns[q][e] = val
                        nsw[e % 4, e // 4] = f2u(val)
                v3 = tid + NT * q
                self._st_f32(st, ns_ptr, row3 * H + v3 * 8, nsw)
            accs2 = []
            for ks in cutlass.range_constexpr(S):
                acc = Float32(0.0)
                for pp in cutlass.range_constexpr(Q // S):
                    for e in cutlass.range_constexpr(8):
                        acc = fma_rn(ns[ks + S * pp][e], ns[ks + S * pp][e], acc)
                accs2.append(acc)
            pre_rstd = self._cta_sum(accs2, red, 32, lane, warp, pre_eps)
            if cutlass.const_expr(not self.prefetch):
                for q in cutlass.range_constexpr(Q):
                    cute.copy(ld, _vec_at(prew_ptr + (tid + NT * q) * 4), pw[None, q])
            ow = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            rw = cute.make_rmem_tensor(cute.make_layout((4, 2)), Uint32)
            for q in cutlass.range_constexpr(Q):
                for a in cutlass.range_constexpr(4):
                    wv = pw[a, q]
                    o = []
                    for b in cutlass.range_constexpr(2):
                        e = 2 * a + b
                        vv = mul_rn(ns[q][e], pre_rstd)
                        vv = mul_rn(vv, _lo(wv) if b == 0 else _hi(wv))
                        o.append(vv)
                        rw[e % 4, e // 4] = f2u(vv)
                    ow[a] = pack_bf16x2(o[0], o[1])
                v3 = tid + NT * q
                cute.copy(st, ow, _vec_at(out_ptr + (row3 * ROW_WORDS_BF16 + v3 * 4)))
                if cutlass.const_expr(self.router):
                    self._st_f32(st, router_ptr, row3 * H + v3 * 8, rw)

        # 4. every thread read the epoch before thread 0 commits; one commit per CTA
        if cutlass.const_expr(self.stamps):
            if tid == 0:
                _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 64, _clock64())
                _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 72, _gtimer())
        cute.arch.barrier()
        cute.arch.griddepcontrol_launch_dependents()
        if tid == 0:
            inc = Uint64(1)
            if cta == 0:
                inc = Uint64(1 << 32) - Uint64(G - 1)
            _commit_epoch(counter, inc)


@dsl_user_op
def _nanosleep(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "nanosleep.u32 64;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _bar1(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "bar.sync 1, 256;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class AroWideWS(AroWideKernel):
    """Warp-specialized R1-wide: 512 threads per CTA. Threads 0-255 (comm group) run phases 1-2 for all rows of the
    CTA; threads 256-511 (norm group, the stock 256-thread map emulating the 512-thread tree) run phase 3 row by row
    as each row's reduced slices land (poll with nanosleep backoff), so the HBM-bound norm tail of early rows runs
    under the NVLink transport of later rows. The norm group's CTA reductions use named barrier 1 (256 threads)."""

    def _cta_sum1(self, accs, red, base, lane, warp, eps):
        S = self.roles
        for k in range(S):
            v = accs[k]
            for m in range(5):
                v = add_rn(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> m))
            red[base + warp + 8 * k] = v
        _bar1()
        vals = [red[base + i] for i in range(8 * S)]
        off = 4 * S
        while off >= 1:
            vals = [add_rn(vals[i], vals[i + off]) for i in range(off)]
            off //= 2
        return rsqrt_approx(add_rn(mul_rn(vals[0], INV_H), eps))

    @cute.jit
    def __call__(
        self,
        partial_ptr: cute.Pointer,
        stream_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        ns_ptr: cute.Pointer,
        router_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        beta_ptr: cute.Pointer,
        prew_ptr: cute.Pointer,
        dbg_ptr: cute.Pointer,
        num_rows: Int32,
        post_eps: Float32,
        pre_eps: Float32,
        stream: cuda.CUstream,
        ar,
    ):
        self.kernel(
            partial_ptr,
            stream_ptr,
            out_ptr,
            ns_ptr,
            router_ptr,
            alpha_ptr,
            beta_ptr,
            prew_ptr,
            dbg_ptr,
            num_rows,
            post_eps,
            pre_eps,
            ar,
        ).launch(
            grid=[self.grid, 1, 1],
            block=[2 * NT, 1, 1],
            smem=512,
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        partial_ptr: cute.Pointer,
        stream_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        ns_ptr: cute.Pointer,
        router_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        beta_ptr: cute.Pointer,
        prew_ptr: cute.Pointer,
        dbg_ptr: cute.Pointer,
        num_rows: Int32,
        post_eps: Float32,
        pre_eps: Float32,
        ar,
    ):
        S = self.roles
        peers, counter, rank, slot_words, inbox = ar[0], ar[1], ar[2], ar[3], ar[4]
        tid0 = cute.arch.thread_idx()[0]
        grp = (
            tid0 // NT
        )  # 0: comm group (RS push + owner reduce), 1: norm group (gather + norm tail)
        tid = tid0 % NT
        cta = cute.arch.block_idx()[0]
        G = cute.arch.grid_dim()[0]
        h = tid // 128
        j = tid % 128
        lane = tid % 32
        warp = tid // 32
        half = slot_words // 2

        smem = utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        zl = 32 - 8 * self.roles
        red[8 * self.roles + tid % zl] = Float32(0.0)
        red[32 + 8 * self.roles + tid % zl] = Float32(0.0)

        ld = _atom(cute.nvgpu.CopyUniversalOp())
        st = _atom(
            cute.nvgpu.CopyR2GOp(),
            cute.nvgpu.MemoryOrder.WEAK,
            cute.nvgpu.MemoryScope.CTA,
        )
        st_peer = _atom(
            cute.nvgpu.CopyR2GOp(),
            cute.nvgpu.MemoryOrder.RELAXED,
            cute.nvgpu.MemoryScope.SYS,
        )
        ld_peer = _atom(
            cute.nvgpu.CopyG2ROp(),
            cute.nvgpu.MemoryOrder.RELAXED,
            cute.nvgpu.MemoryScope.SYS,
        )

        # gate / pre-norm weights are column constants: one load per CTA serves every row
        al = cute.make_rmem_tensor(cute.make_layout((4, 2, Q)), Uint32)
        be = cute.make_rmem_tensor(cute.make_layout((4, 2, Q)), Uint32)
        pw = cute.make_rmem_tensor(cute.make_layout((4, Q)), Uint32)
        if cutlass.const_expr(self.prefetch):
            for q0 in cutlass.range_constexpr(Q):
                v0 = tid + NT * q0
                self._ld_f32(ld, alpha_ptr, v0 * 8, al, q0, True)
                self._ld_f32(ld, beta_ptr, v0 * 8, be, q0, True)
                cute.copy(ld, _vec_at(prew_ptr + v0 * 4), pw[None, q0])

        phase = cute.make_tensor(counter, cute.make_layout((2,)))
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.stamps):
            if tid0 == 0:
                _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 0, _clock64())
                _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 8, _gtimer())
        epoch = phase[1] & Uint32(1)
        ebase = Int32(epoch) * WORLD * slot_words
        nmine = (num_rows - cta + G - 1) // G

        zero = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        zero.fill(0)
        if grp == 0:
            # 1. reduce-scatter push of every row of this CTA
            part = cute.make_rmem_tensor(cute.make_layout((4, Q)), Uint32)
            pk = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            for k in cutlass.range(nmine):
                row1 = cta + k * G
                tok1 = row1 * SLICE_WORDS + j * 4
                for q in cutlass.range_constexpr(Q):
                    cute.copy(
                        ld,
                        _vec_at(
                            partial_ptr + (row1 * ROW_WORDS_BF16 + (tid + NT * q) * 4)
                        ),
                        part[None, q],
                    )
                for q in cutlass.range_constexpr(Q):
                    owner = 2 * q + h
                    if owner != rank:
                        for a in cutlass.range_constexpr(4):
                            w = part[a, q]
                            if w == Uint32(0):
                                w = Uint32(0x8000)
                            pk[a] = w
                        off = ebase + rank * slot_words + tok1
                        for d in cutlass.range_constexpr(WORLD):
                            if owner == d:
                                cute.copy(st_peer, pk, _vec_at(peers[d] + off))

            if cutlass.const_expr(self.stamps):
                if tid0 == 0:
                    _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 16, _clock64())
                    _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 24, _gtimer())
            # 2. owner reduce, rows in pairs (thread half h takes row 2 p + h of this CTA)
            vals = cute.make_rmem_tensor(cute.make_layout((4, WORLD)), Uint32)
            own = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            red4 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            for p in cutlass.range((nmine + 1) // 2):
                k2 = 2 * p + h
                if k2 < nmine:
                    row2 = cta + k2 * G
                    tok2 = row2 * SLICE_WORDS + j * 4
                    cute.copy(
                        ld,
                        _vec_at(
                            partial_ptr + (row2 * ROW_WORDS_BF16 + (128 * rank + j) * 4)
                        ),
                        own,
                    )
                    ready = False
                    while not ready:
                        for s in cutlass.range_constexpr(WORLD):
                            cute.copy(
                                ld_peer,
                                _vec_at(inbox + (ebase + s * slot_words + tok2)),
                                vals[None, s],
                            )
                        ready = True
                        for s in cutlass.range_constexpr(WORLD):
                            ok = (
                                (vals[0, s] != Uint32(0))
                                & (vals[1, s] != Uint32(0))
                                & (vals[2, s] != Uint32(0))
                                & (vals[3, s] != Uint32(0))
                            )
                            ready = ready & (ok | (rank == s))
                    for a in cutlass.range_constexpr(4):
                        w0 = vals[a, 0]
                        if rank == 0:
                            w0 = own[a]
                        lo = _lo(w0)
                        hi = _hi(w0)
                        for s in cutlass.range_constexpr(1, WORLD):
                            ws = vals[a, s]
                            if rank == s:
                                ws = own[a]
                            lo = add_rn(lo, _lo(ws))
                            hi = add_rn(hi, _hi(ws))
                        r = pack_bf16x2(lo, hi)
                        if r == Uint32(0):
                            r = Uint32(0x8000)
                        red4[a] = r
                    offb = ebase + rank * slot_words + half + tok2
                    for d in cutlass.range_constexpr(WORLD):
                        if rank != d:
                            cute.copy(st_peer, red4, _vec_at(peers[d] + offb))
                    cute.copy(
                        st_peer, red4, _vec_at(inbox + offb)
                    )  # own hand-off (src = rank slot of my half B)
                    for s in cutlass.range_constexpr(WORLD):
                        cute.copy(
                            st, zero, _vec_at(inbox + (ebase + s * slot_words + tok2))
                        )

            if cutlass.const_expr(self.stamps):
                if tid0 == 0:
                    _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 32, _clock64())
                    _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 40, _gtimer())
        else:
            # 3. per row: gather the 8 owners' reduced vectors, then the stock norm_residual math
            rowv = cute.make_rmem_tensor(cute.make_layout((4, Q)), Uint32)
            srm = cute.make_rmem_tensor(cute.make_layout((4, 2, Q)), Uint32)
            for k3 in cutlass.range(nmine):
                row3 = cta + k3 * G
                tok3 = row3 * SLICE_WORDS + j * 4
                if cutlass.const_expr(self.spf):
                    for q in cutlass.range_constexpr(Q):
                        self._ld_f32(
                            ld, stream_ptr, row3 * H + (tid + NT * q) * 8, srm, q, False
                        )
                done = False
                while not done:
                    for q in cutlass.range_constexpr(Q):
                        owner = 2 * q + h
                        cute.copy(
                            ld_peer,
                            _vec_at(inbox + (ebase + owner * slot_words + half + tok3)),
                            rowv[None, q],
                        )
                    done = True
                    for q in cutlass.range_constexpr(Q):
                        ok = (
                            (rowv[0, q] != Uint32(0))
                            & (rowv[1, q] != Uint32(0))
                            & (rowv[2, q] != Uint32(0))
                            & (rowv[3, q] != Uint32(0))
                        )
                        done = done & ok
                    if not done:
                        _nanosleep()
                for q in cutlass.range_constexpr(Q):
                    owner = 2 * q + h
                    cute.copy(
                        st,
                        zero,
                        _vec_at(inbox + (ebase + owner * slot_words + half + tok3)),
                    )
                if cutlass.const_expr(self.stamps):
                    if (tid0 == 256) & (k3 == 0):
                        _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 48, _clock64())
                        _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 56, _gtimer())
                if cutlass.const_expr(not self.spf):
                    for q in cutlass.range_constexpr(Q):
                        self._ld_f32(
                            ld, stream_ptr, row3 * H + (tid + NT * q) * 8, srm, q, False
                        )

                x = [[None] * 8 for _ in range(Q)]
                for q in cutlass.range_constexpr(Q):
                    for a in cutlass.range_constexpr(4):
                        w = rowv[a, q]
                        x[q][2 * a] = _lo(w)
                        x[q][2 * a + 1] = _hi(w)
                accs = []
                for ks in cutlass.range_constexpr(S):
                    acc = Float32(0.0)
                    for pp in cutlass.range_constexpr(Q // S):
                        for e in cutlass.range_constexpr(8):
                            acc = fma_rn(x[ks + S * pp][e], x[ks + S * pp][e], acc)
                    accs.append(acc)
                post_rstd = self._cta_sum1(accs, red, 0, lane, warp, post_eps)
                if cutlass.const_expr(not self.prefetch):
                    for q in cutlass.range_constexpr(Q):
                        v3 = tid + NT * q
                        self._ld_f32(ld, alpha_ptr, v3 * 8, al, q, True)
                        self._ld_f32(ld, beta_ptr, v3 * 8, be, q, True)
                ns = [[None] * 8 for _ in range(Q)]
                nsw = cute.make_rmem_tensor(cute.make_layout((4, 2)), Uint32)
                for q in cutlass.range_constexpr(Q):
                    for a in cutlass.range_constexpr(4):
                        n0 = mul_rn(x[q][2 * a], post_rstd)
                        n1 = mul_rn(x[q][2 * a + 1], post_rstd)
                        nbw = pack_bf16x2(n0, n1)
                        nb = (_lo(nbw), _hi(nbw))
                        for b in cutlass.range_constexpr(2):
                            e = 2 * a + b
                            sv = u2f(srm[e % 4, e // 4, q])
                            ga = u2f(al[e % 4, e // 4, q])
                            gb = u2f(be[e % 4, e // 4, q])
                            if cutlass.const_expr(self.gate_mode == 0):
                                val = fma_rn(ga, sv, mul_rn(gb, nb[b]))
                            elif cutlass.const_expr(self.gate_mode == 1):
                                val = fma_rn(gb, nb[b], mul_rn(ga, sv))
                            else:
                                val = add_rn(mul_rn(ga, sv), mul_rn(gb, nb[b]))
                            ns[q][e] = val
                            nsw[e % 4, e // 4] = f2u(val)
                    v3 = tid + NT * q
                    self._st_f32(st, ns_ptr, row3 * H + v3 * 8, nsw)
                accs2 = []
                for ks in cutlass.range_constexpr(S):
                    acc = Float32(0.0)
                    for pp in cutlass.range_constexpr(Q // S):
                        for e in cutlass.range_constexpr(8):
                            acc = fma_rn(ns[ks + S * pp][e], ns[ks + S * pp][e], acc)
                    accs2.append(acc)
                pre_rstd = self._cta_sum1(accs2, red, 32, lane, warp, pre_eps)
                if cutlass.const_expr(not self.prefetch):
                    for q in cutlass.range_constexpr(Q):
                        cute.copy(
                            ld, _vec_at(prew_ptr + (tid + NT * q) * 4), pw[None, q]
                        )
                ow = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
                rw = cute.make_rmem_tensor(cute.make_layout((4, 2)), Uint32)
                for q in cutlass.range_constexpr(Q):
                    for a in cutlass.range_constexpr(4):
                        wv = pw[a, q]
                        o = []
                        for b in cutlass.range_constexpr(2):
                            e = 2 * a + b
                            vv = mul_rn(ns[q][e], pre_rstd)
                            vv = mul_rn(vv, _lo(wv) if b == 0 else _hi(wv))
                            o.append(vv)
                            rw[e % 4, e // 4] = f2u(vv)
                        ow[a] = pack_bf16x2(o[0], o[1])
                    v3 = tid + NT * q
                    cute.copy(
                        st, ow, _vec_at(out_ptr + (row3 * ROW_WORDS_BF16 + v3 * 4))
                    )
                    if cutlass.const_expr(self.router):
                        self._st_f32(st, router_ptr, row3 * H + v3 * 8, rw)

        # 4. every thread read the epoch before thread 0 commits; one commit per CTA
        if cutlass.const_expr(self.stamps):
            if tid0 == 256:
                _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 64, _clock64())
                _st_u64(dbg_ptr.toint() + Int64(cta) * 128 + 72, _gtimer())
        cute.arch.barrier()
        cute.arch.griddepcontrol_launch_dependents()
        if tid == 0:
            inc = Uint64(1)
            if cta == 0:
                inc = Uint64(1 << 32) - Uint64(G - 1)
            _commit_epoch(counter, inc)


_CACHE = {}


def compile_arow(
    grid,
    roles=2,
    prefetch=False,
    gate_mode=0,
    min_blocks=1,
    w256=True,
    tree=True,
    spf=True,
    wsp=False,
    stamps=False,
    ssm=False,
):
    import torch

    key = (
        grid,
        roles,
        prefetch,
        gate_mode,
        min_blocks,
        w256,
        tree,
        spf,
        wsp,
        stamps,
        ssm,
    )
    if key not in _CACHE:
        p = A._ptr_args()
        ar = (
            tuple(p(Uint32) for _ in range(WORLD)),
            p(Uint32),
            Int32(0),
            Int32(1),
            p(Uint32),
        )
        k = (AroWideWS if wsp else AroWideKernel)(
            grid,
            roles,
            prefetch,
            gate_mode,
            min_blocks,
            w256,
            tree,
            True,
            True,
            spf,
            stamps,
            *(() if wsp else (ssm,)),
        )
        st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        _CACHE[key] = cute.compile(
            k,
            p(Uint32),
            p(Uint32),
            p(Uint32),
            p(Uint32),
            p(Uint32),
            p(Uint32),
            p(Uint32),
            p(Uint32),
            p(Uint32),
            Int32(1),
            Float32(1e-6),
            Float32(1e-6),
            st,
            ar,
            options="--enable-tvm-ffi",
        )
    return _CACHE[key]


launch = A.aro_launch  # same argument list (partial, stream, out, new_stream, router, alpha, beta, pre_w, eps...)
