# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""ARFUSE-8 aro8 = aro7 + NVLS liveness guard (owner / gather polls bounded by a %globaltimer timeout, launch arg
tmo_us; expiry proceeds and counts into a host-mapped pinned u32 counter: [0] owner, [1] gather; variant ":ng" =
no guard). ARFUSE-7 aro7 = aro6 + NVLS variants "nvls" / "nvlsnn" (multimem.ld_reduce polled to no-NaN = Lamport
readiness, multimem.st gather; see AroKernel.__init__). ARFUSE-6 aro6 = hop2aro aro.py + prefetch=2 (weights staged in smem by cp.async before the PDL wait).
FXT-2 AR-o (A): the TP8 o_proj all-reduce (2-shot push over the CustomAllReduceV2 push plane) fused with the
Muse Spark attention boundary (post-norm -> channel-wise gated residual -> pre-norm, bf16 output + fp32 router copy).

CuTe DSL; the Lamport ld/st are CuTe copy atoms with relaxed / sys memory order (the same atoms as the stock
muse_spark_moe_finalize_all_reduce_cutedsl two-shot), and every arithmetic op of the norm is explicit PTX
(fma.rn / mul.rn / add.rn / rsqrt.approx / cvt.rn.bf16x2), so the code generator cannot contract or reorder it.

Grid: one CTA of 256 threads per row (token). Thread t holds the row's 16 B vectors v = t + 256 q (q = 0..3), the
stock norm_residual thread map. Ownership is by column slice: rank o owns vectors [128 o, 128 o + 128) of every row,
so the owner of thread t's vector q is 2 q + t // 128, and the threads with t // 128 == rank % 2 reduce this rank's
slice of their own row. Per row:
  1. RS: every vector whose owner is another rank goes (remapped: a +0 word becomes 0x8000) to slot
     (dst = owner, src = rank) half A.
  2. reduce (threads holding the owned slice): poll the 7 peers' half-A words, fp32 sum in rank order 0..7 with the
     own partial raw, one bf16 rounding, remap, store to slot (dst = peer, src = rank) half B of all 7 peers, re-arm
     half A. Bit-identical to all_reduce_2shot_push (same per-element sum, rounding and remap; only which rank
     owns an element differs).
  3. gather: poll slot (dst = rank, src = owner) half B for the other vectors, re-arm it.
  4. the stock muse_spark_norm_residual_kernel math (single-CTA path) in its thread map: per-thread fma chain in
     stock order, warp xor butterfly 16..1, cross-warp butterfly over the per-warp sums. `roles` = 2 emulates the
     512-thread stock launch (M >= 192): each thread carries stock threads t and t + 256 as two chains.
  5. barrier, PDL trigger, one epoch commit per CTA (the plane's shared EpochCounter; 2^32 in total per launch).
Every CTA of every rank must be co-resident: M <= num_sm at 1 CTA/SM, M <= 2 num_sm with min_blocks = 2.
Slot layout (u32 words): slot (dst, src) = peers[dst] + epoch * W * slot_words + src * slot_words; half A at
[0, half) holds src's partial of dst's slice, half B at [half, slot_words) holds src's reduced slice; token row at
row * 512 + j * 4 (j = vector inside the slice). Needs M * 512 <= slot_words / 2.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

H = 8192
WORLD = 8
NT = 256
Q = H // 8 // NT  # 4 vectors of 8 elements per thread
SLICE_VECS = H // 8 // WORLD  # 128
SLICE_WORDS = SLICE_VECS * 4  # 512
ROW_WORDS_BF16 = H // 2
INV_H = 1.0 / H  # 2^-13: x * 2^-13 == x / 8192 exactly (no FTZ)


def _asm(ret_ty, tmpl, cons, vals, loc, ip):
    return llvm.inline_asm(
        ret_ty,
        [v.ir_value(loc=loc, ip=ip) for v in vals],
        tmpl,
        cons,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def fma_rn(a, b, c, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [Float32(a), Float32(b), Float32(c)],
            loc,
            ip,
        )
    )


@dsl_user_op
def mul_rn(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [Float32(a), Float32(b)],
            loc,
            ip,
        )
    )


@dsl_user_op
def add_rn(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [Float32(a), Float32(b)],
            loc,
            ip,
        )
    )


@dsl_user_op
def rsqrt_approx(a, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), "rsqrt.approx.f32 $0, $1;", "=f,f", [Float32(a)], loc, ip)
    )


@dsl_user_op
def u2f(x, *, loc=None, ip=None):
    return Float32(_asm(T.f32(), "mov.b32 $0, $1;", "=f,r", [Uint32(x)], loc, ip))


@dsl_user_op
def f2u(x, *, loc=None, ip=None):
    return Uint32(_asm(T.i32(), "mov.b32 $0, $1;", "=r,f", [Float32(x)], loc, ip))


@dsl_user_op
def pack_bf16x2(lo, hi, *, loc=None, ip=None):
    """cvt.rn.bf16x2.f32 d, a, b puts a in the upper half: (lo, hi) -> lo in bits 0..15 (__float22bfloat162_rn)."""
    return Uint32(
        _asm(
            T.i32(),
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            [Float32(lo), Float32(hi)],
            loc,
            ip,
        )
    )


@dsl_user_op
def _commit_epoch(ptr, value, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [ptr.toint(loc=loc, ip=ip).ir_value(), value.ir_value(loc=loc, ip=ip)],
        "red.relaxed.gpu.global.add.u64 [$0], $1;",
        "l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _clock64(*, loc=None, ip=None):
    return Uint64(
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


@dsl_user_op
def _gtimer(*, loc=None, ip=None):
    return Uint64(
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
def _red_sys_u32(addr, val, *, loc=None, ip=None):
    """ARFUSE-8: red.relaxed.sys.global.add.u32 (host-mapped pinned counter; liveness-guard expiry only)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "red.relaxed.sys.global.add.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _st_u64(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.global.u64 [$0], $1;",
        "l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def st256(addr, w, *, loc=None, ip=None):
    """st.global.v8.b32 (one 256-bit access; sm_100+): addr is an Int64 byte address, w 8 Uint32 words."""
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)]
        + [Uint32(x).ir_value(loc=loc, ip=ip) for x in w],
        "st.global.v8.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "l,r,r,r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def ld256(addr, pure=False, *, loc=None, ip=None):
    """ld.global.v8.b32 -> 8 Uint32. pure=True only for launch-constant data (weights): it may be hoisted."""
    sty = llvm.StructType.get_literal([T.i32()] * 8)
    r = llvm.inline_asm(
        sty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l" + ("" if pure else ",~{memory}"),
        has_side_effects=not pure,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(8)
    ]


@dsl_user_op
def cp_async16(saddr, gaddr, *, loc=None, ip=None):
    """cp.async.cg.shared.global 16 B (LDGSTS, L2 only): saddr Int32 shared byte address, gaddr Int64."""
    llvm.inline_asm(
        None,
        [Int32(saddr).ir_value(loc=loc, ip=ip), Int64(gaddr).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_commit(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_wait_all(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "cp.async.wait_all;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lds128(saddr, *, loc=None, ip=None):
    """ld.shared.v4.b32 -> 4 Uint32 (ordered after cp_async_wait_all: side effects + memory clobber)."""
    sty = llvm.StructType.get_literal([T.i32()] * 4)
    r = llvm.inline_asm(
        sty,
        [Int32(saddr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4)
    ]


WSM_WORDS = 2 * H + H // 2  # alpha fp32 + beta fp32 + pre weight bf16 = 80 KB
ROW_WORDS = H // 2  # one bf16 row = 4096 u32 words


@dsl_user_op
def mm_ldred(addr, *, loc=None, ip=None):
    """ARFUSE-7: multimem.ld_reduce .add .acc::f32 of 8 bf16 (16 B) at a multicast VA -> 4 Uint32 (bf16x2 words).
    The switch reads the 8 ranks' copies, sums in fp32 (order unspecified: Q2) and rounds once to bf16."""
    sty = llvm.StructType.get_literal([T.i32()] * 4)
    r = llvm.inline_asm(
        sty,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def mm_st(addr, w, *, loc=None, ip=None):
    """ARFUSE-7: multimem.st 16 B (4 words) to every rank's copy at a multicast VA (one 16-B packet per rank)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Uint32(x).ir_value(loc=loc, ip=ip) for x in w],
        "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st128_sys(addr, w, *, loc=None, ip=None):
    """st.relaxed.sys.global.v4.b32 (local UC view of the NVLS buffer; read by the switch)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Uint32(x).ir_value(loc=loc, ip=ip) for x in w],
        "st.relaxed.sys.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld128_sys(addr, *, loc=None, ip=None):
    """ld.relaxed.sys.global.v4.b32 (Lamport poll of the local gather copy)."""
    sty = llvm.StructType.get_literal([T.i32()] * 4)
    r = llvm.inline_asm(
        sty,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(4)
    ]


def _nan_free(w):
    """True iff neither bf16 half of word w is a NaN ((x & 0x7fff) > 0x7f80)."""
    return ((w & Uint32(0x7FFF)) <= Uint32(0x7F80)) & (
        ((w >> Uint32(16)) & Uint32(0x7FFF)) <= Uint32(0x7F80)
    )


@dsl_user_op
def _nanosleep(ns: int, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        f"nanosleep.u32 {int(ns)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _l2_prefetch(gaddr, nbytes, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(gaddr).ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _lo(w):
    return u2f(w << Uint32(16))


def _hi(w):
    return u2f(w & Uint32(0xFFFF0000))


def _atom(op, order=None, scope=None):
    if order is None:
        return cute.make_copy_atom(op, Uint32, num_bits_per_copy=128)
    return cute.make_copy_atom(
        op, Uint32, num_bits_per_copy=128, memory_order=order, memory_scope=scope
    )


@cute.jit
def _vec_at(ptr):
    return cute.make_tensor(ptr.align(min_align=16), cute.make_layout((4,)))


class AroKernel:
    """roles: 1 = stock 256-thread norm tree (M < 192), 2 = stock 512-thread tree (M >= 192).
    prefetch: load alpha / beta / pre_w into registers before the PDL wait (stock does at M < 192).
    gate_mode: new_s = ga*s + gb*nb as 0 fma(ga, s, gb*nb), 1 fma(gb, nb, ga*s), 2 mul, mul, add."""

    def __init__(
        self,
        roles=1,
        prefetch=True,
        gate_mode=0,
        router=True,
        use_pdl=True,
        min_blocks=1,
        early_trigger=False,
        stamps=False,
        variant="full",
        w256=False,
        tree=False,
    ):
        """w256: fp32 tensors (stream, alpha, beta, new_stream, router) as 256-bit ld/st.global.v8 (the stock
        kMaxVecBytes = 32 path on sm_100+) instead of two 128-bit halves.
        stamps: thread 0 of each CTA writes 8 (clock64, globaltimer) pairs to dbg[row]; variant: "full",
        "nonorm" (all-reduce only: the reduced row goes to out), "nocomm" (norm of the local partial only)."""
        self.stamps, self.variant, self.w256, self.tree = stamps, variant, w256, tree
        # ARFUSE-7: "nvls" / "nvlsnn" = NVLS transport (own partial -> local UC copy, owner multimem.ld_reduce polled
        # until no NaN lane = Lamport readiness, multimem.st of the reduced slice, local Lamport gather); nn = nonorm.
        # ":pp" suffix = two ld_reduce polls in flight per owner thread.
        self.nvls = self.variant.startswith("nvls")
        self.ng = ":ng" in self.variant  # ARFUSE-8: no liveness guard (aro7 behaviour)
        self.pp = ":pp" in self.variant
        # ":nw" = no PDL wait before the transport: the o GEMM writes its output straight into P(epoch) (NaN-armed),
        # readiness is the data itself; griddepcontrol.wait after the gather (":nw0" = never). Epoch = launch arg.
        self.nw0 = ":nw0" in self.variant
        self.nw = ":nw" in self.variant
        # ":nws" = nw with the wait right after the owner's multimem.st, and the fp32 stream (residual) loaded after
        # it (everything read from a predecessor kernel is read after griddepcontrol.wait; only P is polled early)
        self.nws = ":nws" in self.variant
        if self.nvls:
            self.variant = (
                "nonorm" if self.variant.split(":")[0] == "nvlsnn" else "full"
            )
        self.poll_ns = 0  # ARFUSE-6: variant "<v>:ns<N>" = nanosleep N ns between unready polls (owner + gather)
        self.l2pf = 0  # ARFUSE-6: variant "<v>:l2pf<K>" = thread 0 of CTA r issues one cp.async.bulk.prefetch.L2 of
        # chunk r of ar[5] (ar[6] bytes) at point K (1 = before the PDL wait, 2 = after the RS push, 3 = after the owner)
        if ":l2pf" in self.variant:
            self.variant, k_ = self.variant.split(":l2pf")
            self.l2pf = int(k_)
        if ":ns" in self.variant:
            self.variant, ns_ = self.variant.split(":ns")
            self.poll_ns = int(ns_)
        assert roles in (1, 2) and gate_mode in (0, 1, 2)
        # ARFUSE-6: pfm 2/3/4 = weights staged in smem by cp.async issued before the PDL wait / after the RS push /
        # after the owner reduce; read back from smem in the tail
        self.pfm = (
            prefetch
            if (
                isinstance(prefetch, int)
                and not isinstance(prefetch, bool)
                and prefetch >= 2
            )
            else int(bool(prefetch))
        )
        prefetch = self.pfm == 1
        self.roles, self.prefetch, self.gate_mode = roles, prefetch, gate_mode
        self.router, self.use_pdl, self.min_blocks, self.early_trigger = (
            router,
            use_pdl,
            min_blocks,
            early_trigger,
        )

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
            post_eps,
            pre_eps,
            ar,
        ).launch(
            grid=[num_rows, 1, 1],
            block=[NT, 1, 1],
            smem=512 if self.pfm < 2 else 512 + 4 * WSM_WORDS + 256,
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
        post_eps: Float32,
        pre_eps: Float32,
        ar,
    ):
        S = self.roles
        dbase = dbg_ptr.toint() + Int64(cute.arch.block_idx()[0]) * 128
        if cutlass.const_expr(self.stamps):
            self._stamp(dbase, 0)
        peers, counter, rank, slot_words, inbox = ar[0], ar[1], ar[2], ar[3], ar[4]
        l2p, l2c = ar[5], ar[6]
        nv_uc, nv_mc, nv_rows, nv_ep = ar[7], ar[8], ar[9], ar[10]
        hflag, tmo_us = (
            ar[11],
            ar[12],
        )  # ARFUSE-8 liveness guard: host-mapped counter, timeout (us; 0 = unbounded)
        tlim = Uint64(tmo_us) * Uint64(1000)
        gon = (
            tmo_us > Int32(0)
        )  # nv_ep >= 0: epoch from the launch; ARFUSE-7: NVLS buffer local UC / multicast VA, rows per region
        tid = cute.arch.thread_idx()[0]
        row = cute.arch.block_idx()[0]
        h = tid // 128
        j = tid % 128
        lane = tid % 32
        warp = tid // 32
        half = slot_words // 2

        smem = utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=16)
        if cutlass.const_expr(self.pfm >= 2):
            wsm = smem.allocate_tensor(
                Uint32, cute.make_layout((WSM_WORDS,)), byte_alignment=128
            )
            sb = wsm.iterator.toint()
        # entries [8 S, 32) of both reduction areas are the zero lanes of the cross-warp butterfly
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

        # gate / pre-norm weights are fixed: load them before the PDL wait
        al = cute.make_rmem_tensor(cute.make_layout((4, 2, Q)), Uint32)
        be = cute.make_rmem_tensor(cute.make_layout((4, 2, Q)), Uint32)
        pw = cute.make_rmem_tensor(cute.make_layout((4, Q)), Uint32)
        if cutlass.const_expr(self.prefetch):
            for q in cutlass.range_constexpr(Q):
                v = tid + NT * q
                self._ld_f32(ld, alpha_ptr, v * 8, al, q, True)
                self._ld_f32(ld, beta_ptr, v * 8, be, q, True)
                cute.copy(ld, _vec_at(prew_ptr + v * 4), pw[None, q])

        if cutlass.const_expr(self.pfm == 2):
            self._wsm_issue(sb, tid, alpha_ptr, beta_ptr, prew_ptr)
        if cutlass.const_expr(self.l2pf == 1):
            if tid == 0:
                if l2c > 0:
                    _l2_prefetch(l2p.toint() + Int64(row) * Int64(l2c), l2c)
        phase = cute.make_tensor(counter, cute.make_layout((2,)))
        if cutlass.const_expr(self.use_pdl and not self.nw):
            cute.arch.griddepcontrol_wait()
        epoch = phase[1] & Uint32(1)
        if nv_ep >= Int32(0):
            epoch = Uint32(nv_ep)
        if cutlass.const_expr(self.stamps):
            self._stamp(dbase, 1)
        ebase = Int32(epoch) * WORLD * slot_words
        tok = row * SLICE_WORDS + j * 4  # this thread's word inside a slice of this row

        part = cute.make_rmem_tensor(cute.make_layout((4, Q)), Uint32)
        if cutlass.const_expr(not self.nw):
            for q in cutlass.range_constexpr(Q):
                cute.copy(
                    ld,
                    _vec_at(partial_ptr + (row * ROW_WORDS_BF16 + (tid + NT * q) * 4)),
                    part[None, q],
                )
        srm = cute.make_rmem_tensor(cute.make_layout((4, 2, Q)), Uint32)
        if cutlass.const_expr(not self.nws):
            for q in cutlass.range_constexpr(Q):
                self._ld_f32(
                    ld, stream_ptr, row * H + (tid + NT * q) * 8, srm, q, False
                )

        # 1. reduce-scatter push
        nocomm = cutlass.const_expr(self.variant == "nocomm")
        pk = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        if cutlass.const_expr(self.nvls):
            # ARFUSE-7 NVLS: P(e, row) and G(e, row) regions of the multicast-bound buffer (u32 words)
            ep_words = Int64(nv_rows) * Int64(2 * ROW_WORDS)
            p_row = Int64(epoch) * ep_words + Int64(row) * Int64(ROW_WORDS)
            g_row = p_row + Int64(nv_rows) * Int64(ROW_WORDS)
            ucb = nv_uc.toint()
            mcb = nv_mc.toint()
            # own partial -> local UC copy (all 4 vectors: the switch reads every rank's copy, own included);
            # with ":nw" the o GEMM already wrote it there
            for q in cutlass.range_constexpr(Q if not self.nw else 0):
                st128_sys(
                    ucb + (p_row + Int64((tid + NT * q) * 4)) * Int64(4),
                    [part[0, q], part[1, q], part[2, q], part[3, q]],
                )
        if cutlass.const_expr(not nocomm and not self.nvls):
            for q in cutlass.range_constexpr(Q):
                owner = 2 * q + h
                if owner != rank:
                    for a in cutlass.range_constexpr(4):
                        w = part[a, q]
                        if w == Uint32(0):
                            w = Uint32(0x8000)
                        pk[a] = w
                    off = ebase + rank * slot_words + tok
                    for d in cutlass.range_constexpr(WORLD):
                        if owner == d:
                            cute.copy(st_peer, pk, _vec_at(peers[d] + off))
        if cutlass.const_expr(self.l2pf == 2):
            if tid == 0:
                if l2c > 0:
                    _l2_prefetch(l2p.toint() + Int64(row) * Int64(l2c), l2c)
        if cutlass.const_expr(self.pfm == 3):
            self._wsm_issue(sb, tid, alpha_ptr, beta_ptr, prew_ptr)
        if cutlass.const_expr(self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()

        rowv = cute.make_rmem_tensor(cute.make_layout((4, Q)), Uint32)
        zero = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        zero.fill(0)
        if cutlass.const_expr(self.stamps):
            self._stamp(dbase, 2)
        if cutlass.const_expr(nocomm):
            for q in cutlass.range_constexpr(Q):
                for a in cutlass.range_constexpr(4):
                    rowv[a, q] = part[a, q]

        # 2'. ARFUSE-7 NVLS owner: poll multimem.ld_reduce of the owned vector until no lane is NaN (every rank's
        # copy is re-armed to NaN after use, and NaN + x = NaN in the switch's fp32 sum), then multimem.st the
        # reduced vector (a +0 word -> 0x8000, as the push form) into every rank's G copy
        if cutlass.const_expr(self.nvls):
            if h == rank % 2:
                for q in cutlass.range_constexpr(Q):
                    if 2 * q + h == rank:
                        va = mcb + (p_row + Int64((tid + NT * q) * 4)) * Int64(4)
                        ready = False
                        rr = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
                        spins = Int32(0)
                        if cutlass.const_expr(not self.pp and self.ng):
                            while not ready:
                                w = mm_ldred(va)
                                for a in cutlass.range_constexpr(4):
                                    rr[a] = w[a]
                                spins = spins + 1
                                ready = (
                                    _nan_free(rr[0])
                                    & _nan_free(rr[1])
                                    & _nan_free(rr[2])
                                    & _nan_free(rr[3])
                                ) | (
                                    spins > Int32(1 << 24)
                                )  # deadlock guard (a real NaN partial)
                        if cutlass.const_expr(not self.pp and not self.ng):
                            # ARFUSE-8 liveness guard: bounded by %globaltimer (read after each poll issue; the poll's
                            # round trip hides it), expiry -> proceed + count (a NaN partial or a rank > tmo late)
                            t0 = _gtimer()
                            while not ready:
                                w = mm_ldred(va)
                                late = gon & ((_gtimer() - t0) > tlim)
                                for a in cutlass.range_constexpr(4):
                                    rr[a] = w[a]
                                ready = (
                                    _nan_free(rr[0])
                                    & _nan_free(rr[1])
                                    & _nan_free(rr[2])
                                    & _nan_free(rr[3])
                                ) | late
                            if not (
                                _nan_free(rr[0])
                                & _nan_free(rr[1])
                                & _nan_free(rr[2])
                                & _nan_free(rr[3])
                            ):
                                _red_sys_u32(hflag.toint(), Uint32(1))
                        if cutlass.const_expr(self.pp):
                            # two polls in flight: issue the next before checking the older one
                            wb = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
                            w = mm_ldred(va)
                            for a in cutlass.range_constexpr(4):
                                rr[a] = w[a]
                            while not ready:
                                w2 = mm_ldred(va)
                                for a in cutlass.range_constexpr(4):
                                    wb[a] = w2[a]
                                spins = spins + 1
                                ready = (
                                    _nan_free(rr[0])
                                    & _nan_free(rr[1])
                                    & _nan_free(rr[2])
                                    & _nan_free(rr[3])
                                ) | (spins > Int32(1 << 24))
                                if not ready:
                                    w3 = mm_ldred(va)
                                    ready = (
                                        _nan_free(wb[0])
                                        & _nan_free(wb[1])
                                        & _nan_free(wb[2])
                                        & _nan_free(wb[3])
                                    )
                                    for a in cutlass.range_constexpr(4):
                                        rr[a] = wb[a]
                                    if not ready:
                                        for a in cutlass.range_constexpr(4):
                                            rr[a] = w3[a]
                        for a in cutlass.range_constexpr(4):
                            r = rr[a]
                            if r == Uint32(0):
                                r = Uint32(0x8000)
                            rowv[a, q] = r
                        mm_st(
                            mcb + (g_row + Int64((tid + NT * q) * 4)) * Int64(4),
                            [rowv[0, q], rowv[1, q], rowv[2, q], rowv[3, q]],
                        )
        # 2. owner reduce of this row's owned slice (threads with h == rank % 2, vector q == rank // 2)
        if cutlass.const_expr(not nocomm and not self.nvls):
            if h == rank % 2:
                vals = cute.make_rmem_tensor(cute.make_layout((4, WORLD)), Uint32)
                for q in cutlass.range_constexpr(Q):
                    if 2 * q + h == rank:
                        ready = False
                        while not ready:
                            for s in cutlass.range_constexpr(WORLD):
                                cute.copy(
                                    ld_peer,
                                    _vec_at(inbox + (ebase + s * slot_words + tok)),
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
                            if cutlass.const_expr(self.poll_ns > 0):
                                if not ready:
                                    _nanosleep(self.poll_ns)
                        for a in cutlass.range_constexpr(4):
                            w0 = vals[a, 0]
                            if rank == 0:
                                w0 = part[a, q]
                            lo = _lo(w0)
                            hi = _hi(w0)
                            for s in cutlass.range_constexpr(1, WORLD):
                                ws = vals[a, s]
                                if rank == s:
                                    ws = part[a, q]
                                lo = add_rn(lo, _lo(ws))
                                hi = add_rn(hi, _hi(ws))
                            r = pack_bf16x2(lo, hi)
                            if r == Uint32(0):
                                r = Uint32(0x8000)
                            rowv[a, q] = r
                        offb = ebase + rank * slot_words + half + tok
                        for d in cutlass.range_constexpr(WORLD):
                            if rank != d:
                                cute.copy(
                                    st_peer, rowv[None, q], _vec_at(peers[d] + offb)
                                )
                        for s in cutlass.range_constexpr(WORLD):
                            cute.copy(
                                st,
                                zero,
                                _vec_at(inbox + (ebase + s * slot_words + tok)),
                            )

        if cutlass.const_expr(self.l2pf == 3):
            if tid == 0:
                if l2c > 0:
                    _l2_prefetch(l2p.toint() + Int64(row) * Int64(l2c), l2c)
        if cutlass.const_expr(self.pfm == 4):
            self._wsm_issue(sb, tid, alpha_ptr, beta_ptr, prew_ptr)
        if cutlass.const_expr(self.stamps):
            self._stamp(dbase, 3)
        if cutlass.const_expr(self.nws):
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            for q in cutlass.range_constexpr(Q):
                self._ld_f32(
                    ld, stream_ptr, row * H + (tid + NT * q) * 8, srm, q, False
                )
        # 3'. ARFUSE-7 NVLS gather: poll the local G copy for all 4 vectors (own included, so the multimem.st has
        # landed before the re-arm), then re-arm G (0) and this thread's P vectors (NaN): seeing owner o's reduced
        # vector means o's ld_reduce of every rank's P copy of it has completed
        if cutlass.const_expr(self.nvls):
            done = False
            gok = False
            t1 = _gtimer()
            while not done:
                gok = True
                for q in cutlass.range_constexpr(Q):
                    g = ld128_sys(ucb + (g_row + Int64((tid + NT * q) * 4)) * Int64(4))
                    for a in cutlass.range_constexpr(4):
                        rowv[a, q] = g[a]
                    gok = (
                        gok
                        & (g[0] != Uint32(0))
                        & (g[1] != Uint32(0))
                        & (g[2] != Uint32(0))
                        & (g[3] != Uint32(0))
                    )
                done = gok
                if cutlass.const_expr(not self.ng):
                    # 2x the owner bound: on a NaN partial the owner expires first and still writes G, so
                    # no gather gives up before that write lands (the protocol stays consistent)
                    done = gok | (gon & ((_gtimer() - t1) > tlim + tlim))
            if cutlass.const_expr(not self.ng):
                if not gok:
                    _red_sys_u32(hflag.toint() + Int64(4), Uint32(1))
            zw = Uint32(0)
            nw = Uint32(0xFFFFFFFF)
            for q in cutlass.range_constexpr(Q):
                st128_sys(
                    ucb + (g_row + Int64((tid + NT * q) * 4)) * Int64(4),
                    [zw, zw, zw, zw],
                )
                st128_sys(
                    ucb + (p_row + Int64((tid + NT * q) * 4)) * Int64(4),
                    [nw, nw, nw, nw],
                )
            if cutlass.const_expr(
                self.use_pdl and self.nw and not self.nw0 and not self.nws
            ):
                cute.arch.griddepcontrol_wait()
        # 3. gather the other owners' reduced vectors of this row
        if cutlass.const_expr(not nocomm and not self.nvls):
            done = False
            while not done:
                for q in cutlass.range_constexpr(Q):
                    owner = 2 * q + h
                    if owner != rank:
                        cute.copy(
                            ld_peer,
                            _vec_at(inbox + (ebase + owner * slot_words + half + tok)),
                            rowv[None, q],
                        )
                done = True
                for q in cutlass.range_constexpr(Q):
                    owner = 2 * q + h
                    ok = (
                        (rowv[0, q] != Uint32(0))
                        & (rowv[1, q] != Uint32(0))
                        & (rowv[2, q] != Uint32(0))
                        & (rowv[3, q] != Uint32(0))
                    )
                    done = done & (ok | (owner == rank))
                if cutlass.const_expr(self.poll_ns > 0):
                    if not done:
                        _nanosleep(self.poll_ns)
            for q in cutlass.range_constexpr(Q):
                owner = 2 * q + h
                if owner != rank:
                    cute.copy(
                        st,
                        zero,
                        _vec_at(inbox + (ebase + owner * slot_words + half + tok)),
                    )
        if cutlass.const_expr(self.stamps):
            self._stamp(dbase, 4)
        if cutlass.const_expr(self.variant == "nonorm"):
            for q in cutlass.range_constexpr(Q):
                cute.copy(
                    st,
                    rowv[None, q],
                    _vec_at(out_ptr + (row * ROW_WORDS_BF16 + (tid + NT * q) * 4)),
                )

        if cutlass.const_expr(self.variant != "nonorm"):
            # 4. stock norm_residual math
            x = [[None] * 8 for _ in range(Q)]
            for q in cutlass.range_constexpr(Q):
                for a in cutlass.range_constexpr(4):
                    w = rowv[a, q]
                    x[q][2 * a] = _lo(w)
                    x[q][2 * a + 1] = _hi(w)
            accs = []
            for k in cutlass.range_constexpr(S):
                acc = Float32(0.0)
                for p in cutlass.range_constexpr(Q // S):
                    for e in cutlass.range_constexpr(8):
                        acc = fma_rn(x[k + S * p][e], x[k + S * p][e], acc)
                accs.append(acc)
            post_rstd = self._cta_sum(accs, red, 0, lane, warp, post_eps)
            if cutlass.const_expr(self.stamps):
                self._stamp(dbase, 5)

            if cutlass.const_expr(self.pfm == 0):
                for q in cutlass.range_constexpr(Q):
                    v = tid + NT * q
                    self._ld_f32(ld, alpha_ptr, v * 8, al, q, True)
                    self._ld_f32(ld, beta_ptr, v * 8, be, q, True)
            if cutlass.const_expr(self.pfm >= 2):
                cp_async_wait_all()
                for q in cutlass.range_constexpr(Q):
                    for hh in cutlass.range_constexpr(2):
                        so = ((q * 2 + hh) * NT + tid) * 16
                        wa = lds128(sb + so)
                        wb = lds128(sb + (4 * H + so))
                        for a in cutlass.range_constexpr(4):
                            al[a, hh, q] = wa[a]
                            be[a, hh, q] = wb[a]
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
                v = tid + NT * q
                self._st_f32(st, ns_ptr, row * H + v * 8, nsw)
            accs2 = []
            for k in cutlass.range_constexpr(S):
                acc = Float32(0.0)
                for p in cutlass.range_constexpr(Q // S):
                    for e in cutlass.range_constexpr(8):
                        acc = fma_rn(ns[k + S * p][e], ns[k + S * p][e], acc)
                accs2.append(acc)
            pre_rstd = self._cta_sum(accs2, red, 32, lane, warp, pre_eps)
            if cutlass.const_expr(self.stamps):
                self._stamp(dbase, 6)

            if cutlass.const_expr(self.pfm == 0):
                for q in cutlass.range_constexpr(Q):
                    cute.copy(ld, _vec_at(prew_ptr + (tid + NT * q) * 4), pw[None, q])
            if cutlass.const_expr(self.pfm >= 2):
                for q in cutlass.range_constexpr(Q):
                    wp = lds128(sb + (8 * H + (q * NT + tid) * 16))
                    for a in cutlass.range_constexpr(4):
                        pw[a, q] = wp[a]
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
                v = tid + NT * q
                cute.copy(st, ow, _vec_at(out_ptr + (row * ROW_WORDS_BF16 + v * 4)))
                if cutlass.const_expr(self.router):
                    self._st_f32(st, router_ptr, row * H + v * 8, rw)

        # 5. every thread has read the epoch: commit once per CTA (the norm's second reduction barrier already
        # orders every thread's epoch read before thread 0's commit; nonorm / tree=False keep the explicit one)
        if cutlass.const_expr(self.variant == "nonorm" or not self.tree):
            cute.arch.barrier()
        if cutlass.const_expr(self.stamps):
            self._stamp(dbase, 7)
        if cutlass.const_expr(not self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()
        if tid == 0:
            inc = Uint64(1)
            if row == 0:
                inc = Uint64(1 << 32) - Uint64(cute.arch.grid_dim()[0] - 1)
            _commit_epoch(counter, inc)

    def _ld_f32(self, ld, base, off, dst, q, pure):
        """8 fp32 words at base + off into dst[:, 0..1, q] (traced inline)."""
        if cutlass.const_expr(self.w256):
            w = ld256((base + off).toint(), pure)
            for e in range(8):
                dst[e % 4, e // 4, q] = w[e]
        else:
            for hh in range(2):
                cute.copy(ld, _vec_at(base + (off + hh * 4)), dst[None, hh, q])

    def _st_f32(self, st, base, off, src):
        """src[:, 0..1] (8 words) to base + off (traced inline)."""
        if cutlass.const_expr(self.w256):
            st256((base + off).toint(), [src[e % 4, e // 4] for e in range(8)])
        else:
            for hh in range(2):
                cute.copy(st, src[None, hh], _vec_at(base + (off + hh * 4)))

    def _wsm_issue(self, sb, tid, alpha_ptr, beta_ptr, prew_ptr):
        """ARFUSE-6 O2: stage this thread's own gate / pre-norm weight words in smem (conflict-free [q][hh][t] 16 B
        layout) with cp.async; the same thread reads them back after cp.async.wait_all (traced inline)."""
        for q in range(Q):
            v = tid + NT * q
            for hh in range(2):
                so = ((q * 2 + hh) * NT + tid) * 16
                cp_async16(sb + so, alpha_ptr.toint() + Int64(v * 32 + hh * 16))
                cp_async16(
                    sb + (4 * H + so), beta_ptr.toint() + Int64(v * 32 + hh * 16)
                )
            cp_async16(
                sb + (8 * H + (q * NT + tid) * 16), prew_ptr.toint() + Int64(v * 16)
            )
        cp_async_commit()

    @cute.jit
    def _stamp(self, dbase, i: cutlass.Constexpr):
        if cute.arch.thread_idx()[0] == 0:
            _st_u64(dbase + i * 16, _clock64())
            _st_u64(dbase + i * 16 + 8, _gtimer())

    def _cta_sum(self, accs, red, base, lane, warp, eps):
        """cta::reduce_sum: warp xor butterfly 16..1 (every lane ends with identical bits, so every lane stores
        its warp's sum: a same-value write), barrier, then a butterfly over the 8 S per-warp sums with zeros in
        the other lanes (pre-zeroed entries [8 S, 32) of the area). Traced inline: no dynamic control flow."""
        S = self.roles
        for k in range(S):
            v = accs[k]
            for m in range(5):
                v = add_rn(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> m))
            red[base + warp + 8 * k] = v
        cute.arch.barrier()
        if cutlass.const_expr(self.tree):
            # the cross-warp butterfly's lane value as a register tree over the 8 S live entries: the 16 (and, for
            # S = 1, 8) steps add +0 (exact: the sums are >= +0), then lane value_i = v_i + v_(i ^ off), which is
            # what every lane holds (fp add commutes), so lane 0's path is v_i + v_(i + off) for i < off.
            vals = [red[base + i] for i in range(8 * S)]
            off = 4 * S
            while off >= 1:
                vals = [add_rn(vals[i], vals[i + off]) for i in range(off)]
                off //= 2
            t = vals[0]
        else:
            t = red[base + lane]
            for m in range(5):
                t = add_rn(t, cute.arch.shuffle_sync_bfly(t, offset=16 >> m))
        return rsqrt_approx(add_rn(mul_rn(t, INV_H), eps))


_CACHE = {}


def _ptr_args():
    from cutlass.cute.runtime import make_ptr

    def p(dt):
        return make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=16)

    return p


def compile_aro(
    roles,
    prefetch,
    gate_mode,
    router=True,
    use_pdl=True,
    min_blocks=1,
    early_trigger=False,
    stamps=False,
    variant="full",
    w256=False,
    tree=False,
):
    import cuda.bindings.driver as cuda
    import torch

    key = (
        roles,
        prefetch,
        gate_mode,
        router,
        use_pdl,
        min_blocks,
        early_trigger,
        stamps,
        variant,
        w256,
        tree,
    )
    if key not in _CACHE:
        p = _ptr_args()
        ar = (
            tuple(p(Uint32) for _ in range(WORLD)),
            p(Uint32),
            Int32(0),
            Int32(1),
            p(Uint32),
            p(Uint32),
            Int32(0),
            p(Uint32),
            p(Uint32),
            Int32(1),
            Int32(-1),
            p(Uint32),
            Int32(0),
        )
        k = AroKernel(
            roles,
            prefetch,
            gate_mode,
            router,
            use_pdl,
            min_blocks,
            early_trigger,
            stamps,
            variant,
            w256,
            tree,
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


class AroWorkspace:
    """The CustomAllReduceV2 push plane borrowed (like FinalizePushWorkspace): peers' slot bases, epoch, stride."""

    def __init__(self, lease):
        from cutlass.cute.runtime import make_ptr

        self.lease = lease
        self.rank = lease.rank
        self.slot_bytes = lease.request.push_slot_bytes
        self.stride_words = lease.capacity.push_slot_bytes // 4
        peers = lease.data.push_slots
        self.args = (
            tuple(make_ptr(Uint32, t.data_ptr()) for t in peers),
            make_ptr(Uint32, lease.control.epoch.data_ptr()),
            Int32(self.rank),
            Int32(self.stride_words),
            make_ptr(Uint32, peers[self.rank].data_ptr()),
        )

        self.nv_args = (self.args[4], self.args[4], Int32(0))
        self.guard_args = (self.args[4], Int32(0))

    def max_rows(self):
        return (self.slot_bytes // 4 // 2) // SLICE_WORDS


class NvlsWorkspace:
    """ARFUSE-7: multicast-bound symmetric buffer (torch symm_mem) for the NVLS aro: 2 epochs x [P rows | G rows]
    bf16 rows; P re-armed to NaN (0xffffffff words), G to 0. Own epoch counter (u64 pair as the push plane's)."""

    def __init__(self, push_ws, rows, group, dev, tmo_us=2000000):
        import torch
        import torch.distributed._symmetric_memory as symm_mem
        from cutlass.cute.runtime import make_ptr

        self.rows = rows
        self.flat = symm_mem.empty(
            (2 * 2 * rows * ROW_WORDS,), dtype=torch.int32, device=dev
        )
        self.hdl = symm_mem.rendezvous(self.flat, group=group)
        assert self.hdl is not None and int(self.hdl.multicast_ptr) != 0, (
            "no multicast VA"
        )
        self.mc = int(self.hdl.multicast_ptr)
        self.counter = torch.zeros(2, dtype=torch.int64, device=dev)
        self.rearm()
        self.args = (
            push_ws.args[0],
            make_ptr(Uint32, self.counter.data_ptr()),
            push_ws.args[2],
            push_ws.args[3],
            push_ws.args[4],
        )
        self.nv_args = (
            make_ptr(Uint32, self.flat.data_ptr()),
            make_ptr(Uint32, self.mc),
            Int32(rows),
        )
        # ARFUSE-8 liveness guard: host-mapped pinned counter (device pointer via cudaHostGetDevicePointer)
        from cuda.bindings import runtime as crt

        self.hflag = torch.zeros(8, dtype=torch.int32, pin_memory=True)
        err, dptr = crt.cudaHostGetDevicePointer(self.hflag.data_ptr(), 0)
        assert int(err) == 0, f"cudaHostGetDevicePointer {err}"
        self.hflag_dptr = int(dptr)
        self.hflag_ptr = make_ptr(Uint32, self.hflag_dptr)
        self.tmo_us = int(tmo_us)
        self.guard_args = (self.hflag_ptr, Int32(self.tmo_us))

    def health(self):
        """(owner timeouts, gather timeouts): a plain host read of the pinned counter (no CUDA call)."""
        v = self.hflag.numpy()
        return int(v[0]), int(v[1])

    def guard(self, tmo_us):
        return (self.hflag_ptr, Int32(int(tmo_us)))

    def p_view(self, ep, m):
        """bf16 [m, H] view of P(ep): the o GEMM's out= for the ':nw' variants."""
        import torch

        return self.flat.view(2, 2, self.rows, ROW_WORDS)[ep, 0, :m].view(
            torch.bfloat16
        )

    def rearm(self):
        v = self.flat.view(2, 2, self.rows, ROW_WORDS)
        v[:, 0].fill_(-1)
        v[:, 1].zero_()

    def max_rows(self):
        return self.rows


def aro_launch(
    compiled,
    ws,
    partial,
    stream_t,
    out,
    new_stream,
    router,
    alpha,
    beta,
    pre_w,
    post_eps,
    pre_eps,
    dbg=None,
    l2=None,
    l2_chunk=0,
    ep=-1,
    guard=None,
):
    """partial bf16 [M, H] (this rank's o_proj output), stream fp32 [M, H]; writes out bf16, new_stream fp32, router fp32."""
    import cuda.bindings.driver as cuda
    import torch
    from cutlass.cute.runtime import make_ptr

    m = partial.shape[0]
    u = lambda t: make_ptr(Uint32, t.data_ptr())
    compiled(
        u(partial),
        u(stream_t),
        u(out),
        u(new_stream),
        u(router if router is not None else new_stream),
        u(alpha),
        u(beta),
        u(pre_w),
        u(dbg if dbg is not None else new_stream),
        Int32(m),
        Float32(post_eps),
        Float32(pre_eps),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        ws.args
        + (
            make_ptr(Uint32, (l2 if l2 is not None else new_stream).data_ptr()),
            Int32(l2_chunk),
        )
        + (getattr(ws, "nv_args", None) or (ws.args[4], ws.args[4], Int32(0)))
        + (Int32(ep),)
        + (guard or getattr(ws, "guard_args", None) or (ws.args[4], Int32(0))),
    )


def policy(m, num_sm=152):
    """(roles, prefetch, min_blocks) matching the stock single-CTA launch policy (M >= 65)."""
    roles = 2 if m >= 192 else 1
    if m <= num_sm:
        return roles, m < 192, 1
    return roles, False, 2
