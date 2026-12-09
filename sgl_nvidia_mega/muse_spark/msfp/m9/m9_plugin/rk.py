"""MEGA-9 RK: FP32 router logits ``out[T, 256] = x[T, 8192] @ w[256, 8192]^T`` for 2 <= T <= 64 in one CuTe DSL launch.

Served today (T > 1): cuBLAS TF32 split-K GEMM (cutlass_80 s1688) + splitKreduce on the MoE side stream, 10.1 us at
TP8 B4 (T = 32) in-server, which with route_warp + routingIndices delays FC1 by ~6.5 us/layer. Upstream
``router_gemv_cute`` (one CTA per 1-2 experts over all of K) re-reads x from L2 once per CTA and is L2-bound above T ~8.

v2 (v1 loaded straight from global per K step and was DRAM-latency bound, 2.5 us per step):
  - grid = token groups (32 tokens each) x 16 expert blocks (16 experts) x 8 K splits, cluster (8, 1, 1) along K
    (1024 K per CTA).
  - The CTA's weight slice [16, 1024] (64 KB, 16 bulk copies of 4 KB) is issued BEFORE griddepcontrol.wait (weights
    are parameters), its x slice [<=32, 1024] after it, all on one mbarrier (cp.async.bulk, complete_tx).
  - Each warp owns one 8-token x 8-expert lane block and a K range; lane l reads k = kb + 128 j + 4 l (LDS.128,
    conflict-free), 64 FP32 accumulators per lane, FMA order fixed (j, then the 4 k of a float4).
  - Lane partials are summed over the 32 lanes through padded shared memory (aliased on the weight buffer, fixed lane
    order), each CTA publishes its [KW, 32, 16] partial tile, and after a cluster barrier rank r sums its slice of the
    outputs over the 8 ranks x KW warps in fixed order through DSMEM (mapa + ld.shared::cluster). A second cluster
    barrier keeps every CTA's shared memory alive until its peers have read it.
  - Rows beyond a group's token count are never loaded or stored.
Numerics: FP32 products and FP32 sums (vs TF32 served): Q8 upcast, same class as the R1 GEMV. Deterministic for a given
T (summation order fixed by T's KW); not batch-invariant across T classes (KW = 4 / 2 / 1).
"""
import os
from functools import cache

import torch

E_ALL = 256
K_ALL = 8192
S = 8  # cluster size = K splits
KS = K_ALL // S  # 1024
EB = 16  # experts per cluster
TG_MAX = 32  # tokens per CTA (token group)
MAX_T = 64
NST = 4  # K stages per CTA (one mbarrier each); stage = 2 chunks of 128 K
CPS = KS // 128 // NST


def plan(t):
    tt = min(t, TG_MAX)
    tb = (tt + 7) // 8
    nb = tb * (EB // 8)
    kw = 1
    while nb * kw * 2 <= 8 and kw < 8:
        kw *= 2
    return dict(TT=tt, TG=(t + TG_MAX - 1) // TG_MAX, TB=tb, NB=nb, KW=kw, WARPS=nb * kw, J=KS // (kw * 128), NST=NST)


def covered(x, w):
    return (
        x.is_cuda and x.dtype == torch.float32 and w.dtype == torch.float32 and x.dim() == 2 and w.dim() == 2
        and 2 <= x.shape[0] <= MAX_T and x.shape[1] == K_ALL and tuple(w.shape) == (E_ALL, K_ALL)
        and x.stride(1) == 1 and x.stride(0) % 4 == 0 and x.data_ptr() % 16 == 0
        and w.is_contiguous() and w.data_ptr() % 16 == 0 and x.device == w.device
    )


def router_logits(x, w, out=None):
    t = x.shape[0]
    if out is None:
        out = torch.empty(t, E_ALL, dtype=torch.float32, device=x.device)
    _compile(t, int(os.environ.get("M9_RK_UNROLL", "1")))(x, w, out)
    return out


@cache
def _compile(tokens, unroll):
    import cutlass
    import cutlass.cute as cute

    k = _kernel_type()(tokens, unroll)
    x = cute.runtime.make_fake_tensor(cutlass.Float32, (tokens, K_ALL), (cute.sym_int64(divisibility=4), 1),
                                      assumed_align=16)
    w = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (E_ALL, K_ALL), stride_order=(1, 0), assumed_align=16)
    o = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (tokens, E_ALL), stride_order=(1, 0), assumed_align=16)
    return cute.compile(k, x, w, o, cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                        options="--enable-tvm-ffi")


@cache
def _kernel_type():
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T as TT, dsl_user_op

    @dsl_user_op
    def ld_remote(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Float32:
        return Float32(llvm.inline_asm(
            TT.f32(), [Int32(addr).ir_value(loc=loc, ip=ip), Int32(rank).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b32 ra;\n\tmapa.shared::cluster.u32 ra, $1, $2;\n\tld.shared::cluster.f32 $0, [ra];\n\t}",
            "=f,r,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))

    @dsl_user_op
    def bulk_g2s(dst: Int32, src: Int64, nbytes: Int32, mbar: Int32, *, loc=None, ip=None):
        llvm.inline_asm(
            None, [Int32(dst).ir_value(loc=loc, ip=ip), Int64(src).ir_value(loc=loc, ip=ip),
                   Int32(nbytes).ir_value(loc=loc, ip=ip), Int32(mbar).ir_value(loc=loc, ip=ip)],
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
            "r,l,r,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)

    @dsl_user_op
    def st_remote(addr: Int32, val: Float32, mbar: Int32, rank: Int32, *, loc=None, ip=None):
        # st.async into peer `rank`'s shared memory, crediting 4 bytes to the peer's mbarrier
        llvm.inline_asm(
            None, [Int32(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip),
                   Int32(mbar).ir_value(loc=loc, ip=ip), Int32(rank).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b32 ra, rb;\n\tmapa.shared::cluster.u32 ra, $0, $3;\n\tmapa.shared::cluster.u32 rb, $2, $3;\n\t"
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], $1, [rb];\n\t}",
            "r,f,r,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)

    class RK:
        def __init__(self, tokens, unroll):
            p = plan(tokens)
            self.T = tokens
            self.TB, self.NB, self.KW, self.WARPS, self.J, self.TGN = p["TB"], p["NB"], p["KW"], p["WARPS"], p["J"], p["TG"]
            self.TBP = self.TB * 8
            self.EBB = EB // 8
            self.chunk = (self.TBP * EB + S - 1) // S
            self.UNROLL = unroll
            assert self.WARPS * 32 * 33 * 4 <= (EB + self.TBP) * KS * 4

        @cute.jit
        def __call__(self, mX: cute.Tensor, mW: cute.Tensor, mOut: cute.Tensor, stream):
            smem = (EB * KS + self.TBP * KS + S * self.KW * self.chunk) * 4 + 512
            self.kernel(mX, mW, mOut).launch(
                grid=[self.TGN * (E_ALL // EB) * S, 1, 1], block=[32 * self.WARPS, 1, 1], cluster=[S, 1, 1],
                smem=smem, stream=stream, use_pdl=True)

        @cute.kernel
        def kernel(self, mX: cute.Tensor, mW: cute.Tensor, mOut: cute.Tensor):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(tidx // 32)
            lane = tidx % 32
            rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            cl = bidx // S
            eblk = cl % (E_ALL // EB)
            grp = cl // (E_ALL // EB)
            e_cta0 = eblk * EB
            tg0 = grp * TG_MAX
            ntok = Int32(self.T) - tg0
            if ntok > TG_MAX:
                ntok = Int32(TG_MAX)
            blk = warp // self.KW
            kwi = warp % self.KW
            tb = blk // self.EBB
            ebb = blk % self.EBB
            SB = CPS * 128 * 4  # bytes per row per stage

            smem = cutlass.utils.SmemAllocator()
            sW = smem.allocate_tensor(Float32, cute.make_layout((EB, KS), stride=(KS, 1)), 128)
            sX = smem.allocate_tensor(Float32, cute.make_layout((self.TBP, KS), stride=(KS, 1)), 128)
            mbox = smem.allocate_tensor(Float32, cute.make_layout((S * self.KW * self.chunk,)), 16)
            bars = smem.allocate_tensor(Int64, cute.make_layout((NST + 1,)), 8)
            red = cute.make_tensor(sW.iterator, cute.make_layout((self.WARPS, 32, 33), stride=(32 * 33, 33, 1)))
            bar0 = bars.iterator
            rbar = bar0 + NST
            bar_i = bar0.toint()
            rbar_i = rbar.toint()

            # valid outputs owned by this rank (flattened t * EB + e over the group's ntok rows)
            nval = ntok * EB - rank * self.chunk
            if nval > self.chunk:
                nval = Int32(self.chunk)
            if nval < 0:
                nval = Int32(0)

            if tidx == 0:
                for s in cutlass.range_constexpr(NST):
                    cute.arch.mbarrier_init(bar0 + s, 1)
                cute.arch.mbarrier_init(rbar, 1)
                cute.arch.mbarrier_init_fence()
                for s in cutlass.range_constexpr(NST):
                    cute.arch.mbarrier_arrive_and_expect_tx(bar0 + s, (ntok + EB) * SB)
                cute.arch.mbarrier_arrive_and_expect_tx(rbar, S * self.KW * nval * 4)
            cute.arch.sync_threads()
            cute.arch.cluster_arrive_relaxed()  # peers' reduction mbarriers are initialised before any st.async
            # weights (parameters) before the PDL wait: NST x EB bulk copies of SB bytes, stage-major
            q = tidx
            if q < NST * EB:
                s = q // EB
                r = q % EB
                gsrc = (mW.iterator + ((e_cta0 + r) * K_ALL + rank * KS + s * CPS * 128)).toint()
                bulk_g2s(sW.iterator.toint() + (r * KS + s * CPS * 128) * 4, gsrc, Int32(SB), bar_i + s * 8)
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            if q < NST * ntok:
                s = q // ntok
                r = q % ntok
                xr = cute.local_tile(mX, (1, CPS * 128), (tg0 + r, rank * NST + s))
                bulk_g2s(sX.iterator.toint() + (r * KS + s * CPS * 128) * 4, xr.iterator.toint(), Int32(SB),
                         bar_i + s * 8)

            atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
            sl = cute.make_tiled_copy(
                atom, cute.make_layout(((32, 1), (4, 1)), stride=((4, 1), (1, 128))), (1, 128)).get_slice(lane)
            acc = cute.make_rmem_tensor((64,), Float32)
            acc.fill(0.0)
            for j in cutlass.range_constexpr(self.J):
                kc = j * self.KW + kwi
                cute.arch.mbarrier_wait(bar0 + kc // CPS, 0)
                ws = []
                for ei in cutlass.range_constexpr(8):
                    src = sl.partition_S(cute.local_tile(sW, (1, 128), (ebb * 8 + ei, kc)))
                    f = cute.make_fragment_like(src)
                    cute.copy(atom, src, f)
                    ws.append(f)
                for ti in cutlass.range_constexpr(8):
                    src = sl.partition_S(cute.local_tile(sX, (1, 128), (tb * 8 + ti, kc)))
                    xf = cute.make_fragment_like(src)
                    cute.copy(atom, src, xf)
                    for c in cutlass.range_constexpr(4):
                        for ei in cutlass.range_constexpr(8):
                            acc[ti * 8 + ei] = acc[ti * 8 + ei] + xf[c] * ws[ei][c]

            cute.arch.sync_threads()  # every warp is done with sW / sX before they are reused for the lane reduction
            vals = []
            for h in cutlass.range_constexpr(2):
                for qq in cutlass.range_constexpr(32):
                    red[warp, qq, lane] = acc[h * 32 + qq]
                cute.arch.sync_warp()
                sm = Float32(0.0)
                for i in cutlass.range_constexpr(32):
                    sm = sm + red[warp, lane, i]
                vals.append(sm)
                cute.arch.sync_warp()
            cute.arch.cluster_wait()
            mb0 = mbox.iterator.toint()
            for h in cutlass.range_constexpr(2):
                o = h * 32 + lane
                t = tb * 8 + o // 8
                if t < ntok:
                    idx = t * EB + ebb * 8 + o % 8
                    owner = idx // self.chunk
                    off = ((rank * self.KW + kwi) * self.chunk + idx - owner * self.chunk) * 4
                    st_remote(mb0 + off, vals[h], rbar_i, owner)

            if nval > 0:
                cute.arch.mbarrier_wait(rbar, 0)
                if tidx < nval:
                    tot = Float32(0.0)
                    for sr in cutlass.range_constexpr(S):
                        for kq in cutlass.range_constexpr(self.KW):
                            tot = tot + mbox[(sr * self.KW + kq) * self.chunk + tidx]
                    idx = rank * self.chunk + tidx
                    mOut[tg0 + idx // EB, e_cta0 + idx % EB] = tot

    return RK
