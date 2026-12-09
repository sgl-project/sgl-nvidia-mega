# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# RowShardedSplitKGemmKernel.reduce_rows and QnormDeferScaleGemmKernel.epilog_warp are
# adapted from the epilog_warp of FlashInfer's
# LowLatencyBlockscaledGemmKernel (flashinfer/gemm/kernels/cute_dsl/
# low_latency_blockscaled_gemm.py, flashinfer-python 0.7.6.post1), which is distributed
# under this notice:
#
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""The q-LoRA norm deferred into the two low-latency MXFP8 GEMMs around it (QNORM_DEFER,
from internal DSV4.1 Rubin work; chain.ChainOps ``qnorm_defer``).

Problem. Each attention layer runs ``wqkv_a`` (FlashInfer ``cutedsl_low_latency`` MXFP8 GEMM), then a q norm kernel
(``rmsnorm_mxfp8``: row RMS, times gamma, MXFP8 quantization), then ``wq_b``. The norm is a separate kernel and a
separate programmatic-launch edge on the critical path of every layer.

Responsibility. RMSNorm scales a row by one number, so ``norm(q) gamma W_b^T = inv_rms(q) * ((q gamma) W_b^T)``.
:func:`qnorm_defer_wqkv_a` runs ``wqkv_a`` whose epilogue also writes MXFP8(bf16(q gamma)) with FlashInfer's swizzled
UE8M0 scales, and per-row partial sums of squares of bf16(q). :func:`qnorm_defer_wq_b` runs ``wq_b`` on that MXFP8
input and multiplies each output row by rsqrt(sum / q_features + eps). The norm kernel and its edge disappear. C of
``wqkv_a`` stays bit-identical to the plain GEMM; the MXFP8 bytes are ``flashinfer_mxfp8_quantize(bf16(q gamma))``'s;
the ``wq_b`` output is not bitwise the norm path's (the scale moves past the quantization) and is gated end to end.

wqkv_a epilogue (split-K 4 or 8; below for 4, at 8 rank s owns row s alone). After the split-K MMA, thread (warp w, lane l) holds rows 2 (l % 4) + e % 2 of
features 32 w + 8 (e // 2) + l // 4 of its tile. The reduction is sharded by row: split rank s reduces rows 2 s and
2 s + 1, each of its 128 epilogue threads one feature. Peers send through the base kernel's 3 x 256-float DSMEM mailbox;
the owner's own rows move by warp shuffles; the four partials are added in the base kernel's order (rank
(feature % 32) // 8 first, the others ascending), which the row owner is not in general. A
32-feature MXFP8 block is then one warp (amax and sum of squares by butterflies) and every store is a whole-warp row.

wq_b epilogue. Lane l reads parts / 4 partial sums of row l // 4 after its own grid wait (the base kernel waits only in
the B-load warp), the four lanes of a row sum by butterflies, and each output row takes its scale from lane 4 * row.

Workspace (one per layer, :class:`QnormDeferWorkspace`): gamma (bf16), the partial sums (fp32 [8, parts]), the MXFP8 q
([8, q_features]) and its scales (128-row swizzled tile, rows past the batch stay zero). The ``wq_b`` kernels take it
through the scale pointer of FlashInfer's kernel signature.
"""

from __future__ import annotations

from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream, make_ptr
import flashinfer.cute_dsl.utils as fi_cute_utils
import flashinfer.gemm.kernels.cute_dsl.low_latency_blockscaled_gemm as fi_ll_gemm
from cutlass.cutlass_dsl import T, dsl_user_op
from flashinfer.gemm.kernels.cute_dsl.low_latency_blockscaled_gemm import (
    LowLatencyBlockscaledGemmKernel,
)

from sgl_nvidia_mega.common.sync import _asm, current_cu_stream

# FlashInfer's tactic tuple: (cta_k, ab_stages, sfb_tmem_stages, split_k).
Tactic = tuple[int, int, int, int]
TILE_ROWS = 8  # rows of one low-latency tile (the MMA's N)
# Row sharding: at split-K 4, rank s reduces rows 2 s and 2 s + 1; at split-K 8, rank s reduces row s.
SPLIT_KS = (4, 8)


def _align16(n: int) -> int:
    return (n + 15) // 16 * 16


class _Layout:
    """Byte offsets of one layer's workspace for ``q_features`` (a multiple of 128)."""

    def __init__(self, q_features: int):
        if q_features % 128:
            raise ValueError("q_features must tile into 128-feature CTAs")
        self.q_features = q_features
        self.q_tiles = q_features // 128
        self.parts = self.q_tiles * 4  # one partial sum per row per warp of each q tile
        self.gamma = 0
        self.partials = _align16(q_features * 2)
        self.q = _align16(self.partials + TILE_ROWS * self.parts * 4)
        self.scales = _align16(self.q + TILE_ROWS * q_features)
        self.size = self.scales + (q_features // 128) * 512  # one 128-row swizzled tile


@dsl_user_op
def _bfly_f32(value: Float32, mask: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [value.ir_value(loc=loc, ip=ip), Int32(mask).ir_value(loc=loc, ip=ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_f32(value: Float32, src_lane: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [value.ir_value(loc=loc, ip=ip), src_lane.ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_bf16_issue(address: Int64, *, loc=None, ip=None) -> Float32:
    # Side-effecting so the load issues where it is written (before the MMA wait), not at its first use.
    return Float32(
        _asm(
            T.f32(),
            [address.ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 bits;\n\tld.global.nc.b16 bits, [$1];\n\tcvt.f32.bf16 $0, bits;\n\t}",
            "=f,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _round_bf16(value: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [value.ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 bits;\n\tcvt.rn.bf16.f32 bits, $1;\n\tcvt.f32.bf16 $0, bits;\n\t}",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_bf16(address: Int64, value: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [address.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 bits;\n\tcvt.rn.bf16.f32 bits, $1;\n\tst.global.b16 [$0], bits;\n\t}",
        "l,f",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_u8(address: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [address.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_f32(address: Int64, value: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [address.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ue8m0(amax: Float32, *, loc=None, ip=None) -> Uint32:
    # FlashInfer's positive-rounding UE8M0 of amax / 448, subnormals included (mxfp8_epilogue.ue8m0_scale).
    return Uint32(
        _asm(
            T.i32(),
            [amax.ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .f32 n;\n\t.reg .b32 b, e, m, s;\n\t.reg .pred p0, p1, p2, pz;\n\t"
            "mul.f32 n, $1, 0f3B124925;\n\tmov.b32 b, n;\n\tshr.u32 e, b, 23;\n\tand.b32 e, e, 255;\n\t"
            "and.b32 m, b, 8388607;\n\tsetp.ne.u32 p0, m, 0;\n\tsetp.eq.u32 p1, e, 0;\n\t"
            "setp.le.u32 p2, m, 4194304;\n\tand.pred p1, p1, p2;\n\tnot.pred p1, p1;\n\t"
            "and.pred p0, p0, p1;\n\tselp.u32 s, 1, 0, p0;\n\tadd.u32 s, e, s;\n\tmin.u32 s, s, 254;\n\t"
            "setp.le.f32 pz, n, 0f00000000;\n\tselp.u32 $0, 0, s, pz;\n\t}",
            "=r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3_scaled(value: Float32, sf: Uint32, *, loc=None, ip=None) -> Uint32:
    # value * 2^(127 - sf) (0 when sf == 0), saturated to e4m3: mxfp8_epilogue's quantization of one element.
    return Uint32(
        _asm(
            T.i32(),
            [value.ir_value(loc=loc, ip=ip), sf.ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b32 t;\n\t.reg .f32 m, x;\n\t.reg .b16 h;\n\t.reg .pred pz;\n\t"
            "sub.u32 t, 254, $2;\n\tshl.b32 t, t, 23;\n\tsetp.eq.u32 pz, $2, 0;\n\tselp.b32 t, 0, t, pz;\n\t"
            "mov.b32 m, t;\n\tmul.f32 x, $1, m;\n\tcvt.rn.satfinite.e4m3x2.f32 h, 0f00000000, x;\n\t"
            "cvt.u32.u16 $0, h;\n\tand.b32 $0, $0, 255;\n\t}",
            "=r,f,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


class RowShardedSplitKGemmKernel(LowLatencyBlockscaledGemmKernel):
    """FlashInfer's low-latency kernel whose split-K reduction is sharded by row instead of by element: at split-K 4
    rank s reduces rows 2 s and 2 s + 1, at split-K 8 row s, each of its 128 epilogue threads one feature of the tile,
    in the base kernel's addition order (bitwise its C). Subclasses write their epilogue from those sums."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.split_k not in SPLIT_KS:
            raise ValueError(
                f"the row sharding needs split-K 4 or 8, got {self.split_k}"
            )

    @cute.jit
    def reduce_rows(
        self,
        mma_epilog_full_bar,
        tmem_alloc_result_bar,
        tiled_mma: cute.TiledMma,
        mC_mnl: cute.Tensor,
        tmem_base_smem_ptr,
        mailbox_mbar,
        dsmem_mailbox_ptr,
        epi_tid: cutlass.Int32,
        mma_tile_coord_v: cutlass.Int32,
        split_rank: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        acc: cute.Tensor,
    ):
        """acc[p]: the fp32 sum of row 8 // split_k * split_rank + p, feature epi_tid of this tile."""
        import cutlass.utils.blackwell_helpers as sm100_utils
        from cutlass.cute.nvgpu import tcgen05
        from cutlass.pipeline import PipelineUserType, make_pipeline_state

        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        acc_shape = tiled_mma.partition_shape_C((self.cta_m, self.cta_n))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        cute.arch.mbarrier_arrive(tmem_alloc_result_bar)
        cute.arch.mbarrier_wait(tmem_alloc_result_bar, 0)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k),
            self.c_layout,
            self.c_dtype,
            self.acc_dtype,
            (self.cta_m, self.cta_n),
            self.use_2cta_instrs,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(
            copy_atom_t2r, tCtAcc[((None, None), 0, 0)]
        )
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tDtAcc = thr_copy_t2r.partition_S(tCtAcc[((None, None), 0, 0)])
        gC_mnl = cute.local_tile(mC_mnl, (self.cta_m, self.cta_n), (None, None, None))
        tDgC = thr_copy_t2r.partition_D(
            thr_mma.partition_C(gC_mnl)[((None, None), 0, 0, None, None, None)]
        )
        tDrAcc = cute.make_rmem_tensor(
            tDgC[(None, None, None, 0, 0, 0)].shape, self.acc_dtype
        )

        lane = epi_tid % 32
        warp = epi_tid // 32
        mma_epilog_state = make_pipeline_state(PipelineUserType.Consumer, 1)
        cute.arch.mbarrier_wait(
            mma_epilog_full_bar + mma_epilog_state.index, mma_epilog_state.phase
        )
        cute.copy(tiled_copy_t2r, tDtAcc, tDrAcc)
        cute.arch.fence_view_async_tmem_load()
        if k_tile_count == 0:
            tDrAcc.fill(0.0)
        # publishes the retired tcgen05.ld to the MMA warp's TMEM dealloc (FlashInfer
        # 0.7.6.post1's epilogue, the GEMM the spec admits)
        fi_ll_gemm._tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(tmem_alloc_result_bar)

        if epi_tid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(
                mailbox_mbar, self._mailbox_tx_total
            )
        cute.arch.barrier(barrier_id=15, number_of_threads=128)
        # rpr rows per rank: rank s owns rows rpr s .. rpr s + rpr - 1; acc[p] is row rpr s + p of feature epi_tid.
        rpr = 8 // self.split_k
        if cutlass.const_expr(self.split_k == 4):
            # Element e of this thread goes to rank lane % 4, owner thread 32 w + 8 (e // 2) + lane // 4, slot e % 2.
            for peer in cutlass.range_constexpr(self.split_k):
                if peer != split_rank:
                    if (lane % 4) == peer:
                        sender_idx = split_rank - (
                            1 if split_rank > cutlass.Int32(peer) else 0
                        )
                        for e in cutlass.range_constexpr(8):
                            dst = warp * 32 + (e // 2) * 8 + lane // 4
                            cute.arch.store_async_dsmem(
                                dsmem_mailbox_ptr
                                + sender_idx * 256
                                + (e % 2) * 128
                                + dst,
                                tDrAcc[e].bitcast(cutlass.Int32),
                                mailbox_mbar,
                                cutlass.Int32(peer),
                            )
            # Own rows: owner lane L takes element 2 (L // 8) + p from lane 4 (L % 8) + split_rank of the same warp.
            src = (lane % 8) * 4 + split_rank
            for p in cutlass.range_constexpr(2):
                acc[p] = Float32(0.0)
                for g in cutlass.range_constexpr(4):
                    v = _shfl_idx_f32(tDrAcc[2 * g + p], src)
                    if lane // 8 == g:
                        acc[p] = v
        else:
            # Element e of this thread is row 2 (lane % 4) + e % 2: it goes to that rank, owner thread
            # 32 w + 8 (e // 2) + lane // 4, one 128-float slot per sender.
            for peer in cutlass.range_constexpr(self.split_k):
                if peer != split_rank:
                    if (lane % 4) == peer // 2:
                        sender_idx = split_rank - (
                            1 if split_rank > cutlass.Int32(peer) else 0
                        )
                        for g in cutlass.range_constexpr(4):
                            dst = warp * 32 + g * 8 + lane // 4
                            cute.arch.store_async_dsmem(
                                dsmem_mailbox_ptr + sender_idx * 128 + dst,
                                tDrAcc[2 * g + peer % 2].bitcast(cutlass.Int32),
                                mailbox_mbar,
                                cutlass.Int32(peer),
                            )
            # Own row: owner lane L takes element 2 (L // 8) + split_rank % 2 from lane 4 (L % 8) + split_rank // 2.
            src = (lane % 8) * 4 + split_rank // 2
            acc[0] = Float32(0.0)
            acc[1] = Float32(0.0)
            for g in cutlass.range_constexpr(4):
                v0 = _shfl_idx_f32(tDrAcc[2 * g], src)
                v1 = _shfl_idx_f32(tDrAcc[2 * g + 1], src)
                if lane // 8 == g:
                    if split_rank % 2 == 1:
                        acc[0] = v1
                    else:
                        acc[0] = v0
        # the peers' st.async complete it: a cluster-scope acquire, as FlashInfer's
        fi_cute_utils.mbarrier_wait_acquire_cluster(mailbox_mbar, cutlass.Int32(0))
        # The base kernel's order: the element's owner rank there comes first ((feature % 32) // 8 at split-K 4,
        # element index 2 ((feature % 32) // 8) + row % 2 at split-K 8), then the other ranks ascending (fp32
        # addition does not reassociate). Mailbox slot = sender rank, minus one past this rank.
        for p in cutlass.range_constexpr(rpr):
            slot = cute.make_rmem_tensor(cute.make_layout((self.split_k - 1,)), Float32)
            for k in cutlass.range_constexpr(self.split_k - 1):
                slot[k] = (dsmem_mailbox_ptr + k * 128 * rpr + p * 128 + epi_tid).load()
            part = cute.make_rmem_tensor(cute.make_layout((self.split_k,)), Float32)
            for r in cutlass.range_constexpr(self.split_k):
                part[r] = acc[p]
                if split_rank < r:
                    part[r] = slot[r - 1]
                if split_rank > r:
                    part[r] = slot[r]
            base_owner = lane // 8
            if cutlass.const_expr(self.split_k == 8):
                base_owner = 2 * (lane // 8) + split_rank % 2
            total = part[0]
            for r in cutlass.range_constexpr(1, self.split_k):
                if base_owner == r:
                    total = part[r]
            for r in cutlass.range_constexpr(self.split_k):
                if base_owner != r:
                    total = total + part[r]
            acc[p] = total


class QnormDeferQuantGemmKernel(RowShardedSplitKGemmKernel):
    """``wqkv_a`` with the row-sharded split-K reduction and the q epilogue; the scale operand is the workspace."""

    def __init__(self, *, q_features: int, **kwargs):
        super().__init__(use_scale=True, **kwargs)
        self.layout = _Layout(q_features)

    @cute.jit
    def epilog_warp(
        self,
        tma_epilog_full_bar,
        mma_epilog_full_bar,
        tmem_alloc_result_bar,
        tiled_mma: cute.TiledMma,
        mC_mnl: cute.Tensor,
        mScale: Optional[cute.Tensor],  # noqa: UP045 (as the base class)
        mBias_mnl: Optional[cute.Tensor],  # noqa: UP045
        tmem_base_smem_ptr,
        mailbox_mbar,
        dsmem_mailbox_ptr,
        epi_tid: cutlass.Int32,
        mma_tile_coord_v: cutlass.Int32,
        work_tile_info,
        split_rank: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        layout = self.layout
        lane = epi_tid % 32
        warp = epi_tid // 32
        tile = work_tile_info.M_idx
        feature = tile * self.cta_m + epi_tid
        num_features = mC_mnl.shape[0]
        num_rows = mC_mnl.shape[1]
        c_base = mC_mnl.iterator.toint()
        ws = mScale.iterator.toint()
        # gamma is a weight (written long before this grid): read before the MMA completes.
        gam = Float32(0.0)
        if tile < layout.q_tiles:
            gam = _ld_bf16_issue(ws + Int64(layout.gamma) + Int64(feature) * 2)

        rpr = 8 // self.split_k
        acc = cute.make_rmem_tensor(cute.make_layout((2,)), Float32)
        self.reduce_rows(
            mma_epilog_full_bar,
            tmem_alloc_result_bar,
            tiled_mma,
            mC_mnl,
            tmem_base_smem_ptr,
            mailbox_mbar,
            dsmem_mailbox_ptr,
            epi_tid,
            mma_tile_coord_v,
            split_rank,
            k_tile_count,
            acc,
        )

        for p in cutlass.range_constexpr(rpr):
            row = rpr * split_rank + p
            if row < num_rows:
                if feature < num_features:
                    _st_bf16(
                        c_base
                        + (Int64(row) * Int64(num_features) + Int64(feature)) * 2,
                        acc[p],
                    )

        if tile < layout.q_tiles:
            for p in cutlass.range_constexpr(rpr):
                row = rpr * split_rank + p
                vq = _round_bf16(acc[p])
                ss = vq * vq
                y = _round_bf16(vq * gam)
                amax = cute.math.absf(y)
                for m in (1, 2, 4, 8, 16):
                    ss = ss + _bfly_f32(ss, m)
                    amax = _fmax(amax, _bfly_f32(amax, m))
                sf = _ue8m0(amax)
                _st_u8(
                    ws + Int64(layout.q) + Int64(row * layout.q_features + feature),
                    _e4m3_scaled(y, sf),
                )
                if lane == 0:
                    _st_f32(
                        ws
                        + Int64(layout.partials)
                        + Int64((row * layout.parts + tile * 4 + warp) * 4),
                        ss,
                    )
                    # 128x4 swizzle: (group // 4) * 512 + row * 16 + group % 4, group = tile * 4 + warp (rows < 32).
                    _st_u8(
                        ws + Int64(layout.scales) + Int64(tile * 512 + row * 16 + warp),
                        sf,
                    )


class QnormDeferScaleGemmKernel(LowLatencyBlockscaledGemmKernel):
    """``wq_b`` whose output rows are multiplied by rsqrt(partial sums / q_features + eps); the scale operand is the
    partial sums. Only ``epilog_warp`` differs from FlashInfer's kernel."""

    def __init__(self, *, q_features: int, eps: float, **kwargs):
        super().__init__(use_scale=True, **kwargs)
        self.layout = _Layout(q_features)
        self.eps = eps

    @cute.jit
    def load_inv(self, mScale, inv):
        # The partial sums come from the previous grid: read them only after this warp's own grid wait.
        cute.arch.griddepcontrol_wait()
        parts_per_row = self.layout.parts
        per = parts_per_row // 4
        lane = cute.arch.lane_idx()
        parts = cute.make_tensor(
            mScale.iterator, cute.make_layout((TILE_ROWS * parts_per_row,))
        )
        total = Float32(0.0)
        for p in cutlass.range_constexpr(per):
            total = total + parts[(lane // 4) * parts_per_row + (lane % 4) * per + p]
        total = total + _bfly_f32(total, 1)
        total = total + _bfly_f32(total, 2)
        mine = cute.math.rsqrt(
            total * Float32(1.0 / self.layout.q_features) + Float32(self.eps)
        )
        for t in cutlass.range_constexpr(TILE_ROWS):
            inv[t] = _shfl_idx_f32(mine, Int32(4 * t))

    @cute.jit
    def epilog_warp(
        self,
        tma_epilog_full_bar,
        mma_epilog_full_bar,
        tmem_alloc_result_bar,
        tiled_mma: cute.TiledMma,
        mC_mnl: cute.Tensor,
        mScale: Optional[cute.Tensor],  # noqa: UP045
        mBias_mnl: Optional[cute.Tensor],  # noqa: UP045
        tmem_base_smem_ptr,
        mailbox_mbar,
        dsmem_mailbox_ptr,
        epi_tid: cutlass.Int32,
        mma_tile_coord_v: cutlass.Int32,
        work_tile_info,
        split_rank: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        import cutlass.utils.blackwell_helpers as sm100_utils
        from cutlass.cute.nvgpu import tcgen05
        from cutlass.pipeline import PipelineUserType, make_pipeline_state

        gC_mnl = cute.local_tile(mC_mnl, (self.cta_m, self.cta_n), (None, None, None))
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgC = thr_mma.partition_C(gC_mnl)
        acc_shape = tiled_mma.partition_shape_C((self.cta_m, self.cta_n))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)

        inv = cute.make_rmem_tensor(cute.make_layout((TILE_ROWS,)), Float32)
        cute.arch.mbarrier_arrive(tmem_alloc_result_bar)
        cute.arch.mbarrier_wait(tmem_alloc_result_bar, 0)
        self.load_inv(mScale, inv)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k),
            self.c_layout,
            self.c_dtype,
            self.acc_dtype,
            (self.cta_m, self.cta_n),
            self.use_2cta_instrs,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(
            copy_atom_t2r, tCtAcc[((None, None), 0, 0)]
        )
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tDtAcc = thr_copy_t2r.partition_S(tCtAcc[((None, None), 0, 0)])
        tDgC = thr_copy_t2r.partition_D(tCgC[((None, None), 0, 0, None, None, None)])
        epi_frag_shape = tDgC[(None, None, None, 0, 0, 0)].shape
        tDrAcc = cute.make_rmem_tensor(epi_frag_shape, self.acc_dtype)
        tDrC = cute.make_rmem_tensor(epi_frag_shape, self.c_dtype)
        tDgC = tDgC[
            (
                None,
                None,
                None,
                work_tile_info.M_idx,
                work_tile_info.N_idx,
                work_tile_info.L_idx,
            )
        ]
        coordC = cute.make_identity_tensor(mC_mnl.shape)
        gCcoord = cute.local_tile(coordC, (self.cta_m, self.cta_n), (None, None, None))
        tCcC = thr_mma.partition_C(gCcoord)
        tDcC = thr_copy_t2r.partition_D(tCcC[((None, None), 0, 0, None, None, None)])
        tDcC = tDcC[
            (
                None,
                None,
                None,
                work_tile_info.M_idx,
                work_tile_info.N_idx,
                work_tile_info.L_idx,
            )
        ]
        tDpredC = cute.make_rmem_tensor(tDcC.shape, cutlass.Boolean)
        for i in range(cute.size(tDpredC)):
            tDpredC[i] = cute.elem_less(tDcC[i], mC_mnl.shape)

        mma_epilog_state = make_pipeline_state(PipelineUserType.Consumer, 1)
        cute.arch.mbarrier_wait(
            mma_epilog_full_bar + mma_epilog_state.index, mma_epilog_state.phase
        )
        cute.copy(tiled_copy_t2r, tDtAcc, tDrAcc)
        cute.arch.fence_view_async_tmem_load()
        if cutlass.const_expr(self.split_k > 1):
            if k_tile_count == 0:
                tDrAcc.fill(0.0)
        # publishes the retired tcgen05.ld to the MMA warp's TMEM dealloc
        fi_ll_gemm._tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(tmem_alloc_result_bar)

        elems_per_thread = self._mailbox_elems_per_thread
        if self.split_k == 1:
            for i in cutlass.range_constexpr(
                elems_per_thread
            ):  # coord[1] = row of this tile
                tDrAcc[i] = tDrAcc[i] * inv[tDcC[i][1] % TILE_ROWS]
            tDrC.store(tDrAcc.load().to(self.c_dtype))
            cute.basic_copy_if(tDpredC, tDrC, tDgC)
        else:
            shard_ept = self._shard_elems_per_thread
            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    mailbox_mbar, self._mailbox_tx_total
                )
            cute.arch.barrier(barrier_id=15, number_of_threads=128)
            for peer in range(self.split_k):
                if peer != split_rank:
                    shard_start = peer * shard_ept
                    sender_idx = split_rank - (
                        1 if split_rank > cutlass.Int32(peer) else 0
                    )
                    mailbox_base = sender_idx * 128 * shard_ept
                    for i in range(shard_ept):
                        cute.arch.store_async_dsmem(
                            dsmem_mailbox_ptr + mailbox_base + i * 128 + epi_tid,
                            tDrAcc[shard_start + i].bitcast(cutlass.Int32),
                            mailbox_mbar,
                            cutlass.Int32(peer),
                        )
            fi_cute_utils.mbarrier_wait_acquire_cluster(mailbox_mbar, cutlass.Int32(0))
            my_shard_start = split_rank * shard_ept
            for s in range(self.split_k - 1):
                mailbox_base = s * 128 * shard_ept
                for i in range(shard_ept):
                    tDrAcc[my_shard_start + i] = (
                        tDrAcc[my_shard_start + i]
                        + (dsmem_mailbox_ptr + mailbox_base + i * 128 + epi_tid).load()
                    )
            for i in cutlass.range_constexpr(elems_per_thread):
                tDrAcc[i] = tDrAcc[i] * inv[tDcC[i][1] % TILE_ROWS]
            for i in range(elems_per_thread):
                if i < my_shard_start or i >= my_shard_start + shard_ept:
                    tDpredC[i] = cutlass.Boolean(False)
            tDrC.store(tDrAcc.load().to(self.c_dtype))
            cute.basic_copy_if(tDpredC, tDrC, tDgC)


class QnormDeferWorkspace:
    """One layer's workspace; allocate once (zeroed) and refresh gamma after weights load."""

    def __init__(self, q_features: int, device: torch.device):
        self.layout = _Layout(q_features)
        self.buffer = torch.zeros(self.layout.size, dtype=torch.uint8, device=device)

    def set_gamma(self, gamma: torch.Tensor) -> None:
        lay = self.layout
        self.buffer[lay.gamma : lay.gamma + lay.q_features * 2].view(
            torch.bfloat16
        ).copy_(gamma)

    def q_mxfp8(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """wq_b's operands: e4m3 [rows, q_features] and the flat swizzled scales."""
        lay = self.layout
        q = self.buffer[lay.q : lay.q + TILE_ROWS * lay.q_features].view(
            torch.float8_e4m3fn
        )
        return q.view(TILE_ROWS, lay.q_features)[:rows], self.buffer[
            lay.scales : lay.size
        ]

    def partials(self) -> torch.Tensor:
        lay = self.layout
        return (
            self.buffer[lay.partials : lay.q]
            .view(torch.float32)
            .view(TILE_ROWS, lay.parts)
        )


def _ptr(dtype, address: int, align: int):
    return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)


_COMPILED: dict[tuple, object] = {}


def _compile(
    kind: str, tactic: Tactic, q_features: int, eps: float, device: torch.device
):
    key = (kind, tuple(tactic), q_features, eps, device.index)
    compiled = _COMPILED.get(key)
    if compiled is not None:
        return compiled
    cta_k, ab_stages, sfb_tmem_stages, split_k = tactic
    args = dict(
        acc_dtype=cutlass.Float32,
        mma_tiler_mnk=(128, TILE_ROWS, cta_k),
        num_ab_stage=ab_stages,
        num_sfb_tmem_stage=sfb_tmem_stages,
        sf_vec_size=32,
        use_pdl=True,
        split_k=split_k,
    )
    if kind == "quant":
        gemm = QnormDeferQuantGemmKernel(q_features=q_features, **args)
    else:
        gemm = QnormDeferScaleGemmKernel(q_features=q_features, eps=eps, **args)
    with torch.accelerator.device_index(device.index):
        compiled = cute.compile(
            gemm,
            _ptr(cutlass.Float8E4M3FN, 16, 16),
            _ptr(cutlass.Float8E8M0FNU, 32, 32),
            _ptr(cutlass.Float8E4M3FN, 16, 16),
            _ptr(cutlass.Float8E8M0FNU, 16, 16),
            _ptr(cutlass.BFloat16, 16, 16),
            _ptr(cutlass.Float32, 16, 16),
            None,
            tuple(Int32(v) for v in (128, TILE_ROWS, cta_k, 1)),
            make_fake_stream(),
        )
    _COMPILED[key] = compiled
    return compiled


def _launch(compiled, weight, weight_scale, a, a_scale, out, operand) -> None:
    n, k = weight.shape
    compiled(
        _ptr(cutlass.Float8E4M3FN, weight.data_ptr(), 16),
        _ptr(cutlass.Float8E8M0FNU, weight_scale.data_ptr(), 32),
        _ptr(cutlass.Float8E4M3FN, a.data_ptr(), 16),
        _ptr(cutlass.Float8E8M0FNU, a_scale.data_ptr(), 16),
        _ptr(cutlass.BFloat16, out.data_ptr(), 16),
        _ptr(cutlass.Float32, operand.data_ptr(), 16),
        None,
        (Int32(n), Int32(a.shape[0]), Int32(k), Int32(1)),
        current_cu_stream(),
    )


def precompile(
    workspace: QnormDeferWorkspace,
    tactic_a: Tactic,
    tactic_b: Tactic,
    eps: float,
    wq_b_weight: torch.Tensor,
) -> None:
    """Compile the wqkv_a and wq_b kernels of these tactics; before graph capture."""
    q_features = workspace.layout.q_features
    _compile("quant", tactic_a, q_features, 0.0, wq_b_weight.device)
    _compile("scale", tactic_b, q_features, eps, wq_b_weight.device)


def qnorm_defer_wqkv_a(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    a: torch.Tensor,
    a_scale: torch.Tensor,
    workspace: QnormDeferWorkspace,
    tactic: Tactic,
) -> torch.Tensor:
    """``a @ weight^T`` (bf16, as the plain GEMM) whose epilogue fills ``workspace`` for :func:`qnorm_defer_wq_b`.
    ``tactic`` must be split-K 4 or 8 and ``a`` at most 8 rows of e4m3 with swizzled scales."""
    out = torch.empty(
        (a.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=a.device
    )
    compiled = _compile("quant", tactic, workspace.layout.q_features, 0.0, a.device)
    _launch(
        compiled,
        weight,
        weight_scale.reshape(-1),
        a,
        a_scale.reshape(-1),
        out,
        workspace.buffer,
    )
    return out


def qnorm_defer_wq_b(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    workspace: QnormDeferWorkspace,
    rows: int,
    eps: float,
    tactic: Tactic,
) -> torch.Tensor:
    """``norm(q) gamma @ weight^T`` from the workspace :func:`qnorm_defer_wqkv_a` filled (bf16 [rows, N])."""
    q, scales = workspace.q_mxfp8(rows)
    out = torch.empty((rows, weight.shape[0]), dtype=torch.bfloat16, device=q.device)
    compiled = _compile("scale", tactic, workspace.layout.q_features, eps, q.device)
    _launch(
        compiled, weight, weight_scale.reshape(-1), q, scales, out, workspace.partials()
    )
    return out


__all__ = [
    "precompile",
    "QnormDeferQuantGemmKernel",
    "RowShardedSplitKGemmKernel",
    "QnormDeferScaleGemmKernel",
    "QnormDeferWorkspace",
    "qnorm_defer_wq_b",
    "qnorm_defer_wqkv_a",
]
