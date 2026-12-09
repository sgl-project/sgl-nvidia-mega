# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""E1-R route-and-publish, a small CuTe DSL kernel on the router's (side) stream.

It runs right after the router, concurrently with the expert input's all-gather on the main stream, and replaces
SGLang's ``muse_spark_route_warp`` + m9 a2-P (place_ + populate) for the persistent expert kernel's E1-R build
(``logit_route = 3``): one warp per token computes route_warp's MuseSpark top-8 statement for statement (sigmoid
scores, + e_score_correction bias for the ranking, 8 rounds of redux max / redux min over the lanes' sorted keys,
weights = the unbiased sigmoid summed in selection order, ``w * div.full(2.5, sum + 1e-15)``, BF16 RN; rows at or
past the valid count get id -1 and weight 0), then

* stores the BF16 weights ``w [T, 8]`` (the finalize's expert weights), and
* publishes each (token, k) as one tagged 64-bit word ``(packed, epoch)``, ``packed = (global id << 16) | bf16``
  (route_warp's packed word; padded rows ``0xffff0000``), with one single-copy-atomic relaxed store.

The tag is the launch epoch the next expert launch on that workspace will use (its CTA 0 counter + 1, never 0, as
``_next_epoch``): the side stream forks after the previous expert launch, so that counter is final here, and the
expert kernel stores its new epoch only after it has seen every tag. The expert kernel (main stream, launched early
behind fp4_quant) polls the words, places in-kernel and streams. Small CTAs (2 warps, no shared memory) so they
co-reside with the expert kernel's one CTA per SM: the expert kernel's poll can never starve this kernel of an SM.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from ._persistent_experts import ptx

TOP_K = 8
WARPS = 2


class RoutePublish:
    def __init__(
        self,
        max_rows: int = 32,
        pdl: int = 0,
        scale: float = 2.5,
        logit_scale: float = 1.0,
    ):
        """``scale`` = route_warp's route_scale, ``logit_scale`` = its router_output_multiplier (applied to the logit
        before the sigmoid, ``x *= logit_scale`` in FP32), both as the launcher's FP32 ``float`` parameters."""
        import struct

        assert max_rows % WARPS == 0
        self.ctas = max_rows // WARPS
        self.pdl = int(pdl)
        self.scale = struct.unpack("<f", struct.pack("<f", float(scale)))[0]
        self.logit_scale = struct.unpack("<f", struct.pack("<f", float(logit_scale)))[0]

    @cute.kernel
    def kernel(
        self,
        logits_addr: Int64,
        bias_addr: Int64,
        nv_addr: Int64,
        epoch_addr: Int64,
        tag_addr: Int64,
        wout_addr: Int64,
        num_tokens: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        tidx = Int32(tidx)
        warp = tidx // 32
        lane = tidx % 32
        t = Int32(cta) * WARPS + warp
        if cutlass.const_expr(self.pdl != 0):
            cute.arch.griddepcontrol_wait()
        if t < num_tokens:
            nv = num_tokens
            if nv_addr != Int64(0):
                v = Int32(ptx.ld_u32(nv_addr))
                if v < nv:
                    nv = v
            epoch = ptx.ld_relaxed_gpu_u32(epoch_addr) + Uint32(1)
            if epoch == Uint32(0):
                epoch = Uint32(1)
            bias = ptx.ld_nc_v4_f32(bias_addr + Int64(lane) * 32) + ptx.ld_nc_v4_f32(
                bias_addr + Int64(lane) * 32 + 16
            )
            row = logits_addr + Int64(t) * 1024 + Int64(lane) * 32
            x = ptx.ld_relaxed_gpu_v4_f32(row) + ptx.ld_relaxed_gpu_v4_f32(row + 16)
            lane_u = Uint32(lane)
            okey = []
            oval = []
            for j in cutlass.range_constexpr(TOP_K):
                xj = x[j]
                if cutlass.const_expr(self.logit_scale != 1.0):
                    xj = ptx.mul_rn(xj, cutlass.Float32(self.logit_scale))
                vj, kj = ptx.muse_score(xj, bias[j])
                okey.append(kj)
                oval.append(ptx.f32_bits(vj))
            key = list(okey)
            # the lane's keys sorted descending (19-comparator network; equal keys are equal words)
            for a, b in (
                (0, 2),
                (1, 3),
                (4, 6),
                (5, 7),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
                (0, 1),
                (2, 3),
                (4, 5),
                (6, 7),
                (2, 4),
                (3, 5),
                (1, 4),
                (3, 6),
                (1, 2),
                (3, 4),
                (5, 6),
            ):
                hi_ = ptx.umax_u32(key[a], key[b])
                lo_ = ptx.umin_u32(key[a], key[b])
                key[a] = hi_
                key[b] = lo_
            my_key = Uint32(0)
            my_lane = Uint32(0)
            my_run = Uint32(0)
            prev_key = Uint32(0)
            prev_lane = Uint32(32)
            run = Uint32(0)
            for k in cutlass.range_constexpr(TOP_K):
                m = ptx.redux_max_u32(key[0])
                winner = ptx.redux_min_u32(
                    ptx.sel_eq_u32(key[0], m, lane_u, Uint32(32))
                )
                for j in cutlass.range_constexpr(TOP_K - 1):
                    key[j] = ptx.sel_eq_u32(lane_u, winner, key[j + 1], key[j])
                key[TOP_K - 1] = ptx.sel_eq_u32(
                    lane_u, winner, Uint32(0), key[TOP_K - 1]
                )
                run = ptx.sel_eq_u32(
                    winner,
                    prev_lane,
                    ptx.sel_eq_u32(m, prev_key, run + Uint32(1), Uint32(0)),
                    Uint32(0),
                )
                prev_key = m
                prev_lane = winner
                my_key = ptx.sel_eq_u32(lane_u, Uint32(k), m, my_key)
                my_lane = ptx.sel_eq_u32(lane_u, Uint32(k), winner, my_lane)
                my_run = ptx.sel_eq_u32(lane_u, Uint32(k), run, my_run)
            # resolve (lanes 0..7): the my_run-th key equal to my_key among lane my_lane's keys in id order, its value
            hits = Uint32(0)
            for j in cutlass.range_constexpr(TOP_K):
                kj = ptx.shfl_idx_u32(okey[j], my_lane)
                hits = hits | ptx.sel_eq_u32(kj, my_key, Uint32(1 << j), Uint32(0))
            for r in cutlass.range_constexpr(TOP_K - 1):
                hits = ptx.sel_lt_u32(
                    Uint32(r), my_run, hits & (hits - Uint32(1)), hits
                )
            low = hits & (Uint32(0) - hits)
            jj = ptx.popc_u32(low - Uint32(1)) & 7
            wbits = Uint32(0)
            for j in cutlass.range_constexpr(TOP_K):
                vj = ptx.shfl_idx_u32(oval[j], my_lane)
                wbits = ptx.sel_eq_u32(Uint32(jj), Uint32(j), vj, wbits)
            wbits = ptx.sel_lt_u32(lane_u, Uint32(TOP_K), wbits, Uint32(0))
            w = ptx.bits_f32(wbits)
            total = ptx.shfl_idx_f32(w, 0)
            for k in cutlass.range_constexpr(1, TOP_K):
                total = ptx.add_rn(total, ptx.shfl_idx_f32(w, k))
            if cutlass.const_expr(self.scale == 2.5):
                wb = ptx.muse_weight(w, total)
            else:
                wb = ptx.muse_weight_scaled(w, total, self.scale)
            if lane < TOP_K:
                expert = Int32(my_lane) * TOP_K + Int32(jj)
                packed = (Uint32(expert) << Uint32(16)) | wb
                if t >= nv:
                    packed = Uint32(0xFFFF0000)
                    wb = Uint32(0)
                ptx.st_u16(wout_addr + Int64(t * TOP_K + lane) * 2, wb)
                ptx.st_relaxed_gpu_u64_pair(
                    tag_addr + Int64(t * TOP_K + lane) * 8, packed, epoch
                )

    @cute.jit
    def run(
        self,
        logits_addr: Int64,
        bias_addr: Int64,
        nv_addr: Int64,
        epoch_addr: Int64,
        tag_addr: Int64,
        wout_addr: Int64,
        num_tokens: Int32,
        stream,
    ):
        self.kernel(
            logits_addr, bias_addr, nv_addr, epoch_addr, tag_addr, wout_addr, num_tokens
        ).launch(
            grid=[self.ctas, 1, 1],
            block=[32 * WARPS, 1, 1],
            stream=stream,
            use_pdl=bool(self.pdl),
        )
