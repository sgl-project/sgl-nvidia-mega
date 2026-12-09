# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DMOE-19 PT19 kernel: DMOE-18's j3 served shape (cluster/dmoe18/lab/pt1.py ``_ptki``, mode 3 = prefetch.global.L2
normal, 128 B lines, grid = SM count x 512 threads). Every CTA builds the touched-local-expert bitmap from the routed
ids (smem red.or), takes the npick lowest set bits (tg's first-served experts, ascending) and issues its share of their
FC1 weight + SF prefetches with a CTA-fastest line map. Q1: an L2 hint only; no output is written except an 8-word
debug pick list from CTA 0.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutils

# no `from __future__ import annotations`: cute.struct needs the real MemRange annotations (string ones fail)
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Int32, Int64
from cutlass.cutlass_dsl import T as _T
from cutlass.cutlass_dsl import dsl_user_op

LINE = 128
THREADS = 512


def _asm(res, ops, txt, cons, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        ops,
        txt,
        cons,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pf(addr: Int64, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        loc,
        ip,
    )


@dsl_user_op
def _sts(addr: Int32, v: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def _lds(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            _T.i32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _red_or(addr: Int32, v: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
        "red.shared.or.b32 [$0], $1;",
        "r,r",
        loc,
        ip,
    )


@dsl_user_op
def _bfind(x: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            _T.i32(),
            [Int32(x).ir_value(loc=loc, ip=ip)],
            "bfind.u32 $0, $1;",
            "=r,r",
            loc,
            ip,
        )
    )


@cute.struct
class _PtS:
    bits: cute.struct.MemRange[cutlass.Int32, 32]
    picks: cute.struct.MemRange[cutlass.Int32, 8]


@cute.kernel
def _ptki(
    ids: cute.Tensor,
    nids: Int32,
    shift: Int32,
    lo: Int32,
    nloc: Int32,
    npick: Int32,
    wb: Int64,
    sfb: Int64,
    w_st: Int64,
    sf_st: Int64,
    nw: Int32,
    nsf: Int32,
    dbg: cute.Tensor,
):
    bidx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    gdim, _, _ = cute.arch.grid_dim()
    bdim, _, _ = cute.arch.block_dim()
    smem = cutils.SmemAllocator()
    st = smem.allocate(_PtS)
    bits = Int32(st.bits.data_ptr().toint())
    pk = Int32(st.picks.data_ptr().toint())
    if tidx < 32:
        _sts(bits + tidx * 4, Int32(0))
    cute.arch.sync_threads()
    for c in cutlass.range(tidx, nids, bdim, unroll=1):
        e = ((Int32(ids[c]) >> shift) & Int32(0xFFFF)) - lo
        if (e >= 0) & (e < nloc):
            _red_or(bits + (e >> 5) * 4, Int32(1) << (e & Int32(31)))
    cute.arch.sync_threads()
    if tidx == 0:
        cnt = Int32(0)
        wd = Int32(0)
        nwd = (nloc + 31) // 32
        while (wd < nwd) & (cnt < npick):
            w = _lds(bits + wd * 4)
            while (w != 0) & (cnt < npick):
                _sts(pk + cnt * 4, wd * 32 + _bfind(w & (Int32(0) - w)))
                cnt = cnt + 1
                w = w & (w - 1)
            wd = wd + 1
        while cnt < 8:
            _sts(pk + cnt * 4, Int32(-1))
            cnt = cnt + 1
    cute.arch.sync_threads()
    if (bidx == 0) & (tidx < 8):
        dbg[tidx] = _lds(pk + tidx * 4)
    per = nw + nsf
    tot = npick * per
    for c in cutlass.range(tidx * gdim + bidx, tot, gdim * bdim, unroll=1):
        j = c // per
        r = c - j * per
        e32 = _lds(pk + j * 4)
        if e32 >= 0:
            e = Int64(e32)
            if r < nw:
                _pf(wb + e * w_st + Int64(r) * LINE)
            else:
                _pf(sfb + e * sf_st + Int64(r - nw) * LINE)


@cute.jit
def _ptkil(
    ids: cute.Tensor,
    nids: Int32,
    shift: Int32,
    lo: Int32,
    nloc: Int32,
    npick: Int32,
    wb: Int64,
    sfb: Int64,
    w_st: Int64,
    sf_st: Int64,
    nw: Int32,
    nsf: Int32,
    dbg: cute.Tensor,
    grid: Int32,
    stream: cuda.CUstream,
):
    _ptki(ids, nids, shift, lo, nloc, npick, wb, sfb, w_st, sf_st, nw, nsf, dbg).launch(
        grid=[grid, 1, 1],
        block=[THREADS, 1, 1],
        smem=_PtS.size_in_bytes(),
        stream=stream,
    )


class Pt:
    """One compiled launcher per process (ids layout dynamic, every scalar a runtime arg)."""

    def __init__(self, device):
        self.device = device
        self.nsm = torch.cuda.get_device_properties(device).multi_processor_count
        self.dbg = torch.full((8,), -2, dtype=torch.int32, device=device)
        self.fn = None

    @staticmethod
    def wargs(w13, sf13):
        wbytes = w13[0].numel() * w13.element_size()
        sbytes = sf13[0].numel() * sf13.element_size()
        return (
            Int64(w13.data_ptr()),
            Int64(sf13.data_ptr()),
            Int64(w13.stride(0) * w13.element_size()),
            Int64(sf13.stride(0) * sf13.element_size()),
            Int32(wbytes // LINE),
            Int32(sbytes // LINE),
        )

    def _args(self, ids, shift, lo, nloc, npick, wa):
        flat = ids.reshape(-1)
        ct = from_dlpack(flat, assumed_align=4).mark_layout_dynamic()
        cd = from_dlpack(self.dbg, assumed_align=4).mark_layout_dynamic()
        return (
            ct,
            Int32(flat.numel()),
            Int32(shift),
            Int32(lo),
            Int32(nloc),
            Int32(npick),
            *wa,
            cd,
            Int32(self.nsm),
        )

    def compile(self, ids, shift, lo, nloc, npick, wa, stream):
        if self.fn is None:
            self.fn = cute.compile(
                _ptkil,
                *self._args(ids, shift, lo, nloc, npick, wa),
                cuda.CUstream(stream),
            )

    def launch(self, ids, shift, lo, nloc, npick, wa, stream):
        self.fn(*self._args(ids, shift, lo, nloc, npick, wa), cuda.CUstream(stream))
