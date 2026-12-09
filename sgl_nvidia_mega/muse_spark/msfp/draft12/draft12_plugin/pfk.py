"""DRAFT-12 pfk: PDL early-weight L2 prefetch for the drafter's batch_splitk-family GEMMs (P2 (a)).

Served kernels (draft3 trtops batch_splitk_gemm, conv_coef_gemm (+ DRAFT-8 ccx), gate_up_silu_gemm) already issue the
weight's first `stages` TMA k-tiles into shared memory before the activation's griddepcontrol.wait (the weight warp
never waits; the activation warp does). The rest of the CTA's weight K-slice (k-tiles stages..count) streams from HBM
only after the release, as the MMA frees stages.

pfk adds one thing: right after the weight warp issues its last pre-staged TMA k-tile, its 32 lanes issue
`cp.async.bulk.prefetch.L2.global` for the remainder of the CTA's slice (row r of the CTA tile: one contiguous segment
of (count - stages) * CTA_K * 2 bytes, optionally the first `frac` of it), still before the activation is available.
The bytes land in L2 during the PDL window (predecessor's tail, AR / fan / attention), so the post-release ring
refills hit L2. Tiles, MMA order, split-K reduce and epilogue are untouched: Q1 bitwise vs the same tactic.

Entry points mirror draft3 kern.gemm (b rows) / kern.gate_up_silu / draft8 ccx.conv_coef with a `pf` fraction.
"""
from __future__ import annotations

import functools

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cutlass_dsl import T, dsl_user_op

from sgl_nvidia_mega.muse_spark.msfp.draft3.draft3_plugin.trtops.gemm import batch_splitk_gemm as _bsk
from sgl_nvidia_mega.muse_spark.msfp.draft3.draft3_plugin.trtops.gemm import conv_coef_gemm as _cc
from sgl_nvidia_mega.muse_spark.msfp.draft3.draft3_plugin.trtops.gemm import gate_up_silu_gemm as _gu
from draft8_plugin import ccx as _cx

ROW_K = 8192  # every pfk target (kp / qkv / gate_up) has K = hidden = 8192


@dsl_user_op
def _pf_l2(addr, size, *, loc=None, ip=None):
    llvm.inline_asm(None, [Int64(addr).ir_value(loc=loc, ip=ip), Int32(size).ir_value(loc=loc, ip=ip)],
                    "cp.async.bulk.prefetch.L2.global [$0], $1;", "l,r", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _ptr_i64(ptr, *, loc=None, ip=None):
    try:
        return Int64(ptr.toint(loc=loc, ip=ip))
    except (AttributeError, TypeError):
        return Int64(llvm.ptrtoint(T.i64(), ptr.llvm_ptr, loc=loc, ip=ip))


class _PfMixin:
    """dma_warp as batch_splitk_gemm's, plus the weight warp's post-staging L2 prefetch of its slice's remainder."""

    pf_frac = 1.0

    @cute.experimental.jit
    def dma_warp(self, bar_full, bar_empty, g_tile: cute.Tensor, s_tile: cute.Tensor, cta_v_map: cute.Layout,
                 k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32, is_a: cutlass.Constexpr):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a and self.use_pdl):
            cute.arch.griddepcontrol_wait()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile_start + k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if cutlass.const_expr(is_a):
                rest = k_tile_count - stages
                if k_tile == stages - 1:
                    if rest > 0:
                        nt = cutlass.min(rest, cutlass.max(Int32(1), (rest * self.pf_num) // self.pf_den))
                        addr = _ptr_i64(g_tile[None, None, k_tile_start + stages].iterator)
                        seg = nt * (self.cta_k * 2)
                        lane = cute.arch.lane_idx()
                        for r in cutlass.range(lane, self.cta_m, 32, unroll=1):
                            _pf_l2(addr + Int64(r) * Int64(ROW_K * 2), seg)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        if cutlass.const_expr(is_a and self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        self._drain_producer(bar_empty, empty_phase, k_tile_count)


def _set_frac(obj, frac: float):
    obj.pf_num, obj.pf_den = int(round(frac * 64)), 64
    return obj


class PfBsk(_PfMixin, _bsk.BatchSplitKGemmKernel):
    pass


class PfGus(_PfMixin, _gu.GateUpSiluGemmKernel):
    pass


class PfCcx(_PfMixin, _cx.CcxKernel):
    pass


def _reprs(leading):
    m, n, k = 64, 8, _bsk.CTA_K
    return tuple(_bsk._from_dlpack_dynamic(_bsk._make_layout_tensor(shape, torch.bfloat16, d), d)
                 for shape, d in (((1, n, k), leading[0]), ((1, k, m), leading[1]), ((1, n, m), leading[2])))


def _stream():
    return _cuda.CUstream(torch.cuda.current_stream().cuda_stream)


@functools.lru_cache(maxsize=None)
def _compiled(kind: str, tactic: _bsk.BatchSplitKTactic, use_pdl: bool, leading, device: int, mode: str, frac: float):
    with torch.cuda.device(device):
        if kind == "bsk":
            op = _set_frac(PfBsk(tactic=tactic, use_pdl=use_pdl), frac)
            return cute_ext.compile(_bsk._bmm, op, *_reprs(leading), _stream())
        if kind == "gus":
            op = _set_frac(PfGus(tactic=tactic, use_pdl=use_pdl, silu_mode=mode), frac)
            return cute_ext.compile(_gu._bmm_silu, op, *_reprs(leading), _stream())
        if kind == "ccx":
            op = _set_frac(PfCcx(tactic=tactic, use_pdl=use_pdl, conv_mode=mode), frac)
            return cute_ext.compile(_cc._bmm_conv, op, *_reprs(leading), Int64(0), Int64(0), Int64(0), Int32(8),
                                    Int32(8), _stream())
    raise ValueError(kind)


def _chk_w(w):
    if w.dim() != 2 or int(w.shape[1]) != ROW_K or w.stride(0) != ROW_K or w.stride(1) != 1:
        raise ValueError(f"pfk takes a contiguous [N, {ROW_K}] weight, got {tuple(w.shape)} {w.stride()}")


def gemm(x, w, tac, pdl: bool = True, out=None, frac: float = 1.0):
    """kern.gemm for "b" rows: x [M, K] @ w [N, K].T with the weight-remainder L2 prefetch."""
    assert tac[0] == "b", tac
    _chk_w(w)
    tactic = _bsk.BatchSplitKTactic(*tac[1:])
    m, k = (int(d) for d in x.shape)
    n = int(w.shape[0])
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _bsk.validate(tactic, m, n, k)
    tensors, leading = _bsk._swapped(x, w, out)
    _compiled("bsk", tactic, bool(pdl), leading, x.get_device(), "", float(frac))(*tensors, _stream())
    return out


def gate_up_silu(x, w_i, tac, mode: str = "sgl", pdl: bool = True, out=None, frac: float = 1.0):
    _chk_w(w_i)
    tactic = _gu.fitted(_bsk.BatchSplitKTactic(*tac))
    m, k = (int(s) for s in x.shape)
    n = int(w_i.shape[0])
    err = _gu.tactic_error(tactic, m, n, k)
    if err is not None:
        raise ValueError(err)
    if out is None:
        out = torch.empty((m, n // 2), dtype=x.dtype, device=x.device)
    tensors, leading = _bsk._swapped(x, w_i[: n // 2], out)
    tensors = (_bsk._from_dlpack_dynamic(w_i.unsqueeze(0), leading[0]),) + tensors[1:]
    _compiled("gus", tactic, bool(pdl), leading, x.get_device(), mode, float(frac))(*tensors, _stream())
    return out


def conv_coef(x, w_i, base0, block: int, tac, mode: str = "sgl", pdl: bool = True, out=None, frac: float = 1.0):
    """draft8 ccx.conv_coef with the weight-remainder L2 prefetch (same outputs)."""
    _chk_w(w_i)
    tactic = _cc.fitted(_bsk.BatchSplitKTactic(*tac))
    m, k = (int(d) for d in x.shape)
    n = int(w_i.shape[0])
    _cx.validate(tactic, m, n, k)
    if out is None:
        coefficients = torch.empty((m, n), dtype=x.dtype, device=x.device)
        conv = torch.empty((m, k), dtype=x.dtype, device=x.device)
    else:
        conv, coefficients = out
    tensors, leading = _bsk._swapped(x, w_i, coefficients)
    _compiled("ccx", tactic, bool(pdl), leading, x.get_device(), mode, float(frac))(
        *tensors, Int64(x.data_ptr()), Int64(base0.data_ptr()), Int64(conv.data_ptr()), Int32(m), Int32(block),
        _stream())
    return conv, coefficients
