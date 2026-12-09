# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""tapcast: the DFlash tap cast (fp32 stream [M, H] -> bf16) written straight into a column slice of the packed
[M, n x H] aux buffer, in CuTe DSL.

torch's `buf[:, lo:hi].copy_(stream)` (fp32 -> bf16 into a strided destination) takes TensorIterator's non-vectorised
offset-calculator path. This kernel keeps the contiguous cast's memory pattern (one 256-bit load of 8 fp32, one
128-bit store of 8 bf16 per thread) and only changes the destination address.
Numerics: Q1. cvt.rn.bf16x2.f32 is the same round-to-nearest-even as torch's c10::BFloat16 device conversion
(__float2bfloat16_rn), so the result is bitwise the stock cast.
Contract: src fp32 contiguous [M, H], 32 B aligned; dst bf16 with unit column stride, row stride ld (elements),
16 B aligned row starts; H % 8 == 0. No PDL (the neighbours are torch kernels)."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

NT = 256
_CACHE: dict = {}


@dsl_user_op
def _ld256(addr, *, loc=None, ip=None):
    """ld.global.v8.b32 (sm_100+): 8 fp32 words of the stream (read once, no cache hint)."""
    sty = llvm.StructType.get_literal([T.i32()] * 8)
    r = llvm.inline_asm(
        sty,
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), r, [i], loc=loc, ip=ip)) for i in range(8)
    ]


@dsl_user_op
def _st128(addr, w, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)]
        + [Uint32(x).ir_value(loc=loc, ip=ip) for x in w],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _cvt2(lo, hi, *, loc=None, ip=None):
    """(lo, hi) fp32 bit patterns -> one bf16x2 word, lo in bits 0..15 (cvt.rn.bf16x2.f32 d, a, b puts a high)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(lo).ir_value(loc=loc, ip=ip), Uint32(hi).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 a, b; mov.b32 a, $1; mov.b32 b, $2; cvt.rn.bf16x2.f32 $0, b, a; }",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class TapCast:
    def __init__(self, hidden: int):
        assert hidden % 8 == 0
        self.vpr = hidden // 8  # 8-element vectors per row

    @cute.jit
    def __call__(
        self,
        src: cute.Pointer,
        dst: cute.Pointer,
        total: Int32,
        ld_bytes: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(src, dst, total, ld_bytes).launch(
            grid=[(total + NT - 1) // NT, 1, 1], block=[NT, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self, src: cute.Pointer, dst: cute.Pointer, total: Int32, ld_bytes: Int32
    ):
        g = cute.arch.block_idx()[0] * NT + cute.arch.thread_idx()[0]
        if g < total:
            row = g // self.vpr
            v = g - row * self.vpr
            w = _ld256(src.toint() + Int64(g) * 32)
            o = [_cvt2(w[2 * i], w[2 * i + 1]) for i in range(4)]
            _st128(dst.toint() + Int64(row) * Int64(ld_bytes) + Int64(v) * 16, o)


def _p():
    from cutlass.cute.runtime import make_ptr

    return lambda t=None: make_ptr(
        Uint32,
        16 if t is None else t.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )


def compiled(hidden: int):
    if hidden not in _CACHE:
        import torch

        p = _p()
        st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        _CACHE[hidden] = cute.compile(
            TapCast(hidden),
            p(),
            p(),
            Int32(8),
            Int32(16),
            st,
            options="--enable-tvm-ffi",
        )
    return _CACHE[hidden]


def eligible(src, dst) -> str | None:
    import torch

    if (
        src.dtype != torch.float32
        or dst.dtype != torch.bfloat16
        or src.dim() != 2
        or dst.dim() != 2
    ):
        return "dtype/rank"
    if (
        src.shape != dst.shape
        or not src.is_contiguous()
        or dst.stride(1) != 1
        or src.shape[1] % 8
    ):
        return "layout"
    if src.data_ptr() % 32 or dst.data_ptr() % 16 or (dst.stride(0) * 2) % 16:
        return "alignment"
    if src.numel() // 8 >= 2**31:
        return "size"
    return None


def tap_cast(src, dst):
    """dst[:, :] = src.to(bf16) for a 2-D column slice dst (unit column stride). Caller checks eligible()."""
    import torch
    from cutlass.cute.runtime import make_ptr

    m, h = src.shape
    if m == 0:
        return dst
    u = lambda t: make_ptr(
        Uint32, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
    )
    compiled(h)(
        u(src),
        u(dst),
        Int32(m * (h // 8)),
        Int32(dst.stride(0) * 2),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    return dst
