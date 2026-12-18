# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# This file has been modified from its original version (trimmed to the FP32 and BF16
# helpers the MiniMax-M3.1 front and FC1 call; the front kernel of the original and
# its MXFP8 quantization are not carried).
# Adapted from vLLM's
# vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_front_cute.py
# (vllm-project/vllm@ddd43a54).
#
# The MXFP8 quantization helpers below (abs_max_bf16x2 through
# bf16x4_to_e4m3x4) are adapted from FlashInfer
# (flashinfer/quantization/quantization_cute_dsl_utils.py and
# flashinfer/cute_dsl/fp4_common.py, flashinfer-python 0.7.1), which carry the
# notice below. Modified by the vLLM contributors: helpers are merged and
# renamed. Of them this file carries abs_max_bf16x2, max_bf16x2, bf16x2_max_to_f32
# and max_f32.
#
# Copyright (c) 2025 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# FlashInfer's NOTICE: FlashInfer / Copyright 2025-2026 NVIDIA /
# Copyright 2023-2026 FlashInfer community (https://flashinfer.ai/)
"""PTX helpers the low-batch front (``front_cute.py``) and FC1 (``gemm_cute.py``)
share: an FP32 add and maximum the compiler may not contract or reorder, and the
absolute maximum of packed BF16 pairs with its conversion to FP32. Every operation is
spelled out in inline PTX, so the quantization that uses them rounds the same way on
every build."""

from cutlass import (
    Float32,
    Uint32,
)
from cutlass._mlir.dialects import (
    llvm,
)
from cutlass.cutlass_dsl import (
    T,
    dsl_user_op,
)


def _asm(result, operands: list, text: str, constraints: str, loc, ip):
    """A side-effect-free PTX inline assembly operation."""
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _f32(value, loc, ip):
    """IR value of a Float32."""
    return Float32(value).ir_value(loc=loc, ip=ip)


def _u32(value, loc, ip):
    """IR value of a Uint32."""
    return Uint32(value).ir_value(loc=loc, ip=ip)


@dsl_user_op
def add_f32(a, b, *, loc=None, ip=None) -> Float32:
    """`a + b`, round to nearest, no contraction."""
    operands = [_f32(a, loc, ip), _f32(b, loc, ip)]
    return Float32(_asm(T.f32(), operands, "add.f32 $0, $1, $2;", "=f,f,f", loc, ip))


# ---- MXFP8 quantization (FlashInfer's linear layout, two threads per block)


@dsl_user_op
def abs_max_bf16x2(a, b, *, loc=None, ip=None) -> Uint32:
    """Lane-wise `max(|a|, |b|)` of two BF16 pairs."""
    return Uint32(
        _asm(
            T.i32(),
            [_u32(a, loc, ip), _u32(b, loc, ip)],
            "{\n.reg .b32 x, y;\nand.b32 x, $1, 0x7FFF7FFF;\n"
            "and.b32 y, $2, 0x7FFF7FFF;\nmax.bf16x2 $0, x, y;\n}",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def max_bf16x2(a, b, *, loc=None, ip=None) -> Uint32:
    """Lane-wise max of two BF16 pairs."""
    operands = [_u32(a, loc, ip), _u32(b, loc, ip)]
    return Uint32(_asm(T.i32(), operands, "max.bf16x2 $0, $1, $2;", "=r,r,r", loc, ip))


@dsl_user_op
def bf16x2_max_to_f32(x, *, loc=None, ip=None) -> Float32:
    """The larger of a BF16 pair, as FP32."""
    return Float32(
        _asm(
            T.f32(),
            [_u32(x, loc, ip)],
            "{\n.reg .b32 lo, hi;\n.reg .f32 f0, f1;\nand.b32 lo, $1, 0xFFFF;\n"
            "shr.b32 hi, $1, 16;\nshl.b32 lo, lo, 16;\nshl.b32 hi, hi, 16;\n"
            "mov.b32 f0, lo;\nmov.b32 f1, hi;\nmax.f32 $0, f0, f1;\n}",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def max_f32(a, b, *, loc=None, ip=None) -> Float32:
    """`max(a, b)` (no flush)."""
    operands = [_f32(a, loc, ip), _f32(b, loc, ip)]
    return Float32(_asm(T.f32(), operands, "max.f32 $0, $1, $2;", "=f,f,f", loc, ip))
