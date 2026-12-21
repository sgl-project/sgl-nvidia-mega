# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""FP32-output variant of flashinfer's sm100 cluster split-K BF16 GEMM (dense_bf16_gemm_sm100_splitk).

The kernel is generic in its output dtype (epilogue c_dtype = mC.element_type; partials and the DSMEM reduction are
FP32, cast once at the store), but flashinfer's wrapper compiles every operand with one dtype (BF16/FP16 only). This
compiles the same SplitKDenseGemmKernel with BF16 A/B and an FP32 C, for an FP32-logits LM head
(MuseSpark1xLogitsProcessor: torch.mm(h.bf16, W.T, out_dtype=fp32)). Same math as the BF16 kernel minus the final
FP32->BF16 rounding. No bias. run(a[M,K] bf16, b[K,N] bf16 (= W.T view), out[M,N] fp32, pdl, tactic).
"""

import functools

import torch


def _sk():
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as SK

    return SK


@functools.cache
def _compiled(device_index, tactic, use_pdl, leading_dims):
    SK = _sk()
    m, n, k, batch = 64, 8, SK._CTA_K, 1
    a_l, b_l, c_l = leading_dims
    with torch.cuda.device(device_index):
        tens = tuple(
            SK._from_dlpack_dynamic(SK._make_layout_tensor(shape, dt, ld), ld)
            for shape, dt, ld in (
                ((batch, n, k), torch.bfloat16, a_l),
                ((batch, k, m), torch.bfloat16, b_l),
                ((batch, n, m), torch.float32, c_l),
            )
        )
        return SK.cute_ext.compile(
            SK._bmm_no_bias,
            SK.SplitKDenseGemmKernel(
                tactic=tactic,
                use_pdl=use_pdl,
                has_bias=False,
                arch=SK._arch(device_index),
            ),
            *tens,
            SK._cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


def check(a, b, out, tactic):
    SK = _sk()
    if (
        a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or out.dtype != torch.float32
    ):
        raise ValueError("sk32: a, b bf16 and out fp32 required")
    if (
        a.dim() != 2
        or b.dim() != 2
        or out.dim() != 2
        or not a.is_contiguous()
        or not out.is_contiguous()
        or not b.t().is_contiguous()
    ):
        raise ValueError(
            "sk32: row-major a/out and column-major b (= W.T of a row-major W) required"
        )
    if any(t.data_ptr() % 32 for t in (a, b, out)):
        raise ValueError("sk32: 32-byte alignment required")
    m, k = a.shape
    n = b.shape[1]
    if b.shape[0] != k or tuple(out.shape) != (m, n):
        raise ValueError("sk32: shape mismatch")
    SK.validate_tactic(
        tactic, m, n, k, smem_capacity=SK._smem_capacity_bytes(a.get_device())
    )
    return m, n, k


def run(a, b, out, pdl, tactic, validate=True):
    SK = _sk()
    if validate:
        check(a, b, out, tactic)
    with torch.cuda.device(a.device):
        t = SK._to_cute_swap(a, b, out, None)
        fn = _compiled(a.get_device(), tactic, bool(pdl), t[4])
        fn(*t[:3], SK._cuda.CUstream(torch.cuda.current_stream(a.device).cuda_stream))
    return out


def tactic(s):
    """'64,8,1,12' -> SplitKTactic."""
    return _sk().SplitKTactic(*[int(v) for v in s.split(",")])
