# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-3 kernel entry points over the vendored TRT drafter ops (trtops/, TRT-LLM feat/musespark-open-agentx 8bd9379d).

Tactic tuples: ("d", mma_m, mma_n, split_k, stages) = flashinfer dense split-K copy (splitk_gemm.run_splitk_dense,
TRT FixedLowMGemm's plain rows, M <= 32); ("b", mma_m, mma_n, split_k, stages) = batch_splitk_gemm (TRT OnBatchSplitK
rows; M <= 256). conv_coef / gate_up_silu always run the batch_splitk kernel family; their tactic is (mma_m, mma_n,
split_k, stages) (stages cut to fit the staging tile).

Numerics: every GEMM is FP32 accumulation of exact K slices, fixed-order DSMEM reduce, one BF16 rounding (Q2 reorder
vs the stock dispatch). conv_coef "sgl" mode convolves the BF16 coefficients exactly as SGLang's Triton
dflash_grouped_conv (fma(c0, x, c1 * x_prev), FP32, one rounding); gate_up_silu "sgl" mode applies SGLang's served
SiluAndMul (JIT act_and_mul fast-math: ex2.approx.ftz + rcp.approx.ftz). So with mode sgl the fused kernels are bitwise
stock-kernel(GEMM output at the same tactic): the only numerics delta of the whole lever set is the GEMM reorder.
"""

from __future__ import annotations

import torch

from .trtops.gemm import batch_splitk_gemm as _bsk
from .trtops.gemm import conv_coef_gemm as _cc
from .trtops.gemm import gate_up_silu_gemm as _gu
from .trtops.gemm import splitk_gemm as _sk


def gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    tac,
    pdl: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """x [M, K] @ w [N, K].T -> [M, N] bf16 at tactic tac (see module doc)."""
    m = x.shape[0]
    if out is None:
        out = torch.empty((m, w.shape[0]), dtype=x.dtype, device=x.device)
    kind = tac[0]
    if kind == "b":
        return _bsk.run(x, w, out, _bsk.BatchSplitKTactic(*tac[1:]), pdl)
    if kind == "d":
        return _sk.run_splitk_dense(
            x, w.t(), None, out, pdl, _sk.SplitKTactic(*tac[1:])
        )
    raise ValueError(f"tactic {tac!r}")


def conv_coef(
    x, w_i, base0, block: int, tac, mode: str = "sgl", pdl: bool = True, out=None
):
    """(conv [M, 8192], coefficients [M, 2048] with only the side-1 half [:, 1024:] written, original order)."""
    return _cc.run(
        x, w_i, base0, block, _bsk.BatchSplitKTactic(*tac), pdl, conv_mode=mode, out=out
    )


def gate_up_silu(x, w_i, tac, mode: str = "sgl", pdl: bool = True, out=None):
    """silu(x @ gate.T) * (x @ up.T) -> [M, d] for an interleaved [2d, K] weight."""
    return _gu.run(x, w_i, _bsk.BatchSplitKTactic(*tac), pdl, silu_mode=mode, out=out)


interleave_kp = _cc.interleave
interleave_gu = _gu.interleave
