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


def gemm(x: torch.Tensor, w: torch.Tensor, tac, pdl: bool = True, out: torch.Tensor | None = None) -> torch.Tensor:
    """x [M, K] @ w [N, K].T -> [M, N] bf16 at tactic tac (see module doc)."""
    m = x.shape[0]
    if out is None:
        out = torch.empty((m, w.shape[0]), dtype=x.dtype, device=x.device)
    kind = tac[0]
    if kind == "b":
        return _bsk.run(x, w, out, _bsk.BatchSplitKTactic(*tac[1:]), pdl)
    if kind == "d":
        return _sk.run_splitk_dense(x, w.t(), None, out, pdl, _sk.SplitKTactic(*tac[1:]))
    raise ValueError(f"tactic {tac!r}")


def conv_coef(x, w_i, base0, block: int, tac, mode: str = "sgl", pdl: bool = True, out=None):
    """(conv [M, 8192], coefficients [M, 2048] with only the side-1 half [:, 1024:] written, original order)."""
    return _cc.run(x, w_i, base0, block, _bsk.BatchSplitKTactic(*tac), pdl, conv_mode=mode, out=out)


def gate_up_silu(x, w_i, tac, mode: str = "sgl", pdl: bool = True, out=None):
    """silu(x @ gate.T) * (x @ up.T) -> [M, d] for an interleaved [2d, K] weight."""
    return _gu.run(x, w_i, _bsk.BatchSplitKTactic(*tac), pdl, silu_mode=mode, out=out)


interleave_kp = _cc.interleave
interleave_gu = _gu.interleave


def deinterleave_kp_(w: torch.Tensor) -> torch.Tensor:
    """Inverse of interleave_kp, in place (side 0 rows [group][tap] -> [tap][group])."""
    s = _cc.SIDE_ROWS
    side0 = w[:s].view(_cc.GROUPS, _cc.TAPS, -1).transpose(0, 1).reshape(s, -1).clone()
    w[:s].copy_(side0)
    return w


def interleave_kp_(w: torch.Tensor) -> torch.Tensor:
    """interleave_kp in place (one side-0 sized temporary)."""
    s = _cc.SIDE_ROWS
    side0 = w[:s].view(_cc.TAPS, _cc.GROUPS, -1).transpose(0, 1).reshape(s, -1).clone()
    w[:s].copy_(side0)
    return w


def interleave_gu_(w: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """interleave_gu in place: [gate; up] [2d, K] -> rows (2c, 2c+1) = (gate c, up c); a full-size temporary is
    avoided by permuting through one [2d, chunk]-column temporary at a time."""
    d = w.shape[0] // 2
    for c0 in range(0, w.shape[1], chunk):
        col = w[:, c0:c0 + chunk]
        tmp = torch.stack((col[:d], col[d:]), dim=1).reshape(2 * d, -1)
        col.copy_(tmp)
    return w


def kp_fallback_coef(coef_i: torch.Tensor, m: int) -> torch.Tensor:
    """A stock-layout coefficient tensor [M, 2, taps, groups] from the GEMM output of an interleaved kp weight."""
    s = _cc.SIDE_ROWS
    side0 = coef_i[:, :s].view(m, _cc.GROUPS, _cc.TAPS).transpose(1, 2)
    side1 = coef_i[:, s:].view(m, _cc.TAPS, _cc.GROUPS)
    return torch.stack((side0, side1), dim=1)


def gu_fallback(y_i: torch.Tensor) -> torch.Tensor:
    """Stock [gate | up] layout [M, 2d] from the GEMM output of an interleaved gu weight."""
    m, n = y_i.shape
    return y_i.view(m, n // 2, 2).transpose(1, 2).reshape(m, n)


def tactic_ok(kind: str, tac, m: int, n: int, k: int) -> str | None:
    """None if the kernel takes (m, n, k) at tac, else the reason."""
    try:
        if kind == "gemm":
            if tac[0] == "b":
                _bsk.validate(_bsk.BatchSplitKTactic(*tac[1:]), m, n, k)
            else:
                if m > 32:
                    return "dense split-K takes M <= 32"
                _sk.validate_tactic(_sk.SplitKTactic(*tac[1:]), m, n, k)
        elif kind == "cc":
            _cc.validate(_cc.fitted(_bsk.BatchSplitKTactic(*tac)), m, n, k)
        elif kind == "gu":
            e = _gu.tactic_error(_gu.fitted(_bsk.BatchSplitKTactic(*tac)), m, n, k)
            if e:
                return e
    except Exception as e:  # noqa: BLE001
        return repr(e)[:200]
    return None
