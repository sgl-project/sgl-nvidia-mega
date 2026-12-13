# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""RK-TC: TF32 tensor-core router logits ``out[T, 256] = x[T, 8192] @ w[256, 8192]^T`` for 1 <= T <= MAX_T in one
launch: SGLang's tcgen05 low-M split-K GEMM (kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_epilogue.py; in-kernel
cluster split-K, peers push FP32 partials to rank 0 through DSMEM) run on FP32 operands read as TF32 by the MMA
(``run_splitk_dense_tf32``).

Replaces cuBLAS TF32 (cutlass_80 s1688 split-K + splitKreduce, two launches). Numerics: same operand class (TF32
products, FP32 accumulation); summation order differs; deterministic (fixed peer order).

RK-PUB: ``router_logits(.., ctl=row)`` passes ``ready_words=row``: after each owner CTA's logits store (the plain store
path, so the logits are bitwise those of the plain call), its epilogue threads meet at a named barrier and one thread
does ``fence.acq_rel.gpu`` then ``st.relaxed.gpu ctl[4 + 4 b + q] = ctl[0]`` for the 8-row token blocks b and 64-expert
quarters q its tile covers (per-tile publish; no grid-wide count). ``ctl`` is one row (int32 [144]) of ``pub.ctl()``;
``ctl[0]`` is the forward's step, bumped by pub.bump() at the model forward's start.
"""

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_epilogue.py": (
        "SplitKTactic",
        "run_splitk_dense_tf32",
        "run_splitk_dense_tf32(max_m)",
        "run_splitk_dense_tf32(ready_words)",
    ),
}
# The P50-group names land with that SGLang change; until then the contract test reports them as pending
SGLANG_REQUIRES = {
    "kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_epilogue.py:run_splitk_dense_tf32": "sglang S19 P50",
    "kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_epilogue.py:run_splitk_dense_tf32(max_m)": "sglang S19 P50",
    "kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_epilogue.py:run_splitk_dense_tf32(ready_words)": "sglang S19 P50",
}

E_ALL, K_ALL, MAX_T = (
    256,
    8192,
    256,
)  # T 65-256: the B9-B32 verify rows


# T upper bound -> (mma_m, mma_n, split_k, ab_stages): best cold-L2 1-GPU tactics.
_TACTICS = (
    (8, (64, 8, 16, 4)),
    (16, (64, 8, 8, 5)),
    (48, (64, 16, 8, 4)),
    (64, (64, 8, 4, 6)),
    (128, (64, 16, 4, 5)),
    (256, (64, 32, 4, 4)),
)


def tactic_for(t, pub=False):
    """The tactic of T rows; ``pub`` (the RK-PUB call) takes the same table."""
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        SplitKTactic,
    )

    for hi, tac in _TACTICS:
        if t <= hi:
            return SplitKTactic(*tac)
    raise ValueError(f"m9 rk_tc: no tactic for T={t}")


def covered(x, w):
    return (
        x.is_cuda
        and x.dtype == torch.float32
        and w.dtype == torch.float32
        and x.dim() == 2
        and w.dim() == 2
        and 1 <= x.shape[0] <= MAX_T
        and x.shape[1] == K_ALL
        and tuple(w.shape) == (E_ALL, K_ALL)
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 32 == 0
        and w.is_contiguous()
        and w.data_ptr() % 32 == 0
        and x.device == w.device
    )


def router_logits(x, w, out=None, ctl=None):
    """``ctl`` (RK-PUB): one int32 [144] row of ``pub.ctl()``; the same logits plus its ready words."""
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        run_splitk_dense_tf32,
    )

    t = x.shape[0]
    if out is None:
        out = torch.empty(t, E_ALL, dtype=torch.float32, device=x.device)
    run_splitk_dense_tf32(
        x,
        w.t(),
        out,
        pdl=True,
        tactic=tactic_for(t, pub=ctl is not None),
        max_m=MAX_T,
        ready_words=ctl,
    )
    return out
