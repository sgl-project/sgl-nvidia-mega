# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""m11_plugin: TP8 verify dense BF16 GEMMs at M = 8 x B on the lean split-K kernel.

The four main-stream BF16 GEMMs of a TP8 Muse Spark layer (o_proj 8192x1024, gemm_ag pre slice 512x8192, gemm_ag post
slice 1024x4096, qkv 2304x8192; N x K per rank) all reach SGLang's BF16 GEMM dispatch (UnquantizedLinearMethod.apply,
and bf16_gemm_dispatch via gemm_local). This plugin is a provider of that dispatch (``register_bf16_gemm_provider``)
and sends the exact (M, N, K) entries of ``TABLE`` to lean.run_splitk_dense (swap-AB tcgen05, weight TMA before
griddepcontrol.wait, in-cluster split-K reduce-scatter over DSMEM; need-sized SMEM). Every other call runs the stock
dispatch unchanged. Every tactic of ``TABLE`` is compiled by ``build`` (the Muse Spark build, before the KV cache is
sized); a tabled call without a compiled kernel runs stock (logged once).

``TABLE`` (row set v2c) holds the TP8 verify widths of 3 to 8 requests: the M24 / M40-64 rows.

Slot ``m11`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``): the provider registers on every GB300
and declines unless the slot runs.

Numerics: FP32 accumulation of exact K slices, fixed-order DSMEM reduce, one BF16 rounding of the FP32 sum, the same
class as the served split-K kernels (FlashInfer SplitKDense / WarpSplitK / cuBLAS splitKreduce); deterministic.
Bias / addend calls and non-contiguous or misaligned operands always run stock.
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/layers/quantization/unquant.py": ("register_bf16_gemm_provider",),
}
# The names that land with the SGLang S19 change
SGLANG_REQUIRES = {
    "srt/layers/quantization/unquant.py:register_bf16_gemm_provider": "sglang S19 P50",
}


logger = logging.getLogger("m11_plugin")


NAMES = {
    (8192, 1024): "o",
    (512, 8192): "pre",
    (1024, 4096): "post",
    (2304, 8192): "qkv",
}

# (N, K) -> {M: (mma_m, mma_n, split_k, ab_stages, pf, nacc, lean_smem[, ro])}. ro = 1: the row-owner reduce-scatter
# epilogue. Stages stay at 6-8 where a 128-CTA PDL neighbour must co-reside (9 stages leave no SMEM for it).
TABLE = {
    (2304, 8192): {
        24: (64, 32, 4, 7, 0, 1, 1),
        40: (64, 64, 4, 6, 0, 1, 1),
        48: (64, 64, 4, 6, 0, 1, 1),
        56: (64, 64, 4, 6, 0, 1, 1),
        64: (64, 64, 4, 6, 0, 1, 1),
    },
    (1024, 4096): {
        40: (64, 32, 4, 7, 0, 1, 1),
        48: (64, 32, 4, 7, 0, 1, 1),
        56: (64, 32, 4, 7, 0, 1, 1),
        64: (64, 32, 4, 7, 0, 1, 1),
    },
    (512, 8192): {
        24: (64, 32, 8, 8, 0, 1, 1, 1),
        40: (64, 64, 8, 6, 0, 1, 1, 1),
        48: (64, 64, 8, 6, 0, 1, 1, 1),
        56: (64, 64, 8, 6, 0, 1, 1, 1),
        64: (64, 64, 8, 6, 0, 1, 1, 1),
    },
}
# Why the provider did not register at plugin load ("" once it did); the flag's build reads it
HOOK_REFUSAL = "the provider did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("m11")


class _State:
    def __init__(self):
        self.compiled = frozenset()  # (m, n, k, tactic)
        self.logged = set()
        self.n_engaged = 0


_S = _State()


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("m11: " + msg, *a)


def _tactic(t):
    """(mma_m, mma_n, split_k, stages, pf, nacc, lean_smem[, ro]) -> (SplitKTactic, lean_smem)."""
    from . import lean

    ro = int(t[7]) if len(t) > 7 else 0
    return lean.SplitKTactic(t[0], t[1], t[2], t[3], t[4], 1, t[5], ro), bool(t[6])


def _entry(x, weight, bias, addend):
    """(m, n, k, tactic) for a call the current row set has a row for, else None."""
    import torch

    if (
        bias is not None
        or addend is not None
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
    ):
        return None
    if weight.dim() != 2 or not x.is_cuda:
        return None
    n, k = weight.shape
    if x.shape[-1] != k:
        return None
    m = x.numel() // k
    t = TABLE.get((n, k), {}).get(m)
    if t is None:
        return None
    if not (
        x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 32 == 0
        and weight.data_ptr() % 32 == 0
    ):
        _log_once(
            ("layout", m, n, k),
            "M %d N %d K %d: operand not contiguous / 32B aligned, stock path",
            m,
            n,
            k,
        )
        return None
    return m, n, k, t


def _run(x, weight, m, n, k, t):
    import torch

    from . import lean

    tac, lean_smem = _tactic(t)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    lean.run_splitk_dense(
        x.view(m, k), weight.t(), None, out, True, tac, lean_smem=lean_smem
    )
    return out.view(*x.shape[:-1], n)


def _provider(x, weight, bias, addend):
    """The BF16 GEMM dispatch's provider: the lean kernel's output for a tabled call, else None (stock)."""
    import torch

    e = _entry(x, weight, bias, addend) if _on() else None
    if e is None:
        return None
    m, n, k, t = e
    name = NAMES.get((n, k))
    if (m, n, k, t) not in _S.compiled:
        _log_once(
            ("nocomp", m, n, k, t),
            "%s M %d: no kernel compiled at build, stock path",
            name,
            m,
        )
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    _S.n_engaged += 1
    _log_once(
        ("use", m, n, k, t, capturing),
        "%s M %d engaged %s (%s)",
        name,
        m,
        t,
        "capture" if capturing else "eager",
    )
    return _run(x, weight, m, n, k, t)


def build(model) -> None:
    """Compile every tactic of ``TABLE`` on this rank's device (the Muse Spark build, before the KV cache is sized)."""
    import torch

    from . import lean

    dev = torch.device("cuda", torch.cuda.current_device())
    compiled = set()
    for (n, k), rows in TABLE.items():
        w = torch.empty((n, k), dtype=torch.bfloat16, device=dev)
        for m, t in rows.items():
            tac, lean_smem = _tactic(t)
            x = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            lean.prepare_splitk_dense(x, w.t(), out, True, tac, lean_smem=lean_smem)
            compiled.add((m, n, k, t))
    _S.compiled = frozenset(compiled)
    logger.warning(
        "m11: built %d rows (%d tactics)",
        len(compiled),
        len({t for *_, t in compiled}),
    )


def register():
    global HOOK_REFUSAL
    from sglang.srt.layers.quantization.unquant import register_bf16_gemm_provider

    register_bf16_gemm_provider(_provider)
    HOOK_REFUSAL = ""
    logger.warning(
        "m11 plugin loaded: dense dispatch provider (rows v2c: %d)",
        sum(len(v) for v in TABLE.values()),
    )
