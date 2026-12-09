# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""m11_plugin: TP8 verify dense BF16 GEMMs at M = 8 x B on the lean split-K kernel.

The four main-stream BF16 GEMMs of a TP8 Muse Spark layer (o_proj 8192x1024, gemm_ag pre slice 512x8192, gemm_ag post
slice 1024x4096, qkv 2304x8192; N x K per rank) all reach `unquant._bf16_gemm_dispatch_impl` (UnquantizedLinearMethod
.apply, and bf16_gemm_dispatch via gemm_local). This plugin wraps that module global (AROUND) and sends the exact
(M, N, K) entries of the active row set to lean.run_splitk_dense (swap-AB tcgen05, weight TMA before
griddepcontrol.wait, in-cluster split-K reduce-scatter over DSMEM; need-sized SMEM). Every other call runs the stock
dispatch unchanged. A tabled kernel is compiled on its first eager call; a tabled call first seen inside a graph
capture with no compiled kernel falls back to stock (logged once).

  M11_D_SET=<set>   row set: "v2f" (default: the M64 rows only) or "v2c" (also the M24 / M40-56 rows); any other value
                    uses the default.

Numerics: FP32 accumulation of exact K slices, fixed-order DSMEM reduce, one BF16 rounding of the FP32 sum, the same
class as the served split-K kernels (FlashInfer SplitKDense / WarpSplitK / cuBLAS splitKreduce); deterministic.
Bias / addend calls and non-contiguous or misaligned operands always run stock.
"""

from __future__ import annotations

import logging
import os

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("m11_plugin")

# The load line names the release and a content md5 of this package's *.py files.
RELEASE = "v3c+v3i"


def _pkg_md5():
    import hashlib

    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rows = "".join(
            "%s  ./m11_plugin/%s\n"
            % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
            for f in sorted(os.listdir(d))
            if f.endswith(".py")
        )
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]


NAMES = {
    (8192, 1024): "o",
    (512, 8192): "pre",
    (1024, 4096): "post",
    (2304, 8192): "qkv",
}

# (N, K) -> {M: (mma_m, mma_n, split_k, ab_stages, pf, nacc, lean_smem[, ro])}. ro = 1: the row-owner reduce-scatter
# epilogue. Stages stay at 6-8 where a 128-CTA PDL neighbour must co-reside (9 stages leave no SMEM for it).
TABLE_V2C = {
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
# v2f: the M64 rows of v2c only.
TABLE_V2F = {
    nk: {m: t for m, t in ms.items() if m == 64} for nk, ms in TABLE_V2C.items()
}

DEFAULT_SET = "v2f"


class _State:
    def __init__(self):
        self.sets = {"v2c": TABLE_V2C, "v2f": TABLE_V2F}
        self.compiled = set()  # (m, n, k, tactic)
        self.logged = set()
        self.lean = None
        self.n_engaged = 0

    def table(self):
        return self.sets.get(
            os.environ.get("M11_D_SET", DEFAULT_SET) or DEFAULT_SET,
            self.sets[DEFAULT_SET],
        )


_S = _State()


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("m11: " + msg, *a)


def _lean():
    if _S.lean is None:
        from . import lean

        _S.lean = lean
    return _S.lean


def _tactic(t):
    """(mma_m, mma_n, split_k, stages, pf, nacc, lean_smem[, ro]) -> (SplitKTactic, lean_smem)."""
    L = _lean()
    ro = int(t[7]) if len(t) > 7 else 0
    return L.SplitKTactic(t[0], t[1], t[2], t[3], t[4], 1, t[5], ro), bool(t[6])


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
    t = _S.table().get((n, k), {}).get(m)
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

    tac, lean_smem = _tactic(t)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _lean().run_splitk_dense(
        x.view(m, k), weight.t(), None, out, True, tac, lean_smem=lean_smem
    )
    return out.view(*x.shape[:-1], n)


def _dispatch_around(original, x, weight, bias=None, addend=None):
    import torch

    e = _entry(x, weight, bias, addend)
    if e is None:
        return (
            original(x, weight, bias, addend=addend)
            if addend is not None
            else original(x, weight, bias)
        )
    m, n, k, t = e
    name = NAMES.get((n, k))
    capturing = torch.cuda.is_current_stream_capturing()
    key = (m, n, k, t)
    y = None
    if (
        not capturing and key not in _S.compiled
    ):  # eager: compile (and run once on this device)
        y = _run(x, weight, m, n, k, t)
        _S.compiled.add(key)
        _log_once(
            ("comp", key), "%s M %d N %d K %d: compiled g1 tactic %s", name, m, n, k, t
        )
    if key not in _S.compiled:
        _log_once(
            ("nocomp", m, n, k, t),
            "%s M %d: first seen inside graph capture, no compiled kernel, stock path",
            name,
            m,
        )
        return original(x, weight, bias)
    _S.n_engaged += 1
    _log_once(
        ("use", m, n, k, t, capturing),
        "%s M %d engaged %s (%s)",
        name,
        m,
        t,
        "capture" if capturing else "eager",
    )
    return y if y is not None else _run(x, weight, m, n, k, t)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.quantization.unquant._bf16_gemm_dispatch_impl",
        _dispatch_around,
        HookType.AROUND,
    )
    rows = {k: sum(len(v) for v in t.values()) for k, t in _S.sets.items()}
    logger.warning(
        "m11 plugin %s loaded (md5 %s): dense dispatch hook (rows %s; M11_D_SET=%s)",
        RELEASE,
        _pkg_md5(),
        rows,
        os.environ.get("M11_D_SET", DEFAULT_SET),
    )
