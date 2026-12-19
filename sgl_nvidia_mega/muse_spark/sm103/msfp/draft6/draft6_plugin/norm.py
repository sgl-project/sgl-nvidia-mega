# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-6 rung 2e: the DFlash output convolution finish + residual add + RMSNorm in one kernel (csrc/fan.cuh), on the
stock FUSED_ADD RMSNorm schedule (the stock module's rmsnorm_schedule is called, so a schedule change upstream is
followed, not forked)."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "KERNEL_PATH",
        "is_arch_support_pdl",
        "load_jit",
        "make_cpp_args",
    ),
    "kernels/ops/layernorm/norm.py": ("rmsnorm_schedule",),
}


_FAN = Path(__file__).resolve().parent / "csrc" / "fan.cuh"


@functools.lru_cache(maxsize=None)
def _fan_module(dim: int, group: int, early: bool, fma_tap: int, sched):
    from sglang.kernels.jit.utils import (
        KERNEL_PATH,
        is_arch_support_pdl,
        load_jit,
        make_cpp_args,
    )

    args = make_cpp_args(
        torch.bfloat16,
        dim,
        group,
        is_arch_support_pdl(),
        bool(early),
        int(fma_tap),
        sched.vec_bytes,
        sched.threads_per_row,
        sched.rows_per_cta,
    )
    return load_jit(
        "draft6_fan",
        *args,
        cuda_files=[str(_FAN)],
        cuda_wrappers=[("fan", f"FanKernel<{args}>::run")],
        # fan.cuh includes SGLang's elementwise/rmsnorm.cuh for the norm tile
        extra_include_paths=[str(KERNEL_PATH / "csrc")],
    )


@functools.lru_cache(maxsize=None)
def _fan_dispatch(dim: int, group: int, early: bool, fma_tap: int):
    import sglang.kernels.ops.layernorm.norm as N

    decode, prefill, threshold = N.rmsnorm_schedule(
        dim, 2, True
    )  # the stock FUSED_ADD schedule -> same norm tile
    return (
        _fan_module(dim, group, early, fma_tap, decode),
        _fan_module(dim, group, early, fma_tap, prefill),
        threshold,
    )


FMA_MODE = 2  # contraction that matches the Triton dflash_grouped_conv (d6_lab fexact adversarial data)


def fan_preload(dim: int = 8192, group: int = 16, fma_tap: int = FMA_MODE):
    for early in (False, True):
        _fan_dispatch(dim, group, early, fma_tap)


def conv_finish_add_rmsnorm(
    x,
    delta,
    base,
    residual,
    weight,
    eps=1e-6,
    block_size=8,
    group=16,
    early=False,
    fma_tap=FMA_MODE,
    out=None,
):
    """norm(dflash_grouped_conv(x, delta, base) + residual) -> out; residual updated in place (= conv + residual).
    x / residual [M, D] bf16 row-contiguous, delta [M, 2, D / group] (unit group stride), base [2, D] (side-1 base)."""
    dec, pre, thr = _fan_dispatch(x.size(-1), group, bool(early), int(fma_tap))
    if out is None:
        out = torch.empty_like(x)
    (dec if x.size(0) <= thr else pre).fan(
        x, delta, base, residual, weight, out, int(block_size), float(eps)
    )
    return out
