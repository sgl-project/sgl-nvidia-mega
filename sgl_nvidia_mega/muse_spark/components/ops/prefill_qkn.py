# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Prefill QK path (JIT CUDA): per-head RMS norm of the q and k heads of a QKV projection output and RoPE.

``qk_norm``: bf16 q and k exactly as SGLang's fused QK-norm Triton kernel writes them in its no-store launch, for row
counts where that kernel reduces 8 columns per thread (one warp per token; graph-capture safe: no host sync, no
dynamic cache locations). See ``csrc/prefill_qkn.cuh`` and ``tests/test_prefill_qkn.py``.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit", "make_cpp_args"),
}


_CSRC = Path(__file__).resolve().parent.parent / "csrc" / "prefill_qkn.cuh"

HEAD_DIM = 64
MAX_HEADS = 64  # q + k + v head rows per token
# The Triton kernel reduces 8 columns per thread from this many (token, head) rows of its no-store launch up
# (``fused_qk_norm._triton_config``: 16 or 32 rows per 4-warp block).
MIN_TRITON_ROWS = 8192


def covers(num_tokens: int, num_q_heads: int, num_kv_heads: int) -> bool:
    """Whether the stock Triton launch for this call uses the column split whose arithmetic this kernel reproduces."""
    return (
        num_tokens * (num_q_heads + num_kv_heads) >= MIN_TRITON_ROWS
        and num_q_heads + 2 * num_kv_heads <= MAX_HEADS
    )


def _unfused() -> bool:
    """The unfused arithmetic form (ops/swa_verify_attn.py, qk_arith)."""
    from .swa_verify_attn import qk_arith

    return qk_arith() == "unfused"


@functools.lru_cache(maxsize=None)
def _norm_module(rope: bool, unfused: bool = False):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(rope)
    return load_jit(
        "muse_vr_prefill_qk_norm" + ("_qku" if unfused else ""),
        *args,
        cuda_files=[str(_CSRC)],
        cuda_wrappers=[("qk_norm", f"muse_vr::PrefillQkNorm<{args}>::run")],
        extra_cuda_cflags=["-DMUSE_VR_QK_UNFUSED=1"] if unfused else None,
    )


_built: set = set()  # RoPE flags whose module was built at load


def build() -> None:
    """Build both modules (with and without RoPE) for the running Triton's arithmetic form, at load."""
    for rope in (False, True):
        _norm_module(rope, _unfused())
        _built.add(rope)


def is_built(rope: bool) -> bool:
    return rope in _built


def qk_norm(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(q, k): bf16 ``[T, Hq * 64]`` and ``[T, Hkv * 64]``, normed per head (and rotated when ``cos_sin`` is given)."""
    t = qkv.shape[0]
    q = torch.empty(t, num_q_heads * HEAD_DIM, dtype=torch.bfloat16, device=qkv.device)
    k = torch.empty(t, num_kv_heads * HEAD_DIM, dtype=torch.bfloat16, device=qkv.device)
    rope = cos_sin is not None
    _norm_module(rope, _unfused()).qk_norm(
        qkv,
        positions,
        cos_sin if rope else positions,
        q,
        k,
        int(num_q_heads),
        int(num_kv_heads),
        float(eps),
    )
    return q, k
