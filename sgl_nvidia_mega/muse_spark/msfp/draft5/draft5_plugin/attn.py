# SPDX-License-Identifier: Apache-2.0
# Derived from sgl-nvidia-mega muse_spark/components/ops/draft_attn.py, Copyright (c) 2026 NVIDIA CORPORATION &
# AFFILIATES, Apache-2.0. Changes: its own copy of the kernel (csrc/draft_attn.cuh) and JIT module name (no cache
# collision with the component's), template arguments passed explicitly.
"""DFlash draft-block attention: kQ query tokens per request at the end of the sequence, no causal mask, optional
window, kGroup query heads per KV head, head_dim 128, paged bf16 KV cache. One thread-block cluster of ``splits`` CTAs
per (request, KV head); partials combined through DSMEM (no separate combine launch).

``module`` loads the plain kernel (``csrc/draft_attn.cuh``); ``attention_append`` runs the fused kernel
(``csrc/draft_attn_append.cuh``), which also appends the block's K / V to the cache."""

from __future__ import annotations

import functools
from pathlib import Path

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "is_arch_support_pdl",
        "load_jit",
        "make_cpp_args",
    ),
}


_CSRC = Path(__file__).resolve().parent / "csrc" / "draft_attn.cuh"
SPLITS = 16


@functools.lru_cache(maxsize=None)
def use_pdl() -> bool:
    from sglang.kernels.jit.utils import is_arch_support_pdl

    return bool(is_arch_support_pdl())


@functools.lru_cache(maxsize=None)
def module(
    q_tokens: int,
    group: int,
    splits: int,
    pdl: bool,
    early: bool = False,
    pre: bool = False,
    rows: int = 1,
    parts: int = 2,
):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    # same template-argument trimming as mega's ops/draft_attn.module (defaults omitted)
    if parts != 2:
        args = make_cpp_args(
            q_tokens, group, splits, pdl, bool(early), bool(pre), int(rows), int(parts)
        )
    elif rows != 1:
        args = make_cpp_args(
            q_tokens, group, splits, pdl, bool(early), bool(pre), int(rows)
        )
    elif pre:
        args = make_cpp_args(q_tokens, group, splits, pdl, bool(early), True)
    elif early:
        args = make_cpp_args(q_tokens, group, splits, pdl, True)
    else:
        args = make_cpp_args(q_tokens, group, splits, pdl)
    return load_jit(
        "draft5_draft_attn",
        *args,
        cuda_files=[str(_CSRC)],
        cuda_wrappers=[("run", f"d5vr::draft_attn::DraftAttn<{args}>::run")],
    )


_CSRC_APPEND = Path(__file__).resolve().parent / "csrc" / "draft_attn_append.cuh"


@functools.lru_cache(maxsize=None)
def module_append(
    q_tokens: int,
    group: int,
    splits: int,
    pdl: bool,
    early: bool = False,
    pre: bool = False,
    rows: int = 1,
    parts: int = 2,
):
    """Rung 1b kernel (csrc/draft_attn_append.cuh, DraftAttnAppend): the same attention with the block's K / V read from
    the new-K / new-V rows and appended to the cache at the stock write slots in the same launch."""
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(
        q_tokens, group, splits, pdl, bool(early), bool(pre), int(rows), int(parts)
    )
    return load_jit(
        "draft5_draft_attn_append",
        *args,
        cuda_files=[str(_CSRC_APPEND)],
        cuda_wrappers=[
            ("run", f"d5vr::draft_attn_append::DraftAttnAppend<{args}>::run")
        ],
    )


_ERR = {}


def err_buffer(device):
    """Persistent [2] int32 (checked, mismatched) counter of the kernel's write-slot == page-table check."""
    device = torch.device(device)
    key = device.index if device.index is not None else torch.cuda.current_device()
    if key not in _ERR:
        _ERR[key] = torch.zeros(2, dtype=torch.int32, device=torch.device("cuda", key))
    return _ERR[key]


def attention_append(
    q,
    k_cache,
    v_cache,
    page_table,
    seqlens,
    knew,
    vnew,
    kbuf,
    vbuf,
    wloc,
    scale,
    window=(-1, -1),
    q_tokens=8,
    out=None,
    splits=SPLITS,
    pdl=None,
    early=False,
    pre=False,
    rows=1,
    parts=2,
):
    """q [T, Hq, 128] (any row / head stride), caches [pages, page, Hkv, 128] (views of kbuf / vbuf [rows, Hkv, 128]),
    knew / vnew [T, Hkv, 128] (the block's new K / V, any row stride), wloc [T] int32 / int64 write slots (cache rows).
    Writes the block rows into kbuf / vbuf at wloc and returns out [T, Hq, 128]. The kernel's write-slot check is off
    (flag 0); its counter buffer is still passed."""
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    group = q.shape[1] // k_cache.shape[2]
    mod = module_append(
        q_tokens,
        group,
        int(splits),
        use_pdl() if pdl is None else bool(pdl),
        bool(early),
        bool(pre),
        int(rows),
        int(parts),
    )
    mod.run(
        q,
        k_cache,
        v_cache,
        page_table,
        seqlens,
        out,
        knew,
        vnew,
        kbuf,
        vbuf,
        wloc,
        err_buffer(q.device),
        0,
        int(window[0]),
        int(window[1]),
        float(scale),
    )
    return out
