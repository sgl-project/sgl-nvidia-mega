# SPDX-License-Identifier: Apache-2.0
# Derived from sgl-nvidia-mega ops/full_attn_wide.py (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES).
"""fawx2: full_attn_wide (page 64 + 128) extended to any KV-head count that is a multiple of the kernel's head group.

Same kernel as sgl-nvidia-mega ``ops.full_attn_wide`` (persistent, one block per SM, summed key range split evenly,
tcgen05 kind::f8f6f4, e4m3 Q/K/V, e4m3 P x448, fp32 accumulation, bf16 out; <= 256 requests), plus head-group lanes:
with Hkv KV heads per rank and GROUP heads per block, the grid is split into NG = Hkv / GROUP lanes; block b serves
heads [grp*GROUP, +GROUP) of lane-block b // NG, grp = b % NG. Every lane splits the summed key range over its
blocks / NG blocks. At Hkv = GROUP this is bit-identical to full_attn_wide (NG = 1).

Loaded by ``msfp/overlays.py`` as ``sys.modules["attn1_fawx"]``: ``supported`` / ``preload`` / ``full_attn_wide``.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "load_jit",
        "make_cpp_args",
    ),
}


_CSRC = Path(__file__).resolve().parent / "fawx.cuh"
TOKENS_PER_REQUEST = 8
HEAD_DIM = 64
Q_PER_KV = 8
PAGE = 128  # default page size
PAGES = (64, 128)
REC_FLOATS = 68
ROWS = 64
MAX_REQUESTS = 256
TRACE_FLOATS = 3 * 16 * 256 * 2

# Kernel build (template arguments of attn2fx::FullAttnWideKernel).
GROUP = 2  # heads per block (fastest at kvh 2/4/16 in the microbench)
PAIRS = GROUP // 2
STAGES = 5
POLY = 0
PF = 0
MODE = 0
TPR = 2  # tokens per softmax row group at one head pair per block
SKEL = 63


def _group_for(hkv: int) -> int:
    # hkv 1: token-parity mode, the two kernel heads of a pair are the even / odd tokens of the one KV head
    if hkv != 1 and hkv % GROUP:
        raise ValueError(f"Hkv {hkv} is not a multiple of the head group {GROUP}")
    return GROUP


@functools.lru_cache(maxsize=None)
def _module(pairs, stages, use_pdl, poly, pf, mode, tpr, ng, skel, par=0, page=128):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(
        pairs, stages, use_pdl, poly, pf, mode, tpr, ng != 0, ng or 8, skel, par, page
    )
    return load_jit(
        "attn2_fawx",
        *args,
        cuda_files=[str(_CSRC)],
        cuda_wrappers=[("full_attn_wide", f"attn2fx::FullAttnWideKernel<{args}>::run")],
    )


@functools.lru_cache(maxsize=None)
def _sm_count(idx: int) -> int:
    return torch.cuda.get_device_properties(idx).multi_processor_count


def num_blocks(device, hkv: int) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ng = max(1, hkv // _group_for(hkv))
    n = _sm_count(idx)
    return max(ng, n // ng * ng)


_workspace: dict = {}


def workspace(device, group: int, blocks: int):
    key = (
        device.type,
        device.index if device.index is not None else torch.cuda.current_device(),
    )
    need = blocks * 2 * group * ROWS * REC_FLOATS + TRACE_FLOATS
    ws = _workspace.get(key)
    if ws is None or ws[0].numel() < need:
        counters = (
            ws[1]
            if ws is not None
            else torch.zeros(MAX_REQUESTS, dtype=torch.int32, device=device)
        )
        ws = (torch.empty(need, dtype=torch.float32, device=device), counters)
        _workspace[key] = ws
    return ws


_NO_GATE: dict = {}


def _no_gate(device):
    key = (device.type, device.index)
    if key not in _NO_GATE:
        _NO_GATE[key] = torch.zeros(1, dtype=torch.bfloat16, device=device)
    return _NO_GATE[key]


def supported(
    num_q_heads: int, num_kv_heads: int, head_dim: int, page_size: int
) -> bool:
    return (
        head_dim == HEAD_DIM
        and num_kv_heads * Q_PER_KV == num_q_heads
        and (num_kv_heads == 1 or num_kv_heads % 2 == 0)
        and page_size in PAGES
    )


def full_attn_wide(
    q,
    k_pool,
    v_pool,
    page_table,
    seq_lens,
    bmm1_scale,
    bmm2_scale,
    out=None,
    page=PAGE,
    norm_eps=0.0,
):
    """norm_eps: kernel argument of the gated variant; this build has no gate (ng 0), so it is passed through only."""
    hkv = k_pool.shape[1] // HEAD_DIM
    m, hq = q.shape[0], q.shape[1]
    if out is None:
        out = torch.empty(m, hq, HEAD_DIM, dtype=torch.bfloat16, device=q.device)
    gsz = _group_for(hkv)
    g = num_blocks(q.device, hkv)
    ws, counters = workspace(q.device, gsz, g)
    if page not in PAGES:
        raise ValueError(f"page {page}: fawx supports {PAGES}")
    _module(
        PAIRS,
        STAGES,
        False,
        POLY,
        PF,
        MODE,
        TPR,
        0,
        SKEL,
        1 if hkv == 1 else 0,
        int(page),
    ).full_attn_wide(
        q,
        k_pool,
        v_pool,
        page_table,
        seq_lens,
        out,
        ws,
        counters,
        int(g),
        float(bmm1_scale),
        float(bmm2_scale),
        _no_gate(q.device),
        float(norm_eps),
    )
    return out


_preloaded: set = set()


def preload(num_q_heads: int, num_kv_heads: int, device, page: int = PAGE) -> None:
    """Build/load the module and size the workspace before CUDA-graph capture (no build, attribute call or allocation
    inside a capture)."""
    key = (device.type, device.index, num_q_heads, num_kv_heads, int(page))
    if key in _preloaded:
        return
    q = torch.zeros(
        TOKENS_PER_REQUEST,
        num_q_heads,
        HEAD_DIM,
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    pool = torch.zeros(
        4 * PAGE, num_kv_heads * HEAD_DIM, dtype=torch.float8_e4m3fn, device=device
    )
    table = torch.zeros(1, 4, dtype=torch.int32, device=device)
    lens = torch.full((1,), TOKENS_PER_REQUEST, dtype=torch.int32, device=device)
    full_attn_wide(q, pool, pool, table, lens, 1.0, 1.0, page=page, norm_eps=1e-6)
    torch.cuda.synchronize(device)
    _preloaded.add(key)
