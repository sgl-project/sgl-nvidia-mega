# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Paged FP8 full-attention verify for many requests per step, JIT CUDA (``csrc/full_attn_wide.cuh``).

A persistent kernel (one thread block per SM, grid fixed at the SM count so the launch is CUDA-graph safe) splits the
summed key range of all requests evenly over its blocks, reads whole token rows of the K/V pools (every KV head of the
rank) and runs the attention on tensor-core MMA with per-tile-maximum probability quantization; a second kernel merges the pieces of requests that several blocks share. Covers 8 query tokens per request, 8 query heads per KV head,
2 or 4 KV heads per rank, head_dim 64, e4m3 Q/K/V, page size 128, bf16 output, full attention, at most 256 requests.

With ``gate`` the main kernel is unchanged; the merge kernel writes every request (one that lies inside one block: the
main kernel's output row read back) and also applies the output norm (no weight) and the sigmoid gate with SGLang's
norm_gate arithmetic in its 8- or 16-byte configuration (bitwise to running this kernel and then that norm_gate
configuration: ``tests/test_full_attn_wide_norm_gate.py``).
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit", "make_cpp_args"),
}


_CSRC = Path(__file__).resolve().parent.parent / "csrc" / "full_attn_wide.cuh"

TOKENS_PER_REQUEST = 8
HEAD_DIM = 64
Q_PER_KV = 8
PAGE = 128
REC_FLOATS = 68
ROWS = 64
MAX_REQUESTS = 256
# fewest requests per step at which the kernel was faster than the stock decode kernel in the microbench, per KV heads
# per rank (below it the stock path runs)
BREAK_EVEN_REQUESTS = {4: 10, 2: 9}
TRACE_FLOATS = (
    3 * 16 * 256 * 2
)  # development mode 4: clock stamps after the partial records
# K/V ring depth (5: one Q buffer, the fastest ring in the microbench at both KV head counts)
STAGES = 5
# keys of every 8 whose 2^x is computed on the FMA pipes instead of the transcendental unit (even, 0..8): 0 = none
POLY = 0
# tiles ahead whose K/V boxes are prefetched into L2 (0: off) and the kernel mode (0: attention; others are development
# probes of the .cuh); the template arguments of the served build
PF = 0
MODE = 0
# softmax threads per query row at 4 KV heads per rank (1: faster in the microbench; 2: the two-thread layout used at 2 KV
# heads per rank, where a 128-key tile per thread would not fit the registers)
TPR = 1


@functools.lru_cache(maxsize=None)
def _module(
    pairs: int,
    stages: int,
    use_pdl: bool,
    poly: int,
    pf: int = 0,
    mode: int = 0,
    tpr: int = 2,
    ng: int = 0,
):
    """ng: 0 = no output norm + gate; 8 / 16 = with it, in SGLang norm_gate's 8- / 16-byte-vector arithmetic. The
    skeleton-options template argument is left at its default (the default code)."""
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    if ng not in (0, 8, 16):
        raise ValueError(f"ng {ng}: 0, 8 or 16")
    args = make_cpp_args(pairs, stages, use_pdl, poly, pf, mode, tpr, ng != 0, ng or 8)
    return load_jit(
        "muse_vr_full_attn_wide",
        *args,
        cuda_files=[str(_CSRC)],
        cuda_wrappers=[("full_attn_wide", f"muse_vr::FullAttnWideKernel<{args}>::run")],
    )


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def num_blocks(device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _sm_count(idx)


_workspace: dict = {}


def workspace(device, num_kv_heads: int, blocks: int, gate: bool = False):
    """Per-device fp32 partial records and the per-request counters (zero; the kernel leaves them zero). Grows, never
    shrinks; allocate before graph capture. ``gate`` is accepted for callers; the norm + gate variant needs no extra
    records."""
    key = (
        device.type,
        device.index if device.index is not None else torch.cuda.current_device(),
    )
    need = blocks * 2 * num_kv_heads * ROWS * REC_FLOATS + TRACE_FLOATS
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


def supported(
    num_q_heads: int, num_kv_heads: int, head_dim: int, page_size: int
) -> bool:
    return (
        head_dim == HEAD_DIM
        and num_kv_heads * Q_PER_KV == num_q_heads
        and num_kv_heads in (2, 4)
        and page_size == PAGE
    )


def full_attn_wide(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    bmm1_scale: float,
    bmm2_scale: float,
    out: torch.Tensor | None = None,
    use_pdl: bool = False,
    blocks: int | None = None,
    stages: int | None = None,
    poly: int | None = None,
    gate: torch.Tensor | None = None,
    norm_eps: float = 0.0,
    ng_vec: int = 8,
) -> torch.Tensor:
    """Full attention of 8 consecutive query tokens per request over a paged FP8 KV pool.

    :param q: ``[R * 8, Hq, 64]`` e4m3, heads and dims contiguous, token stride a multiple of 16 bytes.
    :param k_pool: ``[slots, Hkv * 64]`` e4m3, contiguous (slot = page * 128 + offset); Hkv 2 or 4.
    :param v_pool: same layout as ``k_pool``.
    :param page_table: ``[>= R, pages]`` int32, inner dimension contiguous.
    :param seq_lens: ``[R]`` int32, KV length per request including the 8 query tokens.
    :param blocks: thread blocks (default: the SM count).
    :param gate: ``[R * 8, >= Hq * 64]`` bf16 (inner contiguous): also apply the output norm (eps ``norm_eps``, no weight)
        and the sigmoid gate, SGLang's norm_gate arithmetic in its ``ng_vec``-byte configuration (8: 16 threads per row,
        16: 8 threads per row) - the configuration SGLang would pick for this call.
    """
    hkv = k_pool.shape[1] // HEAD_DIM
    m, hq = q.shape[0], q.shape[1]
    if out is None:
        out = torch.empty(m, hq, HEAD_DIM, dtype=torch.bfloat16, device=q.device)
    g = blocks or num_blocks(q.device)
    use_gate = gate is not None
    ws, counters = workspace(q.device, hkv, g, use_gate)
    gt = gate if use_gate else _no_gate(q.device)
    tpr = TPR if hkv == 4 else 2
    _module(
        hkv // 2,
        stages or STAGES,
        bool(use_pdl),
        POLY if poly is None else int(poly),
        PF,
        MODE,
        tpr,
        int(ng_vec) if use_gate else 0,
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
        gt,
        float(norm_eps),
    )
    return out


_NO_GATE: dict = {}


def _no_gate(device) -> torch.Tensor:
    key = (device.type, device.index)
    t = _NO_GATE.get(key)
    if t is None:
        t = torch.zeros(1, dtype=torch.bfloat16, device=device)
        _NO_GATE[key] = t
    return t


def preload(
    num_q_heads: int, num_kv_heads: int, device, use_pdl: bool = False, gate: int = 0
) -> None:
    """Build and load the kernel and size the workspace, so that no build, module load, function attribute call or
    allocation happens inside a CUDA-graph capture. gate: 0, or the norm_gate vector width 8 / 16 of the gated variant."""
    key = (
        device.type,
        device.index if device.index is not None else torch.cuda.current_device(),
        num_q_heads,
        num_kv_heads,
        use_pdl,
    ) + ((int(gate),) if gate else ())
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
        2 * PAGE, num_kv_heads * HEAD_DIM, dtype=torch.float8_e4m3fn, device=device
    )
    table = torch.zeros(1, 2, dtype=torch.int32, device=device)
    lens = torch.full((1,), TOKENS_PER_REQUEST, dtype=torch.int32, device=device)
    g = (
        torch.zeros(
            TOKENS_PER_REQUEST,
            num_q_heads * HEAD_DIM,
            dtype=torch.bfloat16,
            device=device,
        )
        if gate
        else None
    )
    full_attn_wide(
        q,
        pool,
        pool,
        table,
        lens,
        1.0,
        1.0,
        use_pdl=use_pdl,
        gate=g,
        norm_eps=1e-6,
        ng_vec=int(gate) if gate else 8,
    )
    torch.cuda.current_stream(device).synchronize()
    _preloaded.add(key)


_preloaded: set = set()
