# SPDX-License-Identifier: Apache-2.0
# Derived from sgl-nvidia-mega ops/full_attn_wide.py (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES).
"""ATTN-2 fawx (page 64 + 128; ATTN-1 served build = page 128 only, namespace attn1fx): full_attn_wide extended to any KV-head count that is a multiple of the kernel's head group.

Same kernel as sgl-nvidia-mega ``ops.full_attn_wide`` (persistent, one block per SM, summed key range split evenly,
tcgen05 kind::f8f6f4, e4m3 Q/K/V, e4m3 P x448, fp32 accumulation, bf16 out; page 128; <= 256 requests), plus head-group
lanes: with Hkv KV heads per rank and ``group`` heads per block (2 or 4), the grid is split into NG = Hkv / group lanes;
block b serves heads [grp*group, +group) of lane-block b // NG, grp = b % NG. Every lane splits the summed key range over
its blocks / NG blocks. At Hkv = group this is bit-identical to full_attn_wide (NG = 1).

usage: make_runner(batch) -> fn (crawl.Batch at page 128), or full_attn_wide(q, k_pool, v_pool, page_table, seq_lens, ...)
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

_CSRC = Path(os.environ.get("FAWX_CSRC", str(Path(__file__).resolve().parent / "fawx.cuh")))
TOKENS_PER_REQUEST = 8
HEAD_DIM = 64
Q_PER_KV = 8
PAGE = 128  # default page size (ATTN-2: 64 also supported)
PAGES = (64, 128)
REC_FLOATS = 68
ROWS = 64
MAX_REQUESTS = 256
TRACE_FLOATS = 3 * 16 * 256 * 2

STAGES = int(os.environ.get("FAWX_STAGES", "5"))
POLY = int(os.environ.get("FAWX_POLY", "0"))
PF = int(os.environ.get("FAWX_PF", "0"))
MODE = int(os.environ.get("FAWX_MODE", "0"))
SKEL = int(os.environ.get("FAWX_SKEL", "63"), 0)
GROUP = int(os.environ.get("FAWX_GROUP", "2"))  # heads per block (2: fastest at kvh2/4/16 in the microbench; 4 also valid)


def _group_for(hkv: int, group: int | None) -> int:
    if hkv == 1:
        return 2  # token-parity mode: the two kernel heads of a pair are the even / odd tokens of the one KV head
    gsz = group or GROUP or (4 if hkv % 4 == 0 else 2)
    if hkv % gsz:
        raise ValueError(f"Hkv {hkv} is not a multiple of the head group {gsz}")
    return gsz


def _tpr_for(pairs: int, tpr: int | None) -> int:
    if tpr:
        return tpr
    return int(os.environ.get("FAWX_TPR", "1")) if pairs == 2 else 2


def _skel_for(skel: int, pairs: int, tpr: int) -> int:
    if skel & 32 and pairs == 2 and tpr == 2:
        skel &= ~32  # tensor-memory probabilities need 64 keys per softmax thread
    return skel


@functools.lru_cache(maxsize=None)
def _module(pairs, stages, use_pdl, poly, pf, mode, tpr, ng, skel, par=0, page=128):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(pairs, stages, use_pdl, poly, pf, mode, tpr, ng != 0, ng or 8, skel, par, page)
    return load_jit(
        "attn2_fawx",
        *args,
        cuda_files=[str(_CSRC)],
        cuda_wrappers=[("full_attn_wide", f"attn2fx::FullAttnWideKernel<{args}>::run")],
    )


@functools.lru_cache(maxsize=None)
def _sm_count(idx: int) -> int:
    return torch.cuda.get_device_properties(idx).multi_processor_count


def num_blocks(device, hkv: int, group: int | None = None) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ng = max(1, hkv // _group_for(hkv, group))
    raw = os.environ.get("FAWX_BLOCKS", "")
    n = int(raw) if raw else _sm_count(idx)
    return max(ng, n // ng * ng)


_workspace: dict = {}


def workspace(device, group: int, blocks: int):
    key = (device.type, device.index if device.index is not None else torch.cuda.current_device())
    need = blocks * 2 * group * ROWS * REC_FLOATS + TRACE_FLOATS
    ws = _workspace.get(key)
    if ws is None or ws[0].numel() < need:
        counters = ws[1] if ws is not None else torch.zeros(MAX_REQUESTS, dtype=torch.int32, device=device)
        ws = (torch.empty(need, dtype=torch.float32, device=device), counters)
        _workspace[key] = ws
    return ws


_NO_GATE: dict = {}


def _no_gate(device):
    key = (device.type, device.index)
    if key not in _NO_GATE:
        _NO_GATE[key] = torch.zeros(1, dtype=torch.bfloat16, device=device)
    return _NO_GATE[key]


def supported(num_q_heads: int, num_kv_heads: int, head_dim: int, page_size: int) -> bool:
    return (head_dim == HEAD_DIM and num_kv_heads * Q_PER_KV == num_q_heads
            and (num_kv_heads == 1 or num_kv_heads % 2 == 0) and page_size in PAGES)


def full_attn_wide(q, k_pool, v_pool, page_table, seq_lens, bmm1_scale, bmm2_scale, out=None, use_pdl=False,
                   blocks=None, stages=None, poly=None, gate=None, norm_eps=0.0, ng_vec=8, skel=None, group=None,
                   tpr=None, pf=None, mode=None, page=PAGE):
    hkv = k_pool.shape[1] // HEAD_DIM
    m, hq = q.shape[0], q.shape[1]
    if out is None:
        out = torch.empty(m, hq, HEAD_DIM, dtype=torch.bfloat16, device=q.device)
    gsz = _group_for(hkv, group)
    pairs = gsz // 2
    g = blocks or num_blocks(q.device, hkv, gsz)
    use_gate = gate is not None
    ws, counters = workspace(q.device, gsz, g)
    t = _tpr_for(pairs, tpr)
    sk = _skel_for(SKEL if skel is None else int(skel), pairs, t)
    if page not in PAGES:
        raise ValueError(f"page {page}: fawx supports {PAGES}")
    _module(pairs, stages or STAGES, bool(use_pdl), POLY if poly is None else int(poly), PF if pf is None else pf,
            MODE if mode is None else mode, t, int(ng_vec) if use_gate else 0, sk, 1 if hkv == 1 else 0, int(page)).full_attn_wide(
        q, k_pool, v_pool, page_table, seq_lens, out, ws, counters, int(g), float(bmm1_scale), float(bmm2_scale),
        gate if use_gate else _no_gate(q.device), float(norm_eps))
    return out


def make_runner(b, **kw):
    """Runner over a crawl.Batch (page must be 128): returns a no-arg fn writing a preallocated output."""
    if b.page not in PAGES:
        raise ValueError(f"fawx needs page in {PAGES}")
    kw.setdefault("page", b.page)
    out = torch.empty(len(b.lens) * TOKENS_PER_REQUEST, 8 * b.kvh, HEAD_DIM, dtype=torch.bfloat16, device=b.k.device)
    full_attn_wide(b.q8, b.k, b.v, b.bt, b.sl, 0.125, 1.0, out=out, **kw)  # build + workspace outside capture

    def fn():
        return full_attn_wide(b.q8, b.k, b.v, b.bt, b.sl, 0.125, 1.0, out=out, **kw)
    return fn


_preloaded: set = set()


def preload(num_q_heads: int, num_kv_heads: int, device, use_pdl: bool = False, gate: int = 0, blocks=None,
            group=None, page: int = PAGE) -> None:
    """Build/load the module and size the workspace before CUDA-graph capture (no build, attribute call or allocation
    inside a capture). gate: 0, or the norm_gate vector width 8 / 16 of the gated variant."""
    key = (device.type, device.index, num_q_heads, num_kv_heads, bool(use_pdl), int(gate), blocks, group, int(page))
    if key in _preloaded:
        return
    q = torch.zeros(TOKENS_PER_REQUEST, num_q_heads, HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
    pool = torch.zeros(4 * PAGE, num_kv_heads * HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
    table = torch.zeros(1, 4, dtype=torch.int32, device=device)
    lens = torch.full((1,), TOKENS_PER_REQUEST, dtype=torch.int32, device=device)
    g = (torch.zeros(TOKENS_PER_REQUEST, num_q_heads * HEAD_DIM, dtype=torch.bfloat16, device=device) if gate else None)
    full_attn_wide(q, pool, pool, table, lens, 1.0, 1.0, use_pdl=use_pdl, gate=g, norm_eps=1e-6,
                   ng_vec=int(gate) if gate else 8, blocks=blocks, group=group, page=page)
    torch.cuda.synchronize(device)
    _preloaded.add(key)
