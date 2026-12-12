# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Pure-BF16 low-M LM head (1-8 rows) with epilogue-rstd fused RMSNorm, headroom-aware
tail-split SM balancing, and early PDL release (slot draft_lm_head_bf16).

Keeps 100% BF16 checkpoint weights and FP32 accumulation (rel_err ~ 2.3e-3 << 2^-7).
:func:`rmsnorm_matmul` fuses ``RMSNorm(x, norm_weight, eps) @ weight.T`` into a single
kernel launch by scaling ``x`` by ``norm_weight`` in the B-loader warps while
accumulating FP32 sum-of-squares, then applying ``rstd`` in the epilogue.
:func:`matmul` runs the standalone BF16 build on already-normalized activations.
"""

from __future__ import annotations

import ctypes
from functools import cache
from pathlib import Path
from typing import NamedTuple, Optional

import torch

from sgl_nvidia_mega.common.jit import Kernel as _Kernel
from sgl_nvidia_mega.common.jit import compile_source as _compile_source
from sgl_nvidia_mega.common.jit import launch as _launch
from sgl_nvidia_mega.common.jit import load as _load
from sgl_nvidia_mega.common.jit import pointer as _pointer

SOURCE = Path(__file__).resolve().parent / "src" / "lm_head_bf16.cu"
SYMBOL = "dsv41_lm_head_bf16"
NVRTC_OPTIONS = ("-std=c++17",)

MAX_ROWS = 8
TILE_N = 32
TILE_K = 256
STAGES = 2
MIN_CTA = 4
# Reserve CTA occupancy slots within the wave budget so concurrent side-stream draft
# noise never starves behind a saturated 1-wave LM head.
NOISE_HEADROOM_SLOTS = 40
PDL_LEAD = 2
SPLIT_SLOT_FLOATS = TILE_N * MAX_ROWS + MAX_ROWS
MAX_TAIL_SPLITS = 4
SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))
SMEM_BYTES = (
    (STAGES * (TILE_N * TILE_K * 2 + MAX_ROWS * TILE_K * 2) + 128 + 127) // 128
) * 128


class Variant(NamedTuple):
    k: int
    fuse_norm: bool
    full_tiles: int
    tail_tiles: int
    tail_splits: int
    a_warps: int
    b_warps: int


def unsupported_reason(
    weight: torch.Tensor, norm_weight: Optional[torch.Tensor] = None
) -> str:
    """Why this weight (and optional RMSNorm weight) cannot be served, or ""."""
    if weight.dim() != 2 or weight.dtype != torch.bfloat16:
        return (
            f"the LM head weight is {weight.dtype} {tuple(weight.shape)}, not 2-D BF16"
        )
    if not weight.is_contiguous():
        return "the LM head weight is not contiguous"
    n, k = weight.shape
    if n == 0 or n % TILE_N:
        return f"N {n} is not a positive multiple of {TILE_N}"
    if k == 0 or k % TILE_K:
        return f"K {k} is not a positive multiple of {TILE_K}"
    if weight.is_cuda and torch.cuda.get_device_capability(weight.device) not in (
        SUPPORTED_CAPABILITIES
    ):
        return "the BF16 LM-head kernel is built for SM100 / SM103"
    if norm_weight is not None:
        if norm_weight.dim() != 1 or norm_weight.dtype != torch.bfloat16:
            return (
                f"the RMSNorm weight is {norm_weight.dtype} {tuple(norm_weight.shape)}, "
                "not 1-D BF16"
            )
        if not norm_weight.is_contiguous() or norm_weight.shape[0] != k:
            return f"the RMSNorm weight {tuple(norm_weight.shape)} does not match K={k}"
        if norm_weight.device != weight.device:
            return "the RMSNorm weight and LM head weight are on different devices"
    return ""


def plan_grid(n: int, k: int, sms: int) -> tuple[int, int, int, int]:
    """Return ``(grid, full_tiles, tail_tiles, tail_splits)`` for ``n`` output rows on
    ``sms`` SMs. Splits a partial final wave across idle SMs while staying within the
    wave occupancy budget minus :data:`NOISE_HEADROOM_SLOTS` so concurrent draft noise
    co-resides without starving."""
    num_tiles = n // TILE_N
    k_tiles = k // TILE_K
    full_tiles = (num_tiles // sms) * sms
    rem = num_tiles - full_tiles
    if full_tiles > 0 and rem > 0 and k_tiles >= 2:
        wave_slots = sms * MIN_CTA
        waves = (num_tiles + wave_slots - 1) // wave_slots
        budget = waves * wave_slots - NOISE_HEADROOM_SLOTS
        max_splits = min(MAX_TAIL_SPLITS, k_tiles)
        if budget > full_tiles:
            tail_splits = min(max_splits, (budget - full_tiles) // rem)
            if tail_splits >= 2:
                return full_tiles + rem * tail_splits, full_tiles, rem, tail_splits
    return num_tiles, num_tiles, 0, 1


def variant(n: int, k: int, *, fuse_norm: bool, sms: int) -> Variant:
    _, full_tiles, tail_tiles, tail_splits = plan_grid(n, k, sms)
    if fuse_norm:
        a_warps, b_warps = 2, 2
    else:
        a_warps, b_warps = 4, 1
    return Variant(
        k=k,
        fuse_norm=fuse_norm,
        full_tiles=full_tiles,
        tail_tiles=tail_tiles,
        tail_splits=tail_splits,
        a_warps=a_warps,
        b_warps=b_warps,
    )


def _arch(device: torch.device) -> str:
    major, minor = torch.cuda.get_device_capability(device)
    return f"sm_{major * 10 + minor}a"


def _sms(device: torch.device) -> int:
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


@cache
def _cubin(v: Variant, arch: str) -> bytes:
    tag = (
        f"dsv41_lm_head_bf16_k{v.k}_f{int(v.fuse_norm)}"
        f"_ft{v.full_tiles}_tt{v.tail_tiles}_ts{v.tail_splits}"
        f"_a{v.a_warps}_b{v.b_warps}_pl{PDL_LEAD}"
    )
    options = (
        *NVRTC_OPTIONS,
        f"-DLH_K={v.k}",
        f"-DLH_FUSE_NORM={int(v.fuse_norm)}",
        f"-DLH_FULL_TILES={v.full_tiles}",
        f"-DLH_TAIL_TILES={v.tail_tiles}",
        f"-DLH_TAIL_SPLITS={v.tail_splits}",
        f"-DLH_A_WARPS={v.a_warps}",
        f"-DLH_B_WARPS={v.b_warps}",
        f"-DLH_MIN_CTA={MIN_CTA}",
        f"-DLH_PDL_LEAD={PDL_LEAD}",
    )
    return _compile_source(SOURCE.read_text(), tag, arch, options)


@cache
def _kernel(v: Variant, device_index: int) -> _Kernel:
    device = torch.device("cuda", device_index)
    block = (v.a_warps + v.b_warps + 4) * 32
    return _load(_cubin(v, _arch(device)), SYMBOL, (block, 1, 1), SMEM_BYTES)


_WORKSPACES: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _workspace(
    device: torch.device, tail_tiles: int, tail_splits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-device FP32 scratchpad and self-resetting tile counters for tail-split CTAs.
    Pre-allocated in :func:`precompile` so CUDA graph capture performs no allocations."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if tail_tiles == 0 or tail_splits <= 1:
        key = (idx, 0, 1)
        ws = _WORKSPACES.get(key)
        if ws is None:
            ws = (
                torch.empty(1, dtype=torch.float32, device=device),
                torch.zeros(1, dtype=torch.uint32, device=device),
            )
            _WORKSPACES[key] = ws
        return ws
    key = (idx, tail_tiles, tail_splits)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = (
            torch.empty(
                tail_tiles * tail_splits * SPLIT_SLOT_FLOATS,
                dtype=torch.float32,
                device=device,
            ),
            torch.zeros(tail_tiles, dtype=torch.uint32, device=device),
        )
        _WORKSPACES[key] = ws
    return ws


def precompile(n: int, k: int, device: torch.device, *, fuse_norm: bool = True) -> None:
    """Compile the kernel and allocate its tail-split workspace before graph capture."""
    v = variant(n, k, fuse_norm=fuse_norm, sms=_sms(device))
    idx = device.index if device.index is not None else torch.cuda.current_device()
    _kernel(v, idx)
    _workspace(device, v.tail_tiles, v.tail_splits)


def _run(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    norm_weight: Optional[torch.Tensor],
    eps: float,
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    fuse_norm = norm_weight is not None
    rows, k = x.shape
    n, wk = weight.shape
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"rows {rows} outside 1..{MAX_ROWS}")
    if k != wk:
        raise ValueError(f"x K={k} does not match weight K={wk}")
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        x = x.contiguous().to(torch.bfloat16)
    if out is None:
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)
    elif (
        tuple(out.shape) != (rows, n)
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        raise ValueError(
            f"out {out.dtype} {tuple(out.shape)} is not contiguous BF16 [{rows}, {n}]"
        )
    device = x.device
    idx = device.index if device.index is not None else torch.cuda.current_device()
    v = variant(n, k, fuse_norm=fuse_norm, sms=_sms(device))
    kern = _kernel(v, idx)
    scratch, counters = _workspace(device, v.tail_tiles, v.tail_splits)
    grid = v.full_tiles + v.tail_tiles * v.tail_splits
    norm_ptr = _pointer(norm_weight) if norm_weight is not None else ctypes.c_void_p(0)
    _launch(
        kern,
        (grid, 1, 1),
        [
            _pointer(x),
            _pointer(weight),
            norm_ptr,
            _pointer(out),
            _pointer(scratch),
            _pointer(counters),
            ctypes.c_int32(rows),
            ctypes.c_int32(n),
            ctypes.c_float(eps),
        ],
        torch.cuda.current_stream(device).cuda_stream,
    )
    return out


def matmul(
    x: torch.Tensor, weight: torch.Tensor, *, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """BF16 ``x @ weight.T`` for 1-8 rows."""
    return _run(x, weight, norm_weight=None, eps=0.0, out=out)


def rmsnorm_matmul(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """BF16 ``RMSNorm(x, norm_weight, eps) @ weight.T`` for 1-8 rows."""
    return _run(x, weight, norm_weight=norm_weight, eps=eps, out=out)
