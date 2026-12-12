# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fused SM103 index-K projection + k_norm + RoPE + two-stage FP4 pack + 68B cache store
(src/fused_index_k.cu), replacing ``tiny_gemm_bf16(latent, wk)`` +
``index_k_norm_rope_pack_store`` bit for bit."""

from __future__ import annotations

import ctypes
from functools import cache
from pathlib import Path

import torch

from sgl_nvidia_mega.common.jit import Kernel as _Kernel
from sgl_nvidia_mega.common.jit import compile_source as _compile_source
from sgl_nvidia_mega.common.jit import launch as _launch
from sgl_nvidia_mega.common.jit import load as _load
from sgl_nvidia_mega.common.jit import pointer as _pointer

SOURCE = Path(__file__).resolve().parent / "src" / "fused_index_k.cu"
SYMBOL = "dsv41_fused_index_k"
THREADS = 1024
HEAD_DIM = 128
LATENT_DIM = 512
SLOT_BYTES = 68
NVRTC_OPTIONS = ("-std=c++17", "-default-device")

_LOADED: set[tuple[int, int, int, bool]] = set()


def supports(rows: int, wk_shape: tuple[int, int], ratio: int) -> bool:
    return (
        rows >= 1
        and wk_shape == (HEAD_DIM, LATENT_DIM)
        and ratio > 0
        and (ratio & (ratio - 1)) == 0
    )


def is_loaded(device_index: int, page_size: int, ratio: int, pos_i64: bool) -> bool:
    return (device_index, page_size, ratio, pos_i64) in _LOADED


@cache
def load_kernel(
    device_index: int,
    page_size: int,
    ratio: int,
    pos_i64: bool,
) -> _Kernel:
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)
        options = NVRTC_OPTIONS + (
            f"-DFIK_PAGE_SIZE={page_size}",
            f"-DFIK_RATIO={ratio}",
            f"-DFIK_POS_I64={int(pos_i64)}",
        )
        cubin = _compile_source(
            SOURCE.read_text(),
            f"fused_index_k_p{page_size}_r{ratio}_i{int(pos_i64)}",
            f"sm_{major}{minor}a",
            options,
        )
        kernel = _load(cubin, SYMBOL, (THREADS, 1, 1), 0)
        _LOADED.add((device_index, page_size, ratio, pos_i64))
        return kernel


def precompile(
    device_index: int,
    page_size: int = 128,
    ratios: tuple[int, ...] = (1, 2),
) -> None:
    for ratio in ratios:
        for pos_i64 in (False, True):
            load_kernel(device_index, page_size, ratio, pos_i64)


def fused_index_k(
    latent: torch.Tensor,
    wk: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    loc: torch.Tensor,
    cache: torch.Tensor,
    *,
    ratio: int,
) -> None:
    """Bitwise replacement for ``index_k_norm_rope_pack_store(tiny_gemm_bf16(latent, wk), ...)``."""
    rows, k_dim = latent.shape
    if rows == 0:
        return
    assert k_dim == LATENT_DIM
    assert (
        wk.shape == (HEAD_DIM, LATENT_DIM)
        and wk.dtype == torch.bfloat16
        and wk.is_contiguous()
    )
    assert latent.dtype == torch.bfloat16 and latent.stride(1) == 1
    assert (
        norm_weight.shape == (HEAD_DIM,)
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.is_contiguous()
    )
    assert freqs_cis.dtype == torch.float32 and freqs_cis.is_contiguous()
    assert positions.dtype in (torch.int32, torch.int64) and positions.is_contiguous()
    assert loc.dtype == torch.int64 and loc.is_contiguous()
    assert cache.dtype == torch.uint8 and cache.is_contiguous()
    page_bytes = cache.shape[1]
    assert page_bytes % SLOT_BYTES == 0
    page_size = page_bytes // SLOT_BYTES
    pos_i64 = positions.dtype == torch.int64
    kernel = load_kernel(latent.device.index, page_size, ratio, pos_i64)
    args = [
        _pointer(latent),
        ctypes.c_int64(latent.stride(0)),
        _pointer(wk),
        _pointer(norm_weight),
        _pointer(freqs_cis),
        _pointer(positions),
        _pointer(loc),
        _pointer(cache),
        ctypes.c_uint32(rows),
        ctypes.c_float(float(eps)),
    ]
    _launch(
        kernel,
        (rows, 1, 1),
        args,
        torch.cuda.current_stream().cuda_stream,
    )
