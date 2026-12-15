# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fused SM103 c1/c2 compressor + index-K projection/norm/RoPE/FP4 store
(src/fused_compress_index_k.cu), replacing ``c1/c2_decode_norm_rope_store`` +
``dsv41_fused_index_k`` bit for bit on ``KVLayout.V41_NEW`` and ``KVLayout.V41_FP4_NEW``."""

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

SOURCE = Path(__file__).resolve().parent / "src" / "fused_compress_index_k.cu"
SYMBOL = "dsv41_fused_compress_index_k"
THREADS = 1024
HEAD_DIM = 128
LATENT_DIM = 512
IK_SLOT_BYTES = 68
LAYOUT_V41_NEW = 4
LAYOUT_V41_FP4_NEW = 5
SUPPORTED_LAYOUTS = (LAYOUT_V41_NEW, LAYOUT_V41_FP4_NEW)
NVRTC_OPTIONS = ("-std=c++17", "-default-device")

_LOADED: set[tuple[int, int, int]] = set()


_LAYOUT_MAP = {
    "v41_new": LAYOUT_V41_NEW,
    "v41_fp4_new": LAYOUT_V41_FP4_NEW,
    LAYOUT_V41_NEW: LAYOUT_V41_NEW,
    LAYOUT_V41_FP4_NEW: LAYOUT_V41_FP4_NEW,
}


def layout_id(kv_layout) -> int:
    key = getattr(kv_layout, "value", kv_layout)
    if isinstance(key, str):
        key = key.lower()
    return _LAYOUT_MAP.get(key, -1)


def supports(
    rows: int,
    wk_shape: tuple[int, int],
    ratio: int,
    kv_page_size: int,
    kv_layout,
) -> bool:
    return (
        rows >= 1
        and wk_shape == (HEAD_DIM, LATENT_DIM)
        and ratio in (1, 2)
        and kv_page_size > 0
        and (kv_page_size & (kv_page_size - 1)) == 0
        and layout_id(kv_layout) in SUPPORTED_LAYOUTS
    )


def is_loaded(device_index: int, ratio: int, kv_layout_id: int) -> bool:
    return (device_index, ratio, kv_layout_id) in _LOADED


@cache
def load_kernel(device_index: int, ratio: int, kv_layout_id: int) -> _Kernel:
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)
        options = NVRTC_OPTIONS + (
            f"-DFCI_RATIO={ratio}",
            f"-DFCI_KV_LAYOUT={kv_layout_id}",
        )
        cubin = _compile_source(
            SOURCE.read_text(),
            f"fused_compress_index_k_r{ratio}_l{kv_layout_id}",
            f"sm_{major}{minor}a",
            options,
        )
        kernel = _load(cubin, SYMBOL, (THREADS, 1, 1), 0)
        _LOADED.add((device_index, ratio, kv_layout_id))
        return kernel


def precompile(
    device_index: int,
    ratios: tuple[int, ...] = (1, 2),
    layouts: tuple[int, ...] = SUPPORTED_LAYOUTS,
) -> None:
    for ratio in ratios:
        for lid in layouts:
            load_kernel(device_index, ratio, lid)


def fused_compress_index_k(
    kv_input: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    raw_out_loc: torch.Tensor,
    kv_cache: torch.Tensor,
    wk: torch.Tensor,
    ik_norm_weight: torch.Tensor,
    ik_eps: float,
    ik_loc: torch.Tensor,
    ik_cache: torch.Tensor,
    *,
    ratio: int,
    kv_page_size: int,
    kv_layout,
    kv_state: torch.Tensor | None = None,
    req: torch.Tensor | None = None,
    ring_size: int = 1,
    draft_len: int = 1,
) -> None:
    """Bitwise replacement for ``c1/c2_decode_norm_rope_store`` + ``fused_index_k``."""
    rows = kv_input.shape[0]
    if rows == 0:
        return
    lid = layout_id(kv_layout)
    assert lid in SUPPORTED_LAYOUTS
    assert kv_page_size > 0 and (kv_page_size & (kv_page_size - 1)) == 0
    kv_page_bits = kv_page_size.bit_length() - 1
    assert kv_input.is_contiguous()
    if ratio == 1:
        assert kv_input.shape == (rows, LATENT_DIM) and kv_input.dtype == torch.bfloat16
    else:
        assert ratio == 2
        assert (
            kv_input.shape == (rows, 2 * LATENT_DIM) and kv_input.dtype == torch.float32
        )
        assert (
            kv_state is not None
            and kv_state.dtype == torch.float32
            and kv_state.is_contiguous()
        )
        assert (
            req is not None
            and req.dtype in (torch.int32, torch.int64)
            and req.is_contiguous()
        )
    assert (
        norm_weight.shape == (LATENT_DIM,)
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.is_contiguous()
    )
    assert (
        wk.shape == (HEAD_DIM, LATENT_DIM)
        and wk.dtype == torch.bfloat16
        and wk.is_contiguous()
    )
    assert (
        ik_norm_weight.shape == (HEAD_DIM,)
        and ik_norm_weight.dtype == torch.bfloat16
        and ik_norm_weight.is_contiguous()
    )
    assert freqs_cis.dtype == torch.float32 and freqs_cis.is_contiguous()
    assert positions.dtype in (torch.int32, torch.int64) and positions.is_contiguous()
    assert (
        raw_out_loc.dtype in (torch.int32, torch.int64) and raw_out_loc.is_contiguous()
    )
    assert ik_loc.dtype == torch.int64 and ik_loc.is_contiguous()
    assert (
        kv_cache.dtype in (torch.uint8, torch.float8_e4m3fn)
        and kv_cache.is_contiguous()
    )
    assert ik_cache.dtype == torch.uint8 and ik_cache.is_contiguous()
    ik_page_bytes = ik_cache.shape[1]
    assert ik_page_bytes % IK_SLOT_BYTES == 0
    ik_page_size = ik_page_bytes // IK_SLOT_BYTES

    kernel = load_kernel(kv_input.device.index, ratio, lid)
    null_ptr = ctypes.c_void_p(0)
    args = [
        _pointer(kv_input),
        _pointer(kv_state) if kv_state is not None else null_ptr,
        _pointer(norm_weight),
        _pointer(freqs_cis),
        _pointer(positions),
        _pointer(req) if req is not None else null_ptr,
        _pointer(raw_out_loc),
        _pointer(kv_cache),
        _pointer(wk),
        _pointer(ik_norm_weight),
        _pointer(ik_loc),
        _pointer(ik_cache),
        ctypes.c_uint32(rows),
        ctypes.c_float(norm_eps),
        ctypes.c_float(ik_eps),
        ctypes.c_uint32(kv_page_bits),
        ctypes.c_uint32(ik_page_size),
        ctypes.c_uint32(ring_size),
        ctypes.c_uint32(draft_len),
        ctypes.c_uint32(1 if positions.dtype == torch.int64 else 0),
        ctypes.c_uint32(1 if raw_out_loc.dtype == torch.int64 else 0),
        ctypes.c_uint32(1 if (req is not None and req.dtype == torch.int64) else 0),
    ]
    _launch(
        kernel,
        (rows, 1, 1),
        args,
        torch.cuda.current_stream().cuda_stream,
    )
