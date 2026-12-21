# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""attnE's uniform-E4M3 shadow of the V4 KV pools (attention/attnE.py keeps it).

Next to every V4 buffer the target's ratio-1/2 decode attention reads (the SWA buffer
of each ratio-1/2 layer and the ratio-1/2 compressed buffers), the shadow keeps a copy
of each row in vLLM's layout: 512 E4M3 bytes at the fixed scale 1.0, row index = the
V4 slot id. vLLM's SparseMlaDecodeCute (vllm_sparse_mla) attends on the copies.

Every shadow row is made from its V4 row by one conversion (``convert_v4_rows``): the
448 nope values are dequantized (E4M3 x 2^(ue8m0 - 127), exact in FP32), the 64 BF16
RoPE values widened, all clamped to +-448 and rounded to E4M3 (round to nearest even,
satfinite), as vLLM's KV insert rounds its FP32 values. So a shadow row is a function
of its V4 row only, whoever wrote the V4 row: the step's own KV store / compressor
(mirrored per layer inside the step), a prefill on this server, or a PD prefill whose
V4 pages arrived over the wire (converted when the request joins the decode batch).

The index table (``pack_table``) is vLLM's: one int32 row of 640 columns per query row,
columns 0-127 = the SWA slot ids (-1 past the window length), columns 128-639 = the
compressed slot ids of the layer's top-k (-1 past its length), and one length (128 +
top-k length).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

ROW_BYTES = 512
V4_DATA_BYTES = 576
V4_SCALE_BYTES = 8
NOPE = 448
ROPE = 64
SWA_COLUMNS = 128
FP8_MAX = 448.0


class AttnEInputs(NamedTuple):
    """What one layer's attnE attention reads on the shadow."""

    # int32 [rows, 128 + topk]: SWA slot ids, then the layer's top-k compressed slot ids
    table: torch.Tensor
    # int32 [rows]: 128 + min(top-k length, topk)
    lens: torch.Tensor
    # float8_e4m3fn [swa_rows, 512]: the layer's SWA shadow
    swa_shadow: torch.Tensor
    # float8_e4m3fn [compressed_rows, 512]: the shadow of the layer's kv source
    comp_shadow: torch.Tensor
    # fp32 [positions, 64]: 32 cos || 32 sin (``cos_sin_table``)
    cos_sin: torch.Tensor
    # fp32 [1]: 1.0, the query's E4M3 scale inverse
    q_scale_inv: torch.Tensor
    softmax_scale: float


@triton.jit
def _v4_to_uniform_kernel(
    SRC_FP8,
    SRC_BF16,
    SRC_U8,
    DST,
    SLOTS,
    SLOT_STRIDE,
    N,
    DST_ROWS,
    BYTES_PER_PAGE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SLOT_DIV: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    if USE_GDC:
        # Dependents (the attention) wait for this grid's completion at their own wait.
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    d = tl.arange(0, 512)
    is_nope = d < 448
    for i in tl.static_range(ROWS_PER_PROG):
        r = tl.program_id(0) * ROWS_PER_PROG + i
        if r < N:
            slot = tl.load(SLOTS + r.to(tl.int64) * SLOT_STRIDE).to(tl.int64)
            if SLOT_DIV > 1:
                slot = tl.where(slot >= 0, slot // SLOT_DIV, -1)
            if (slot >= 0) & (slot < DST_ROWS):
                page = slot // PAGE_SIZE
                off = slot - page * PAGE_SIZE
                data = page * BYTES_PER_PAGE + off * 576
                scale = page * BYTES_PER_PAGE + PAGE_SIZE * 576 + off * 8
                nope = tl.load(SRC_FP8 + data + d, mask=is_nope, other=0.0).to(
                    tl.float32
                )
                s = tl.load(SRC_U8 + scale + d // 64, mask=is_nope, other=127).to(
                    tl.int32
                )
                # 2^(s - 127) as the FP32 bit pattern (s = 0 -> 0.0; the V4 store
                # never writes it)
                sc = (s << 23).to(tl.float32, bitcast=True)
                rope = tl.load(
                    SRC_BF16 + (data + 448) // 2 + (d - 448), mask=d >= 448, other=0.0
                ).to(tl.float32)
                v = tl.where(is_nope, nope * sc, rope)
                v = tl.minimum(tl.maximum(v, -448.0), 448.0)
                tl.store(DST + slot * 512 + d, v.to(tl.float8e4nv))


def convert_v4_rows(
    v4_buf: torch.Tensor,
    page_size: int,
    slots: torch.Tensor,
    shadow: torch.Tensor,
    *,
    slot_div: int = 1,
    pdl: bool = False,
) -> None:
    """shadow[slot] = unit-scale E4M3 of V4 row ``slot`` of ``v4_buf`` for every
    ``slot >= 0`` in ``slots`` (``slots // slot_div`` with ``slot_div``, e.g.
    full-pool locs into a ratio-2 pool). ``v4_buf`` is one V4 pool layer's
    ``(num_pages, page_bytes)`` uint8 buffer, ``shadow`` its ``(rows, 512)`` E4M3
    copy. ``pdl``: launched as a PDL kernel that triggers its dependents at entry,
    then waits for its predecessors."""
    assert slots.dim() == 1
    n = slots.shape[0]
    if n == 0:
        return
    u8 = v4_buf.view(torch.uint8)
    assert u8.dim() == 2 and u8.is_contiguous()
    assert shadow.dtype == torch.float8_e4m3fn and shadow.is_contiguous()
    assert shadow.shape[-1] == ROW_BYTES
    rows_per_prog = 1 if n <= 4096 else 4
    _v4_to_uniform_kernel[(triton.cdiv(n, rows_per_prog),)](
        u8.view(torch.float8_e4m3fn),
        u8.view(torch.bfloat16),
        u8,
        shadow,
        slots,
        slots.stride(0),
        n,
        shadow.shape[0],
        BYTES_PER_PAGE=u8.shape[1],
        PAGE_SIZE=page_size,
        SLOT_DIV=slot_div,
        ROWS_PER_PROG=rows_per_prog,
        USE_GDC=pdl,
        num_warps=4,
        **({"launch_pdl": True} if pdl else {}),
    )


def convert_v4_rows_ref(
    v4_buf: torch.Tensor, page_size: int, slots: torch.Tensor
) -> torch.Tensor:
    """Torch reference of one conversion: [n, 512] E4M3 for ``slots`` (all >= 0)."""
    u8 = v4_buf.view(torch.uint8)
    loc = slots.to(torch.int64)
    page, off = loc // page_size, loc % page_size
    data = page * u8.shape[1] + off * V4_DATA_BYTES
    scale = page * u8.shape[1] + page_size * V4_DATA_BYTES + off * V4_SCALE_BYTES
    flat = u8.reshape(-1)
    dev = u8.device
    nope = flat.view(torch.float8_e4m3fn)[
        data[:, None] + torch.arange(NOPE, device=dev)
    ].float()
    s = flat[scale[:, None] + torch.arange(NOPE // 64, device=dev)].to(torch.int32)
    sc = torch.where(
        s == 0, torch.zeros_like(s, dtype=torch.float32), torch.exp2((s - 127).float())
    )
    nope = nope * sc.repeat_interleave(64, dim=1)
    rope = flat.view(torch.bfloat16)[
        (data[:, None] + NOPE) // 2 + torch.arange(ROPE, device=dev)
    ].float()
    v = torch.cat([nope, rope], dim=1).clamp(-FP8_MAX, FP8_MAX)
    return v.to(torch.float8_e4m3fn)


@triton.jit
def _pack_table_kernel(
    SWA,
    SWA_STRIDE,
    SWA_LEN,
    EXTRA,
    EXTRA_STRIDE,
    EXTRA_LEN,
    TABLE,
    LENS,
    EXTRA_W: tl.constexpr,
    EXTRA_P2: tl.constexpr,
    USE_GDC: tl.constexpr,
):
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, 128)
    sl = tl.load(SWA_LEN + r).to(tl.int32)
    sw = tl.load(SWA + r * SWA_STRIDE + c, mask=c < sl, other=-1)
    tl.store(TABLE + r * (128 + EXTRA_W) + c, sw.to(tl.int32))
    e = tl.arange(0, EXTRA_P2)
    el = tl.load(EXTRA_LEN + r).to(tl.int32)
    ex = tl.load(EXTRA + r * EXTRA_STRIDE + e, mask=(e < el) & (e < EXTRA_W), other=-1)
    tl.store(TABLE + r * (128 + EXTRA_W) + 128 + e, ex.to(tl.int32), mask=e < EXTRA_W)
    tl.store(LENS + r, 128 + tl.minimum(el, EXTRA_W))


def pack_table(
    swa_indices: torch.Tensor,
    swa_lengths: torch.Tensor,
    extra_indices: torch.Tensor,
    extra_lengths: torch.Tensor,
    table: torch.Tensor,
    lens: torch.Tensor,
    *,
    pdl: bool = False,
) -> None:
    """vLLM's sparse-index table of ``rows = table.shape[0]`` query rows (see the
    module docstring)."""
    rows = table.shape[0]
    extra_w = extra_indices.shape[-1]
    assert swa_indices.shape[0] >= rows and swa_indices.shape[-1] >= SWA_COLUMNS
    assert extra_indices.shape[0] >= rows and swa_lengths.shape[0] >= rows
    assert extra_lengths.shape[0] >= rows
    assert table.shape[1] == SWA_COLUMNS + extra_w and table.dtype == torch.int32
    assert table.is_contiguous() and lens.dtype == torch.int32 and lens.is_contiguous()
    assert swa_indices.stride(-1) == 1 and extra_indices.stride(-1) == 1
    assert swa_lengths.is_contiguous() and extra_lengths.is_contiguous()
    if rows == 0:
        return
    _pack_table_kernel[(rows,)](
        swa_indices,
        swa_indices.stride(0),
        swa_lengths,
        extra_indices,
        extra_indices.stride(0),
        extra_lengths,
        table,
        lens,
        EXTRA_W=extra_w,
        EXTRA_P2=triton.next_power_of_2(extra_w),
        USE_GDC=pdl,
        num_warps=4,
        **({"launch_pdl": True} if pdl else {}),
    )


def cos_sin_table(freqs_interleaved: torch.Tensor) -> torch.Tensor:
    """vLLM's QRope table ([positions, 32 cos || 32 sin] FP32) from our interleaved
    [positions, (cos, sin) x 32] (``torch.view_as_real(freqs_cis).flatten(1)``)."""
    f = freqs_interleaved
    assert f.dtype == torch.float32 and f.dim() == 2 and f.shape[1] == 2 * (ROPE // 2)
    return torch.cat([f[:, 0::2], f[:, 1::2]], dim=1).contiguous()
