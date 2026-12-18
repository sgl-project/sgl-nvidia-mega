# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# This file has been modified from its original version (the routed experts only, over
# SGLang's prepared weights; the kernels compiled once per rank and the buffers of a
# layer allocated once, both ahead of the first step).
# Adapted from vLLM's vllm/models/minimax_m3/nvidia/specialized_decode/moe/__init__.py
# (LowBatchFfn; vllm-project/vllm@ddd43a54).
"""The launches of the low-batch routed MoE: the front (routing, the routed input's
per-token NVFP4, the routing record), FC1 (SwiGLU-OAI, its rows quantized per token
tile) and FC2, one launch each on the current stream.

``compile_kernels`` compiles the kernels of one rank's width once. ``RoutedMoe`` binds
them to one layer: the NVFP4 expert weights SGLang prepared for its TRT-LLM-gen routed
runner, read in place, and the layer's own buffers, allocated for the widest step the
slot serves. ``RoutedMoe.run`` launches a step into the leading rows of those buffers
and returns FlashInfer's ``do_finalize=False`` triple ``(gemm2_permuted,
expert_weights, expanded_idx_to_permuted_idx)`` as views of them; on FP32 router
logits it allocates nothing.
"""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32
from cutlass.cute.runtime import make_fake_stream, make_ptr

from sgl_nvidia_mega.minimax_m31.sm103.low_batch_ffn.front_cute import (
    LowBatchFront,
    h_tile_bytes,
)
from sgl_nvidia_mega.minimax_m31.sm103.low_batch_ffn.gemm_cute import (
    RoutedFc1,
    RoutedFc2,
)
from sgl_nvidia_mega.minimax_m31.sm103.low_batch_ffn.shapes import (
    EXPERTS,
    HIDDEN,
    INTERMEDIATE_WIDTHS,
    MAX_ROWS,
    TILE,
    TOP_K,
    WIDTHS,
    cta_words,
    max_ctas,
    route_words,
    width,
)

FC1_CTA_K = 256
FC1_STAGES = 8
# FC2's K is the rank's intermediate columns, walked in whole K tiles: 768 (TP4) in
# three of 256; 384 (TP8) in three of 128, with twice the stages at half the stage size
FC2_CTA_K = {768: 256, 384: 128}
FC2_STAGES = {768: 4, 384: 8}
assert tuple(FC2_CTA_K) == tuple(FC2_STAGES) == INTERMEDIATE_WIDTHS
# Above this many rows FC2 starts on each token tile as FC1 completes it
OVERLAP_ROWS = 8


def _ptr(dtype, tensor: torch.Tensor, align: int = 16):
    return make_ptr(
        dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
    )


def _fake(dtype, align: int = 16):
    return make_ptr(dtype, align, cute.AddressSpace.gmem, assumed_align=align)


def _front(built: int):
    return cute.compile(
        LowBatchFront(built),
        _fake(cutlass.Float32),
        _fake(cutlass.Float32),
        Float32(1.0),
        _fake(cutlass.Uint32),
        _fake(cutlass.Uint16),
        _fake(cutlass.Uint32),
        _fake(cutlass.Uint8),
        _fake(cutlass.Float32),
        _fake(cutlass.Int32),
        _fake(cutlass.Int32),
        Int32(1),
        make_fake_stream(),
    )


def _fc1(columns: int, overlap: bool):
    return cute.compile(
        RoutedFc1(HIDDEN, columns, overlap, FC1_CTA_K, FC1_STAGES),
        _fake(cutlass.Float4E2M1FN, 32),
        _fake(cutlass.Float8E4M3FN),
        _fake(cutlass.Float4E2M1FN, 32),
        _fake(cutlass.Uint8),
        _fake(cutlass.Uint32),
        _fake(cutlass.Float32),
        _fake(cutlass.Float32),
        _fake(cutlass.Uint32),
        _fake(cutlass.Uint32),
        _fake(cutlass.Uint8),
        _fake(cutlass.Float32),
        _fake(cutlass.Int32),
        _fake(cutlass.Int32),
        Int32(1),
        Int32(EXPERTS),
        Int32(4),
        Int32(TILE * TOP_K),
        Int32(1),
        make_fake_stream(),
    )


def _fc2(columns: int, overlap: bool):
    return cute.compile(
        RoutedFc2(
            HIDDEN,
            columns,
            2 * columns // 128 if overlap else 0,
            FC2_CTA_K[columns],
            FC2_STAGES[columns],
        ),
        _fake(cutlass.Float4E2M1FN, 32),
        _fake(cutlass.Float8E4M3FN),
        _fake(cutlass.Float4E2M1FN, 32),
        _fake(cutlass.Float8E4M3FN),
        _fake(cutlass.Float32),
        _fake(cutlass.Float32),
        _fake(cutlass.BFloat16),
        _fake(cutlass.Int32),
        Int32(TILE * TOP_K),
        Int32(EXPERTS),
        Int32(4),
        Int32(1),
        make_fake_stream(),
    )


class Kernels(NamedTuple):
    """One rank's compiled kernels: the front per built width (the record's levels),
    FC1 and FC2 with and without the per-tile overlap, and the GPU's SMs (the
    persistent GEMMs' grid)."""

    columns: int
    front: dict
    fc1: dict
    fc2: dict
    ctas: int


def overlaps(rows: int) -> bool:
    return rows > OVERLAP_ROWS


@cache
def compile_kernels(device_index: int, columns: int, max_rows: int) -> Kernels:
    """The kernels of steps of 1 to ``max_rows`` rows at ``columns`` intermediate
    columns a rank, compiled for ``device_index`` (about two seconds for all seven)."""
    if columns not in INTERMEDIATE_WIDTHS or not 0 < max_rows <= MAX_ROWS:
        raise ValueError(
            f"the low-batch routed MoE is built for {INTERMEDIATE_WIDTHS} "
            f"intermediate columns and 1-{MAX_ROWS} rows, not {columns} and {max_rows}"
        )
    variants = sorted({overlaps(rows) for rows in (1, max_rows)})
    with torch.cuda.device(device_index):
        return Kernels(
            columns=columns,
            front={w: _front(w) for w in WIDTHS if w <= width(max_rows)},
            fc1={o: _fc1(columns, o) for o in variants},
            fc2={o: _fc2(columns, o) for o in variants},
            ctas=torch.cuda.get_device_properties(device_index).multi_processor_count,
        )


class Sizes(NamedTuple):
    """A step's sizes: its token tiles at the worst routing, the padded rows of the
    intermediate and of the output, and the words of the routing record before its
    FC1 item counts."""

    tiles: int
    h_rows: int
    counts: int
    words: int

    @classmethod
    def of(cls, rows: int) -> Sizes:
        tiles = max_ctas(rows, TOP_K, EXPERTS)
        return cls(tiles, TILE * tiles, route_words(tiles), cta_words(tiles))


class Buffers:
    """One layer's outputs and intermediates for steps of up to ``max_rows`` rows. A
    step of fewer rows uses the leading rows of each (every layout is row-major and
    the kernels take the row counts as arguments). The kernels write every element
    they or the finalize read, so nothing is zeroed here."""

    def __init__(self, max_rows: int, columns: int, device: torch.device):
        size = Sizes.of(max_rows)

        def empty(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=device)

        self.max_rows, self.columns = max_rows, columns
        # the deferred finalize's triple
        self.output = empty((size.h_rows, HIDDEN), torch.bfloat16)
        self.weights = empty((max_rows, TOP_K), torch.bfloat16)
        self.permuted = empty((max_rows, TOP_K), torch.int32)
        # the routing record and, after it, one FC1 item count per token tile
        self.record = empty(size.counts + size.words, torch.int32)
        # the routed input as per-token NVFP4
        self.x_quant = empty((max_rows, HIDDEN // 2), torch.uint8)
        self.x_scale = empty((max_rows, HIDDEN // 16), torch.uint8)
        self.x_pt = empty(max_rows, torch.float32)
        # FC1's rows, and those rows as per-token NVFP4 (FC2's input)
        self.h = empty((size.h_rows, columns), torch.bfloat16)
        self.h_quant = empty((size.h_rows, columns // 2), torch.uint8)
        self.h_scale = empty(size.tiles * h_tile_bytes(columns), torch.uint8)
        self.h_pt = empty(size.h_rows, torch.float32)

    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in vars(self).values()
            if isinstance(t, torch.Tensor)
        )


class RoutedMoe:
    """One layer's routed experts: its TRT-LLM-gen-prepared NVFP4 weights (read in
    place), its routing bias and scaling factor, the rank's kernels and the layer's
    buffers."""

    def __init__(
        self,
        kernels: Kernels,
        buffers: Buffers,
        *,
        w13,
        w13_scale,
        w2,
        w2_scale,
        alpha1,
        alpha2,
        bias,
        routed_scaling_factor: float,
    ):
        assert kernels.columns == buffers.columns == w2.shape[-1] * 2
        self.kernels, self.buffers = kernels, buffers
        self.w13, self.w13_scale = w13, w13_scale.view(torch.uint8)
        self.w2, self.w2_scale = w2, w2_scale.view(torch.uint8)
        # FP32 copies made once (a few hundred bytes a layer)
        self.alpha1 = alpha1.float().contiguous()
        self.alpha2 = alpha2.float().contiguous()
        self.bias = bias.float().contiguous()
        self.scale = float(routed_scaling_factor)

    def run(self, x: torch.Tensor, logits: torch.Tensor):
        """The routed experts of ``x`` (contiguous BF16 [rows, hidden]) from the
        router's ``logits`` [rows, experts]: three launches on the current stream.
        The front reads FP32 logits: SGLang's router returns them so, and any other
        dtype is cast first."""
        rows = x.size(0)
        logits = logits.float().contiguous()
        k, b = self.kernels, self.buffers
        size = Sizes.of(rows)
        words = Int32(size.words)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        ctas = Int32(k.ctas)
        k.front[width(rows)](
            _ptr(cutlass.Float32, logits),
            _ptr(cutlass.Float32, self.bias),
            Float32(self.scale),
            _ptr(cutlass.Uint32, x),
            _ptr(cutlass.Uint16, b.weights),
            _ptr(cutlass.Uint32, b.x_quant),
            _ptr(cutlass.Uint8, b.x_scale),
            _ptr(cutlass.Float32, b.x_pt),
            _ptr(cutlass.Int32, b.permuted),
            _ptr(cutlass.Int32, b.record),
            Int32(rows),
            stream,
        )
        overlap = overlaps(rows)
        k.fc1[overlap](
            _ptr(cutlass.Float4E2M1FN, self.w13, 32),
            _ptr(cutlass.Float8E4M3FN, self.w13_scale),
            _ptr(cutlass.Float4E2M1FN, b.x_quant, 32),
            _ptr(cutlass.Uint8, b.x_quant),
            _ptr(cutlass.Uint32, b.x_scale),
            _ptr(cutlass.Float32, b.x_pt),
            _ptr(cutlass.Float32, self.alpha1),
            _ptr(cutlass.Uint32, b.h),
            _ptr(cutlass.Uint32, b.h_quant),
            _ptr(cutlass.Uint8, b.h_scale),
            _ptr(cutlass.Float32, b.h_pt),
            _ptr(cutlass.Int32, b.record),
            _ptr(cutlass.Int32, b.record[size.counts :]),
            Int32(rows),
            Int32(EXPERTS),
            words,
            Int32(size.h_rows),
            ctas,
            stream,
        )
        k.fc2[overlap](
            _ptr(cutlass.Float4E2M1FN, self.w2, 32),
            _ptr(cutlass.Float8E4M3FN, self.w2_scale),
            _ptr(cutlass.Float4E2M1FN, b.h_quant, 32),
            _ptr(cutlass.Float8E4M3FN, b.h_scale),
            _ptr(cutlass.Float32, b.h_pt),
            _ptr(cutlass.Float32, self.alpha2),
            _ptr(cutlass.BFloat16, b.output),
            _ptr(cutlass.Int32, b.record),
            Int32(size.h_rows),
            Int32(EXPERTS),
            words,
            ctas,
            stream,
        )
        return b.output[: size.h_rows], b.weights[:rows], b.permuted[:rows]
