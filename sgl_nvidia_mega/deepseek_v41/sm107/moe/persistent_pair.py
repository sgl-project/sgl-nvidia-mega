# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot moe_persistent: the routed GEMM pair of a 1-8-row call at MoE TP8 on vLLM's
persistent CuTe DSL GEMMs (persistent_pair_src.py, vllm-project/vllm#61868 / #63921;
the compile and launch follow vLLM's routed_expert_gemm.py) in place of gemm1.cu +
gemm2.cu.

At MoE TP8 a rank holds each expert's intermediate 288 padded to 384. The NVRTC pair
launches one CTA per (unit, token tile), 5 x tiles for GEMM1 and 40 x tiles for GEMM2;
the persistent pair launches one CTA per SM and streams each CTA's work items' weights
without a gap. GEMM1 runs vLLM's slice of 320 (5 m tiles of 64 H columns: the 288 real
ones and 32 of w13's all-zero padding rows, as the NVRTC GEMM1's 5 units do) and writes
H padded to 384 (GEMM2's 3 K tiles of 128). Both read the record the route kernels build
(route.cuh: the same layout as vLLM's without the ready words), the same MXFP8 routed
input and the same MXFP4 weights; H keeps one 128-row scale atom per 8-row token tile
(the layout this GEMM2 reads), so the pair is replaced together. vLLM's ready-word
handoff (GEMM2 waiting per token tile) needs ready words in the record, so GEMM2 waits
for the GEMM1 grid instead (the #61868 order: only GEMM2's B load warp waits; its weights
stream before GEMM1 ends). GEMM2's rows of every routed slot are bitwise the NVRTC
pair's."""

from __future__ import annotations

from functools import cache

import torch

HIDDEN = 5120
TILE = 8
MAX_ROWS = 8
MAX_EXPERTS = 384
# the MoE TP8 shape: (GEMM1 slice, padded H) for the NVRTC pair's padded 384
SHAPES = {384: (320, 384)}
# (GEMM1 K tile, GEMM1 stages, GEMM2 K tile, GEMM2 stages): vLLM's, and the
# SM107 packed-E2M1 tiling: the K64 MMA reads the
# weights packed, so the same ~220 KB of stages holds twice the weight bytes
TILING = (256, 6, 128, 10)
PACKED_TILING = (256, 11, 128, 22)


def w13_rows_read(w13: torch.Tensor, slice_: int) -> int:
    """Rows of each expert's w13
    GEMM1 loads: one past the last row any expert holds a nonzero byte in (TMA fills the
    rest with zeros)."""
    rows = 2 * slice_
    nonzero = torch.nonzero(w13.view(torch.uint8)[:, :rows].amax(dim=(0, 2))).flatten()
    return int(nonzero[-1].item()) + 1 if nonzero.numel() else 1


def _ptr(dtype, tensor: torch.Tensor, align: int):
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    return make_ptr(
        dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
    )


def _fake(dtype, align: int):
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    return make_ptr(dtype, align, cute.AddressSpace.gmem, assumed_align=align)


@cache
def _gemm1(device_index: int, slice_: int, padded: int, packed: bool):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from cutlass.cute.runtime import make_fake_stream

    from sgl_nvidia_mega.deepseek_v41.sm107.moe.persistent_pair_src import (
        RoutedExpertGemm1,
    )

    k1, s1, _, _ = PACKED_TILING if packed else TILING
    gemm = RoutedExpertGemm1(HIDDEN, slice_, padded, k1, s1, packed_fp4=packed)
    gemm.signal_ready = False  # no ready words in the record: trigger after the loads
    with torch.cuda.device(device_index):
        return cute.compile(
            gemm,
            _fake(cutlass.Float4E2M1FN, 32),
            _fake(cutlass.Float8E8M0FNU, 16),
            _fake(cutlass.Float8E4M3FN, 16),
            _fake(cutlass.Uint32, 16),
            _fake(cutlass.Uint16, 16),
            _fake(cutlass.Uint8, 16),
            _fake(cutlass.Int32, 16),
            _fake(cutlass.Float32, 16),
            Int32(1),
            Int32(MAX_EXPERTS),
            Int32(4),
            Int32(TILE),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


@cache
def _gemm2(device_index: int, padded: int, packed: bool):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from cutlass.cute.runtime import make_fake_stream

    from sgl_nvidia_mega.deepseek_v41.sm107.moe.persistent_pair_src import (
        RoutedExpertGemm2,
    )

    # gemm1_m_tiles 0: no ready target, the B load warp waits for the GEMM1 grid
    _, _, k2, s2 = PACKED_TILING if packed else TILING
    gemm = RoutedExpertGemm2(HIDDEN, padded, 0, k2, s2, packed_fp4=packed)
    with torch.cuda.device(device_index):
        return cute.compile(
            gemm,
            _fake(cutlass.Float4E2M1FN, 32),
            _fake(cutlass.Float8E8M0FNU, 16),
            _fake(cutlass.Float8E4M3FN, 16),
            _fake(cutlass.Float8E8M0FNU, 16),
            _fake(cutlass.BFloat16, 16),
            _fake(cutlass.Int32, 16),
            Int32(TILE),
            Int32(MAX_EXPERTS),
            Int32(4),
            Int32(1),
            make_fake_stream(),
        )


def applies(padded: int, experts: int) -> bool:
    """The persistent pair serves this layer shape."""
    return padded in SHAPES and 0 < experts <= MAX_EXPERTS and experts % 32 == 0


class PersistentPair:
    """The persistent GEMM pair bound to one MoE layer's MXFP4 experts (uint8 views
    of the tensors the NVRTC pair reads)."""

    def __init__(self, w13, w13_scale, w2, w2_scale, clamp, padded: int):
        if not applies(padded, int(w13.size(0))):
            raise ValueError(
                f"persistent pair: padded {padded}, {int(w13.size(0))} experts"
            )
        self.slice, self.padded = SHAPES[padded]
        self.w13, self.w13_scale, self.w2, self.w2_scale = w13, w13_scale, w2, w2_scale
        self.clamp = clamp
        self.experts = int(w13.size(0))
        device = w13.device.index
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.grid1 = self.grid2 = sms
        self.a_rows = w13_rows_read(w13, self.slice)
        # the K64 packed-E2M1 MMA: SM107 only (no other GPU has the encoding)
        self.packed = torch.cuda.get_device_capability(device) == (10, 7)
        # compiled here, never inside a capture
        self.gemm1 = _gemm1(device, self.slice, self.padded, self.packed)
        self.gemm2 = _gemm2(device, self.padded, self.packed)

    def __call__(self, x_quant, x_scale, record, ctas: int, gemm2_rows):
        """GEMM1 + GEMM2 of a 1-8-row call over ``record`` (``ctas`` token tiles) into
        ``gemm2_rows`` (BF16, at least 8 * ctas rows, in the record's permuted order)."""
        import cuda.bindings.driver as cuda
        import cutlass
        from cutlass import Int32

        from sgl_nvidia_mega.deepseek_v41.sm107.moe.persistent_pair_src import (
            tile_scale_bytes,
        )

        device = x_quant.device
        padded_rows = TILE * ctas
        words = Int32((ctas + 3) // 4 * 4)
        h_values = torch.empty(
            (padded_rows, self.padded), dtype=torch.uint8, device=device
        )
        h_scales = torch.empty(
            ctas * tile_scale_bytes(self.padded), dtype=torch.uint8, device=device
        )
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        self.gemm1(
            _ptr(cutlass.Float4E2M1FN, self.w13, 32),
            _ptr(cutlass.Float8E8M0FNU, self.w13_scale, 16),
            _ptr(cutlass.Float8E4M3FN, x_quant, 16),
            _ptr(cutlass.Uint32, x_scale, 16),
            _ptr(cutlass.Uint16, h_values, 16),
            _ptr(cutlass.Uint8, h_scales, 16),
            _ptr(cutlass.Int32, record, 16),
            _ptr(cutlass.Float32, self.clamp, 16),
            Int32(x_quant.size(0)),
            Int32(self.experts),
            words,
            Int32(padded_rows),
            Int32(self.grid1),
            Int32(self.a_rows),
            stream,
        )
        self.gemm2(
            _ptr(cutlass.Float4E2M1FN, self.w2, 32),
            _ptr(cutlass.Float8E8M0FNU, self.w2_scale, 16),
            _ptr(cutlass.Float8E4M3FN, h_values, 16),
            _ptr(cutlass.Float8E8M0FNU, h_scales, 16),
            _ptr(cutlass.BFloat16, gemm2_rows, 16),
            _ptr(cutlass.Int32, record, 16),
            Int32(padded_rows),
            Int32(self.experts),
            words,
            Int32(self.grid2),
            stream,
        )
        return gemm2_rows
