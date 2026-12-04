# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot moe_persistent: the routed GEMM pair of a 1-48-row call at MoE TP8 or MoE TP4
on vLLM's persistent CuTe DSL GEMMs (persistent_pair_src.py, vllm-project/vllm#61868 /
#63921; the compile and launch follow vLLM's routed_expert_gemm.py) in place of
gemm1.cu + gemm2.cu.

At MoE TP4 a rank holds each expert's intermediate 576 padded to 640: GEMM1 runs the
slice of 576 (9 m tiles of 64 H columns, the NVRTC GEMM1's 9 units of w13) and writes H
padded to 640, vLLM's own MoE TP4 shape. Past 8 rows route_wide.cu builds the record (an
expert chosen by more than 8 rows owns several consecutive token tiles), which both
GEMMs read as they read route.cu's.

At MoE TP8 a rank holds each expert's intermediate 288 padded to 384. The NVRTC pair
launches one CTA per (unit, token tile), 5 x tiles for GEMM1 and 40 x tiles for GEMM2;
the persistent pair launches one CTA per SM and streams each CTA's work items' weights
without a gap. GEMM1 runs vLLM's slice of 320 (5 m tiles of 64 H columns: the 288 real
ones and 32 of w13's all-zero padding rows, as the NVRTC GEMM1's 5 units do) and writes
H padded to 384 (GEMM2's 3 K tiles of 128). Both read the record the route kernels build
(route.cuh: the same layout as vLLM's without the ready words), the same MXFP8 routed
input and the same MXFP4 weights; H keeps one 128-row scale atom per 8-row token tile
(the layout this GEMM2 reads), so the pair is replaced together. With ``ready`` (vLLM's
handoff) GEMM1 counts each token tile's finished items in the record's ready words (the
route kernels zero them) and GEMM2's B load warp waits for its tile's count, so GEMM2
works on the first waves' tiles while GEMM1's last wave runs; without it GEMM2 waits for
the GEMM1 grid (the #61868 order: only GEMM2's B load warp waits; its weights stream
before GEMM1 ends). Either way GEMM2's rows of every routed slot are bitwise the NVRTC
pair's: the handoff moves no MMA.

Slot moe_seam: a target layer's GEMM2 of the rows hop B serves writes into a
persistent per-device buffer armed with the BF16 sentinel 0x8000 (-0.0) and triggers its
dependents at its start, so hop B's finalize (all_reduce_mhc.py, the seam build) is
resident while GEMM2 runs, polls the rows as they land and publishes before GEMM2's grid
completes. The contract, every piece needed:

* GEMM2 has no split-K and no zero-init and stores each element of the rows below its
  tile's limit once, with its final value: exactly the rows the finalize's
  ``expanded_idx_to_permuted_idx`` names. The finalize re-arms every fragment it read, and
  any other consumer of a seam output re-arms it (``rearm``, boundaries.post).
* GEMM2 leaves SEAM_RESERVE SMs to the finalize's CTAs (one GEMM2 CTA fills an SM's
  shared memory).
* The routing metadata and the hop stage word are complete before GEMM2 launches (GEMM1
  triggers only after its wait for the route kernel), so the finalize reads them first.
* The shared expert's side stream ends with ``seam_join`` (a one-warp grid that waits
  for its primary and exits without triggering), so the programmatic edge stream capture
  gives that join releases the finalize only after the shared expert's grid completed:
  the finalize reads the shared row before its own wait.
* GEMM2 stores a tile only after its grid-dependency wait or, on the ready handoff, after
  its acquire of the tile's ready count, which GEMM1 releases after its own wait: either
  way after the previous hop B's finalize re-armed the rows, through the kernels between
  them, each of which waits for its primary before it completes.

At the MoE TP4 shape the seam also serves 9-48 rows (SEAM_WIDE_SHAPE): there the
pair runs GEMM1 on the ready handoff on all but WIDE_GEMM1_RESERVE SMs, so GEMM2 and then
the finalize start while GEMM1's last items run (as the internal tree's TP4 PD decode at 9-48 rows).

On a GPU with two locality domains
(VR200) that wide GEMM1 is the localized build (persistent_pair_src's last docstring
bullet): the MoE bind places w13 and its scales by locality domain (``localize_w13``,
locality.py) before anything reads their addresses, and each GEMM1 CTA takes the items
whose w13 tile is in its SM's domain, which it streams faster than interleaved memory.
Bitwise the round-robin build: the same items, each on another CTA. Every other build
(1-8 rows, MoE TP8, the draft's) is unchanged and reads the same bytes at their new
address."""

from __future__ import annotations

import logging
from functools import cache
from typing import Optional

import cuda.bindings.driver as _cuda
import cutlass.cute as _cute
import torch

logger = logging.getLogger(__name__)

HIDDEN = 5120
TILE = 8
MAX_ROWS = 48
MAX_EXPERTS = 384
# padded intermediate of the NVRTC pair -> (GEMM1 slice, padded H): MoE TP8 (288 real,
# GEMM1 over 5 m tiles) and MoE TP4 (576 real, 9 m tiles)
SHAPES = {384: (320, 384), 640: (576, 640)}
# (GEMM1 K tile, GEMM1 stages, GEMM2 K tile, GEMM2 stages): vLLM's, and the
# SM107 packed-E2M1 tiling: the K64 MMA reads the
# weights packed, so the same ~220 KB of stages holds twice the weight bytes
TILING = (256, 6, 128, 10)
PACKED_TILING = (256, 11, 128, 22)
# slot moe_seam: the seam serves top-k 6 (the target
# MoE); GEMM2 leaves SEAM_RESERVE SMs to the polling finalize (40, as in Baseten's patch)
SEAM_TOP_K = 6
SEAM_RESERVE = 40
# up to 8 rows: GEMM2 on 40 fewer SMs pays off while its tiles are few (Rubin L0, MoE + hop B
# per layer: TP8 shape 1-8 rows -7..-8%, TP4 shape 6 rows -2.6% but 16-32 rows +1%)
SEAM_MAX_ROWS = 8
# (HOPB_B10_WIDE_MAX_ROWS=48 on the VLLM_ROUTED pair: the TP4 PD decode at 9-48
# rows) At the MoE TP4 shape the seam also takes the 9-48-row calls, with the pair
# configured so that GEMM2 and the finalize run beside GEMM1's tail there: GEMM1 on the
# ready handoff and on all but WIDE_GEMM1_RESERVE SMs, GEMM2 ready-gated into the seam on
# all but SEAM_RESERVE. GEMM2 launches right after GEMM1's wait, its first CTAs take the
# SMs GEMM1 leaves and work on the token tiles GEMM1 has finished, the rest land as
# GEMM1's CTAs exit, and the last one launches the finalize onto the SMs GEMM2 leaves.
# Past 8 rows the seam alone measured slower: GEMM2, waiting for the GEMM1 grid, ran its
# whole body on SEAM_RESERVE fewer SMs.
SEAM_WIDE_SHAPE = 640
WIDE_GEMM1_RESERVE = 70
# the wide GEMM1's localized build: the top-k and expert count it serves
LOCALIZED_TOP_K = 6
LOCALIZED_EXPERTS = 384
SEAM_SENTINEL_I16 = -32768  # int16 view of BF16 0x8000
_seam_buffers: dict[int, torch.Tensor] = {}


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


def m_tiles(slice_: int) -> int:
    """GEMM1's items per token tile: 128-row tiles of w13 (64 H columns each); with the
    ready handoff, the count at which a tile's H is complete."""
    return 2 * slice_ // 128


def w13_view_cuts(a_rows: int, slice_: int) -> bool:
    """(g1view) Whether GEMM1's w13 view ends at ``a_rows``
    (``RoutedExpertGemm1.cut_rows``): only where that cuts a row its m tiles read, as at
    the MoE TP8 shape (576 of 640 rows). At TP4 the 1152 rows end with the ninth tile,
    so the view takes all of w13's rows there."""
    return a_rows < m_tiles(slice_) * 128


@cache
def _gemm1(
    device_index: int,
    slice_: int,
    padded: int,
    packed: bool,
    ready: bool,
    cut_rows: bool,
):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from cutlass.cute.runtime import make_fake_stream

    from sgl_nvidia_mega.deepseek_v41.sm107.moe.persistent_pair_src import (
        RoutedExpertGemm1,
    )

    k1, s1, _, _ = PACKED_TILING if packed else TILING
    gemm = RoutedExpertGemm1(HIDDEN, slice_, padded, k1, s1, packed_fp4=packed)
    # with ready: count each token tile's finished items in the record's ready words
    gemm.signal_ready = ready
    gemm.cut_rows = cut_rows  # (g1view) w13_view_cuts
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
def _gemm1_localized(device_index: int, slice_: int, padded: int, cut_rows: bool):
    """The wide GEMM1 (packed, ready handoff) with localized scheduling:
    RoutedExpertGemm1Localized, which takes the device's ticket word after ``clamp``."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass.cute.runtime import make_fake_stream

    from sgl_nvidia_mega.deepseek_v41.sm107.moe.persistent_pair_src import (
        RoutedExpertGemm1Localized,
    )

    k1, s1, _, _ = PACKED_TILING
    gemm = RoutedExpertGemm1Localized(HIDDEN, slice_, padded, k1, s1, packed_fp4=True)
    gemm.signal_ready = True
    gemm.cut_rows = cut_rows  # (g1view) w13_view_cuts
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
            Int64(0),
            Int32(1),
            Int32(MAX_EXPERTS),
            Int32(4),
            Int32(TILE),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


@cache
def tickets(device_index: int) -> torch.Tensor:
    """The localized GEMM1's ticket word on a device, zeroed (each
    call's last CTA zeroes it again). One word a device: the localized GEMM1 calls of a
    device never overlap (one decode stream, the target's layers only). Allocated at
    bind, never inside a capture."""
    return torch.zeros(1, dtype=torch.int64, device=torch.device("cuda", device_index))


@cache
def most_domain_m_tiles(experts: int, slice_: int, padded: int) -> int:
    """The most m tiles of one expert's w13 that the localized GEMM1
    puts in one locality domain (persistent_pair_src's ``domain_mask``)."""
    from sgl_nvidia_mega.deepseek_v41.sm107.moe.persistent_pair_src import (
        DOMAIN_CHUNK_SHIFT,
    )

    tiles = m_tiles(slice_)
    tile_bytes, expert_bytes = 128 * HIDDEN // 2, 2 * padded * HIDDEN // 2
    most = 0
    for e in range(experts):
        for d in (0, 1):
            mids = (
                e * expert_bytes + tile_bytes // 2 + t * tile_bytes
                for t in range(tiles)
            )
            most = max(most, sum(((at >> DOMAIN_CHUNK_SHIFT) & 1) == d for at in mids))
    return most


def localized_fits(
    rows: int, grid: int, top_k: int, experts: int, slice_: int, padded: int
) -> bool:
    """Whether the localized GEMM1 of up to ``rows`` rows on ``grid``
    CTAs fits its shared-memory lists: the record's tiles (DOMAIN_TILES) and a CTA's items
    (DOMAIN_UNITS) even if every tile's expert put its most m tiles in one domain, which
    has ``grid // 2`` ranks."""
    from sgl_nvidia_mega.deepseek_v41.sm107.moe.persistent_pair_src import (
        DOMAIN_TILES,
        DOMAIN_UNITS,
    )
    from sgl_nvidia_mega.deepseek_v41.sm107.moe.routed_expert_gemm import max_ctas

    tiles = max_ctas(rows, top_k, experts)
    most = most_domain_m_tiles(experts, slice_, padded)
    return (
        tiles <= DOMAIN_TILES and -(-tiles * most // max(1, grid // 2)) <= DOMAIN_UNITS
    )


@cache
def _gemm2(
    device_index: int,
    slice_: int,
    padded: int,
    packed: bool,
    ready: bool,
    trigger_at_start: bool = False,
):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32
    from cutlass.cute.runtime import make_fake_stream

    from sgl_nvidia_mega.deepseek_v41.sm107.moe.persistent_pair_src import (
        RoutedExpertGemm2,
    )

    # gemm1_m_tiles 0: no ready target, the B load warp waits for the GEMM1 grid
    _, _, k2, s2 = PACKED_TILING if packed else TILING
    target = m_tiles(slice_) if ready else 0
    gemm = RoutedExpertGemm2(HIDDEN, padded, target, k2, s2, packed_fp4=packed)
    # slot moe_seam: dependents launch at GEMM2's start
    gemm.trigger_at_start = trigger_at_start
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


def seam_buffer(device: torch.device, rows: int = 0) -> torch.Tensor:
    """The device's armed seam buffer, covering at least ``rows`` token rows at
    top-k SEAM_TOP_K; grown (re-armed) only outside a capture, at bind time."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    buf = _seam_buffers.get(index)
    need = rows * SEAM_TOP_K * TILE
    if buf is None or buf.shape[0] < need:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "the hop B seam buffer is allocated before graph capture"
            )
        buf = torch.empty((need, HIDDEN), dtype=torch.bfloat16, device=device)
        buf.view(torch.int16).fill_(SEAM_SENTINEL_I16)
        _seam_buffers[index] = buf
    return buf


def is_seam(t: Optional[torch.Tensor]) -> bool:
    """``t`` lies in its device's seam buffer (a seam GEMM2's output)."""
    if t is None or not t.is_cuda:
        return False
    buf = _seam_buffers.get(t.device.index)
    if buf is None:
        return False
    start = buf.data_ptr()
    return start <= t.data_ptr() < start + buf.numel() * buf.element_size()


def rearm(t: torch.Tensor) -> None:
    """Re-arm a seam GEMM2 output that a consumer other than the seam finalize read."""
    t.view(torch.int16).fill_(SEAM_SENTINEL_I16)


class _SeamJoinKernel:
    """The end of the shared
    expert's side stream: one warp that waits for its primary grids and exits without
    triggering, so the seam finalize launches only after the shared expert completed."""

    @_cute.jit
    def __call__(self, stream: _cuda.CUstream):
        self.kernel().launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=True
        )

    @_cute.kernel
    def kernel(self):
        _cute.arch.griddepcontrol_wait()


@cache
def _seam_join(device_index: int):
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream

    with torch.cuda.device(device_index):
        return cute.compile(_SeamJoinKernel(), make_fake_stream())


def seam_join(device: torch.device) -> None:
    """Launch the join on the current (shared expert's) stream."""
    import cuda.bindings.driver as cuda

    index = device.index if device.index is not None else torch.cuda.current_device()
    _seam_join(index)(cuda.CUstream(torch.cuda.current_stream(device).cuda_stream))


def localize_reason(experts_list) -> str:
    """Why the MoE bind does not place these layers' w13 by locality
    domain ("" when it does): the localized GEMM1 serves the wide pair at the MoE TP4
    shape with every expert held, on SM107 with two locality domains."""
    from sgl_nvidia_mega.deepseek_v41.sm107.moe import locality

    if not experts_list:
        return "no routed MoE layer"
    device = experts_list[0].w13_weight.device
    if torch.cuda.get_device_capability(device) != (10, 7):
        return "not SM107 (the localized GEMM1 is the packed build)"
    domains = locality.domain_count(device.index)
    if domains != 2:
        return f"{domains} locality domain(s)"
    want = (LOCALIZED_EXPERTS, 2 * SEAM_WIDE_SHAPE, HIDDEN // 2)
    for experts in experts_list:
        w13, scales = experts.w13_weight, experts.w13_weight_scale_inv
        if tuple(w13.shape) != want or w13.element_size() != 1:
            return f"w13 {tuple(w13.shape)} {w13.dtype}, not {want} bytes"
        if scales.element_size() != 1 or int(scales.size(0)) != LOCALIZED_EXPERTS:
            return f"w13 scales {tuple(scales.shape)} {scales.dtype}"
        if not (w13.is_contiguous() and scales.is_contiguous()):
            return "w13 or its scales not contiguous"
        if int(experts.top_k) != LOCALIZED_TOP_K:
            return f"top-{experts.top_k}"
    return ""


def localize_w13(experts_list) -> dict:
    """Place each layer's w13 and its scales by locality domain
    (locality.relocate_by_chunks): copies at new addresses, written back to the layer's
    parameters (``.data``), so every reader that takes the address afterwards (the
    pair's builds, the NVRTC pair, SGLang's own MoE, CUDA graphs) reads the copy, the
    same bytes. Each layer's old copy goes back to the driver before the next layer's
    is placed. A tensor already placed is kept (a second bind places nothing). Returns
    the layers and bytes placed and the device's free memory (before, lowest during,
    after) and the caching allocator's reserved bytes (before, after)."""
    from sgl_nvidia_mega.deepseek_v41.sm107.moe import locality

    device = experts_list[0].w13_weight.device
    torch.cuda.synchronize(device)
    free0 = lowest = torch.cuda.mem_get_info(device)[0]
    reserved0 = torch.cuda.memory_reserved(device)
    layers = placed = 0
    for experts in experts_list:
        moved = False
        for name in ("w13_weight", "w13_weight_scale_inv"):
            param = getattr(experts, name)
            if locality.is_relocated(param):
                continue
            copy = locality.relocate_by_chunks(param.data.view(torch.uint8))
            param.data = copy.view(param.dtype)
            placed += copy.numel()
            moved = True
        if moved:
            layers += 1
            torch.cuda.synchronize(device)
            lowest = min(lowest, torch.cuda.mem_get_info(device)[0])
            torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    return {
        "layers": layers,
        "bytes": placed,
        "free": (free0, lowest, torch.cuda.mem_get_info(device)[0]),
        "reserved": (reserved0, torch.cuda.memory_reserved(device)),
    }


def applies(padded: int, experts: int) -> bool:
    """The persistent pair serves this layer shape."""
    return padded in SHAPES and 0 < experts <= MAX_EXPERTS and experts % 32 == 0


class PersistentPair:
    """The persistent GEMM pair bound to one MoE layer's MXFP4 experts (uint8 views
    of the tensors the NVRTC pair reads)."""

    def __init__(
        self, w13, w13_scale, w2, w2_scale, clamp, padded: int, ready: bool = False
    ):
        """``ready``: GEMM2 waits per token tile on the record's ready words (the route
        kernels zero them), not for the GEMM1 grid."""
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
        # (g1view) GEMM1's w13 view ends at a_rows only where that cuts a row read
        self.cut_rows = w13_view_cuts(self.a_rows, self.slice)
        # the K64 packed-E2M1 MMA: SM107 only (no other GPU has the encoding)
        self.packed = torch.cuda.get_device_capability(device) == (10, 7)
        # compiled here, never inside a capture
        self.ready = bool(ready)
        self.gemm1 = _gemm1(
            device, self.slice, self.padded, self.packed, self.ready, self.cut_rows
        )
        self.gemm2 = _gemm2(device, self.slice, self.padded, self.packed, self.ready)
        self._sms = sms
        # slot moe_seam: the row counts whose GEMM2 writes into the seam
        self.seam_rows: frozenset = frozenset()
        self.gemm2_seam = None
        self.grid2_seam = self.grid2
        # of those, the 9-48-row calls at the MoE TP4 shape, on the wide builds
        self.wide_rows: frozenset = frozenset()
        self.gemm1_wide = self.gemm2_wide = None
        self.grid1_wide = self.grid1
        # the wide GEMM1 is the localized build (enable_seam)
        self.localized = False

    def enable_seam(self, rows, top_k: int) -> bool:
        """Slot moe_seam: GEMM2 of the ``rows``-row calls into the armed seam
        buffer, triggering at its start on all but SEAM_RESERVE SMs: up to SEAM_MAX_ROWS
        rows, and at the MoE TP4 shape also 9-48 rows on the wide builds (GEMM1 on
        the ready handoff on all but WIDE_GEMM1_RESERVE SMs, GEMM2 ready-gated); False
        (unchanged) unless top-k is SEAM_TOP_K. Outside a capture: allocates and compiles."""
        taken = [r for r in rows if self.takes(r)]
        narrow = frozenset(r for r in taken if r <= SEAM_MAX_ROWS)
        wide = (
            frozenset(r for r in taken if r > SEAM_MAX_ROWS)
            if self.padded == SEAM_WIDE_SHAPE
            else frozenset()
        )
        if top_k != SEAM_TOP_K or not (narrow or wide):
            return False
        device = self.w2.device
        seam_buffer(device, max(narrow | wide))
        self.gemm2_seam = _gemm2(
            device.index, self.slice, self.padded, self.packed, self.ready, True
        )
        _seam_join(device.index)
        self.grid2_seam = min(self.grid2, self._sms - SEAM_RESERVE)
        if wide:
            # the ready handoff: GEMM1 triggers after its wait and counts each
            # token tile's finished items, GEMM2's B load warp waits for its tile's count
            self.grid1_wide = max(1, min(self.grid1, self._sms - WIDE_GEMM1_RESERVE))
            # where the bind placed w13 by locality domain, the
            # localized build of that GEMM1 (module docstring)
            self.localized = self.localizes(max(wide), top_k)
            if self.localized:
                tickets(device.index)
                self.gemm1_wide = _gemm1_localized(
                    device.index, self.slice, self.padded, self.cut_rows
                )
            else:
                self.gemm1_wide = _gemm1(
                    device.index,
                    self.slice,
                    self.padded,
                    self.packed,
                    True,
                    self.cut_rows,
                )
            self.gemm2_wide = _gemm2(
                device.index, self.slice, self.padded, self.packed, True, True
            )
        self.wide_rows = wide
        self.seam_rows = narrow | wide
        return True

    def localizes(self, rows: int, top_k: int) -> bool:
        """The wide GEMM1 of up to ``rows`` rows takes the localized
        build: w13 starts at a copy placed by locality domain (``localize_w13``), at
        the MoE TP4 shape with every expert held, packed, and the lists fit."""
        from sgl_nvidia_mega.deepseek_v41.sm107.moe import locality

        return (
            self.packed
            and self.padded == SEAM_WIDE_SHAPE
            and top_k == LOCALIZED_TOP_K
            and self.experts == LOCALIZED_EXPERTS
            and locality.is_relocated(self.w13)
            and localized_fits(
                rows, self.grid1_wide, top_k, self.experts, self.slice, self.padded
            )
        )

    def seam_out(self, rows: int) -> Optional[torch.Tensor]:
        """GEMM2's output for a ``rows``-row call: a prefix of the armed seam buffer, or
        None when the seam does not serve ``rows``."""
        if rows not in self.seam_rows:
            return None
        return seam_buffer(self.w2.device)[: rows * SEAM_TOP_K * TILE]

    def takes(self, rows: int) -> bool:
        """Whether a call of ``rows`` rows runs on the pair (else the NVRTC pair)."""
        return 1 <= rows <= MAX_ROWS

    def gemm1_into(
        self, x_quant, x_scale, record, ctas: int, h_values, h_scales, wide: bool
    ) -> None:
        """GEMM1 of a call over ``record`` (``ctas`` token tiles) into ``h_values`` /
        ``h_scales``: the wide build and grid (``wide``: a 9-48-row seam call at the MoE
        TP4 shape; localized where ``localized``) or the narrow one."""
        import cuda.bindings.driver as cuda
        import cutlass
        from cutlass import Int32, Int64

        device = x_quant.device
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        gemm1, grid1 = (
            (self.gemm1_wide, self.grid1_wide) if wide else (self.gemm1, self.grid1)
        )
        local = ()
        if wide and self.localized:
            local = (Int64(tickets(device.index).data_ptr()),)
        gemm1(
            _ptr(cutlass.Float4E2M1FN, self.w13, 32),
            _ptr(cutlass.Float8E8M0FNU, self.w13_scale, 16),
            _ptr(cutlass.Float8E4M3FN, x_quant, 16),
            _ptr(cutlass.Uint32, x_scale, 16),
            _ptr(cutlass.Uint16, h_values, 16),
            _ptr(cutlass.Uint8, h_scales, 16),
            _ptr(cutlass.Int32, record, 16),
            _ptr(cutlass.Float32, self.clamp, 16),
            *local,
            Int32(x_quant.size(0)),
            Int32(self.experts),
            Int32((ctas + 3) // 4 * 4),
            Int32(TILE * ctas),
            Int32(grid1),
            Int32(self.a_rows),
            stream,
        )

    def __call__(self, x_quant, x_scale, record, ctas: int, gemm2_rows):
        """GEMM1 + GEMM2 of a 1-48-row call over ``record`` (``ctas`` token tiles) into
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
        seam = self.gemm2_seam is not None and is_seam(gemm2_rows)
        # the 9-48-row seam calls at the MoE TP4 shape: the wide builds and grids
        wide = seam and x_quant.size(0) in self.wide_rows
        self.gemm1_into(x_quant, x_scale, record, ctas, h_values, h_scales, wide)
        if wide:
            gemm2 = self.gemm2_wide
        else:
            gemm2 = self.gemm2_seam if seam else self.gemm2
        gemm2(
            _ptr(cutlass.Float4E2M1FN, self.w2, 32),
            _ptr(cutlass.Float8E8M0FNU, self.w2_scale, 16),
            _ptr(cutlass.Float8E4M3FN, h_values, 16),
            _ptr(cutlass.Float8E8M0FNU, h_scales, 16),
            _ptr(cutlass.BFloat16, gemm2_rows, 16),
            _ptr(cutlass.Int32, record, 16),
            Int32(padded_rows),
            Int32(self.experts),
            words,
            Int32(self.grid2_seam if seam else self.grid2),
            stream,
        )
        return gemm2_rows
