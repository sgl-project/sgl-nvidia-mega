# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""msfp MEGA-4: replica-window placement (RWP) [v2: SKEW-2 cost rule (a'), MUSE_VR_RWP_RULE / _TILE; count default] for the stock multi-request verify steps of a verify_mk server.

The megakernel runs the one-request verify step (B1). Steps of 2+ requests (16+ rows) run SGLang's stock layers, where
every rank runs only its own 32-expert block and the finalize all-reduce waits for the rank with the most selected
experts. On a verify_mk server every rank already holds the stacks ``[own | r-1 | r-2]`` (``facades.fill_expert_stacks``),
so on those steps each selected expert can run on its owner or on the owner's ring successor (two windows, the stack's
first 64 experts), as TensorRT-LLM's ``replicated_experts`` (``ring_buddy_assign``) does:

* per step and layer, one small Triton program reads that step's packed top-k ids (``(expert << 16) | bf16 weight``),
  counts the distinct selected experts of each block (``load[b]``), takes the smallest feasible per-rank maximum ``T``
  of the two-window ring and the pointwise smallest flow ``x[b]`` (the ``x[b]`` present experts of block ``b`` with the
  highest local index run on rank ``b + 1``; ``replicated_experts/windows.py`` ``place(.., windows=2)`` is the rule),
  and rewrites the ids in place into this rank's window id space: own block -> ``i``, the predecessor's -> ``32 + i``,
  anything this rank does not run -> ``64 + e % 192`` (outside ``local_expert_offset 0, local_num_experts 64``). The
  bf16 weight bits are kept. It runs on the router's side stream, behind the routing kernel.
* the expert call is SGLang's ``trtllm_fp4_block_scale_routed_moe`` over the stack's first 64 experts with the
  megakernel's own expert scalars (``fc31_alpha`` / ``fc31_scale_c`` / ``fc2_alpha``: the input scales' maxima over all
  256 experts) and the activations quantized at the global scale ``1 / max`` (the megakernel's B1 numerics), then
  SGLang's own fused finalize + all-reduce, unchanged.

Compliance: the placement is a function of the step's own live routing only (no trace statistics, no offline or
static expert placement); the windows are the fixed ring neighbours. Numerics against stock: Q2 (a legal static input
scale plus a regrouping of the per-rank partial sums).

Settings (read at install):

* ``MUSE_VR_RWP=1``: install on a verify_mk server (default off);
* ``MUSE_VR_RWP_MODE``: ``1`` balanced placement (default), ``0`` every expert on its owner through the same window
  call (the stock placement, for same-server A/B);
* ``MUSE_VR_RWP_MODE_FILE=<path>``: polled every 0.5 s; its content (``0``/``1``) sets the mode at run time (a device
  word the program reads, so CUDA graphs need no recapture; the main thread writes it at the next decode graph replay,
  so a flip lands between steps; ranks see the file up to ~1 s apart, so the placement can be split across ranks for
  those steps, which changes their numbers but never their participation in the collectives). Timing A/B only: never
  on a numerics or served run;
* ``MUSE_VR_RWP_CENSUS`` (default 1): per-layer census atomics (calls, distinct experts, max block load, balanced max
  load); every rank logs the deltas every ``MUSE_VR_RWP_CENSUS_S`` seconds [10] while they move;
* ``MUSE_VR_RWP_ROWS=<lo>,<hi>``: the verify rows it serves [16,128];
* ``MUSE_VR_RWP_RULE`` (SKEW-2 v2, read per call, so mab twins can A/B it): ``count`` (default; the placement above,
  bitwise rwp v1) or ``cost``: the cost-aware ring (a') of ``cluster/skew2/cost_rule.py`` (the integer spec): per expert
  c_e = 10 ceil(n_e / TILE) + 28 (n_e = the step's slots routed to e), the continuous two-window ring flow on the block
  costs in 1/840 units, the movers of block b its present experts in descending c_e (ties: ascending index) while
  (2 cum_before + c_e) 420 <= x840[b]; per call the cost rule's placement is kept iff its maximum rank cost is <= the
  count rule's (else the count rule's). Same window ids, same expert math: Q2 as v1 (placement only regroups the
  per-rank partial sums);
* ``MUSE_VR_RWP_TILE`` (v2, read per call): the TILE of the cost rule (the expert call's FC1 token tile):
  ``stock`` (default) = SGLang's default tile at 32 local experts (``_trtllm_moe_default_tile_n(T, 8, 32)``, the stock
  EP8 call's tile with autotune off), or an integer;
* ``MUSE_VR_RWP_CHECK=1`` (numerics server only, never timed): every RWP layer call also runs SGLang's stock call
  (rank-local scale, own block, the step's original ids) on the same input and accumulates, per layer, the squared
  error of RWP against stock, the stock output's square sum, the largest error and the largest stock value (the
  finalized, all-reduced MoE output); the watcher logs rel-L2 and max errors. The forward continues on RWP's output.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from types import SimpleNamespace
from typing import List, Optional

import torch
import triton
import triton.language as tl

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py": (
        "fused_norm_fp4_quant_static",
    ),
    "srt/layers/moe/moe_runner/flashinfer_trtllm.py": (
        "FlashInferTrtllmDeferredFinalizeOutput",
    ),
}


logger = logging.getLogger(__name__)

EXPERTS = 256
RANKS = 8
BLOCK = EXPERTS // RANKS
WINDOW = 2 * BLOCK  # two windows: [own | predecessor]
TOP_K = 8
CENSUS_FIELDS = ("calls", "distinct", "max_load", "max_balanced", "max_placed")

ENV_ON = "MUSE_VR_RWP"
ENV_MODE = "MUSE_VR_RWP_MODE"
ENV_MODE_FILE = "MUSE_VR_RWP_MODE_FILE"
ENV_CENSUS = "MUSE_VR_RWP_CENSUS"
ENV_CENSUS_S = "MUSE_VR_RWP_CENSUS_S"
ENV_ROWS = "MUSE_VR_RWP_ROWS"
ENV_CHECK = "MUSE_VR_RWP_CHECK"
ENV_RULE = (
    "MUSE_VR_RWP_RULE"  # v2: count (default, v1 bitwise) | cost (a'); read per call
)
ENV_TILE = "MUSE_VR_RWP_TILE"  # v2: the cost rule's TILE: stock (default) | <int>; read per call
COST_G, COST_B = 10, 28  # c_e = COST_G * tiles + COST_B (SKEW-1 fit, 0.1 us units)
TILES = (8, 16, 32, 64, 128, 192, 256)  # SGLang _FP4_MXFP8_TILE_NS


@triton.jit
def _bit_or(a, b):
    return a | b


@triton.jit
def _popc32(v):
    """Set bits of each uint32 lane (SWAR population count), as int32."""
    v = v - ((v >> 1) & 0x55555555)
    v = (v & 0x33333333) + ((v >> 2) & 0x33333333)
    v = (v + (v >> 4)) & 0x0F0F0F0F
    return ((v * 0x01010101) >> 24).to(tl.int32)


@triton.jit
def _rwp_place_kernel(
    packed_ptr,  # [num_slots] int32, (expert << 16) | bf16 weight; rewritten in place
    mode_ptr,  # [1] int32: 1 balanced, 0 every expert on its owner
    census_ptr,  # [5] int32 of this layer (CENSUS_FIELDS), atomically accumulated
    rank,
    num_slots,
    SLOTS: tl.constexpr,
    EXPERTS: tl.constexpr,
    RANKS: tl.constexpr,
    BLOCK: tl.constexpr,
    CENSUS: tl.constexpr,
):
    tl.static_assert(BLOCK == 32, "one 32-bit presence word per block")
    s = tl.arange(0, SLOTS)
    smask = s < num_slots
    p = tl.load(packed_ptr + s, mask=smask, other=-65536)
    g = p >> 16  # arithmetic: padded rows carry expert -1
    valid = smask & (g >= 0)
    gg = tl.where(valid, g, 0)
    blk = gg // BLOCK
    i = gg % BLOCK
    ranks = tl.arange(0, RANKS)

    # Census: one presence word per block (a repeated expert sets the same bit).
    shift = i.to(tl.uint32)
    bit = tl.full([SLOTS], 1, tl.uint32) << shift
    no_bits = tl.zeros([SLOTS, RANKS], dtype=tl.uint32)
    in_rank = (blk[:, None] == ranks[None, :]) & valid[:, None]  # [SLOTS, RANKS]
    word = tl.reduce(tl.where(in_rank, bit[:, None], no_bits), 0, _bit_or)  # [RANKS]
    load = _popc32(word)  # [RANKS]

    # Two-window ring: arc[r, n-1] = load of the n blocks ending at r; T = the smallest feasible maximum.
    span = ranks + 1
    back = (ranks[:, None] - ranks[None, :] + RANKS) % RANKS  # [r, k]
    inarc = back[:, None, :] < span[None, :, None]  # [r, n, k]
    arc = tl.sum(tl.where(inarc, load[None, None, :], 0), axis=2)  # [r, n]
    need = tl.where(
        span[None, :] == RANKS,
        (arc + RANKS - 1) // RANKS,
        (arc + span[None, :]) // (span[None, :] + 1),
    )
    t = tl.max(tl.max(need, axis=1), axis=0)
    x_bal = tl.max(tl.maximum(arc - span[None, :] * t, 0), axis=1)  # [RANKS], <= load
    mode = tl.load(mode_ptr)
    x = tl.where(mode != 0, x_bal, 0)

    # The x[b] present experts of block b with the highest local index run on rank b + 1.
    word_s = tl.reduce(tl.where(in_rank, word[None, :], no_bits), 1, _bit_or)  # [SLOTS]
    above = _popc32((word_s >> shift) >> 1)
    x_blk = tl.sum(tl.where(in_rank, x[None, :], 0), axis=1)  # [SLOTS]
    er = (blk + (above < x_blk).to(tl.int32)) % RANKS
    local = tl.where(
        er == rank,
        tl.where(blk == rank, i, BLOCK + i),
        2 * BLOCK + gg % (EXPERTS - 2 * BLOCK),
    )
    out = tl.where(valid, (local << 16) | (p & 0xFFFF), p)
    tl.store(packed_ptr + s, out, mask=smask)

    if CENSUS:
        prev = (
            ranks[None, :] == (ranks[:, None] + RANKS - 1) % RANKS
        )  # [r, k]: k = r - 1
        xb_prev = tl.sum(tl.where(prev, x_bal[None, :], 0), axis=1)
        x_prev = tl.sum(tl.where(prev, x[None, :], 0), axis=1)
        # one vector atomic (5 lanes) instead of 5 scalar ones (each a serialized round trip, +2-4 us per launch)
        f = tl.arange(0, 8)
        val = tl.where(
            f == 0,
            1,
            tl.where(
                f == 1,
                tl.sum(load, axis=0),
                tl.where(
                    f == 2,
                    tl.max(load, axis=0),
                    tl.where(
                        f == 3,
                        tl.max(load - x_bal + xb_prev, axis=0),
                        tl.max(load - x + x_prev, axis=0),
                    ),
                ),
            ),
        )
        tl.atomic_add(census_ptr + f, val, mask=f < 5, sem="relaxed")


@triton.jit
def _ring_flow(
    load, ranks, RANKS: tl.constexpr, SCALE: tl.constexpr, CEIL: tl.constexpr
):
    """Two-window ring on per-block loads [RANKS]: (t, x[RANKS]). CEIL: the integer (count) rule, else the continuous
    rule in 1/SCALE units (cost_rule.flow840)."""
    span = ranks + 1
    back = (ranks[:, None] - ranks[None, :] + RANKS) % RANKS  # [r, k]
    inarc = back[:, None, :] < span[None, :, None]  # [r, n, k]
    arc = tl.sum(tl.where(inarc, load[None, None, :], 0), axis=2)  # [r, n]
    if CEIL:
        need = tl.where(
            span[None, :] == RANKS,
            (arc + RANKS - 1) // RANKS,
            (arc + span[None, :]) // (span[None, :] + 1),
        )
        num = arc
    else:
        num = arc * SCALE
        need = tl.where(
            span[None, :] == RANKS, num // RANKS, num // (span[None, :] + 1)
        )
    t = tl.max(tl.max(need, axis=1), axis=0)
    x = tl.max(tl.maximum(num - span[None, :] * t, 0), axis=1)  # [RANKS]
    return t, x


@triton.jit
def _rwp_place_cost_kernel(
    packed_ptr,  # [num_slots] int32, (expert << 16) | bf16 weight; rewritten in place
    mode_ptr,  # [1] int32: non-0 balanced, 0 every expert on its owner
    census_ptr,  # [5] int32 of this layer (CENSUS_FIELDS), atomically accumulated
    scratch_ptr,  # [2 * EXPERTS] int32 scratch: per-expert slot counts, then the chosen mover flags
    rank,
    num_slots,
    tile_log2,
    SLOTS: tl.constexpr,
    EXPERTS: tl.constexpr,
    RANKS: tl.constexpr,
    BLOCK: tl.constexpr,
    CENSUS: tl.constexpr,
    CG: tl.constexpr,
    CB: tl.constexpr,
):
    """SKEW-2 (a'): the cost-aware two-window ring placement (spec: cluster/skew2/cost_rule.py, bitwise)."""
    tl.static_assert(BLOCK == 32, "one 32-bit presence word per block")
    ranks = tl.arange(0, RANKS)
    lidx = tl.arange(0, BLOCK)
    e2 = ranks[:, None] * BLOCK + lidx[None, :]  # [RANKS, BLOCK] expert ids
    tl.store(scratch_ptr + e2, tl.zeros([RANKS, BLOCK], dtype=tl.int32))
    tl.debug_barrier()
    s = tl.arange(0, SLOTS)
    smask = s < num_slots
    p = tl.load(packed_ptr + s, mask=smask, other=-65536)
    g = p >> 16  # arithmetic: padded rows carry expert -1
    valid = smask & (g >= 0)
    gg = tl.where(valid, g, 0)
    tl.atomic_add(
        scratch_ptr + gg, tl.full([SLOTS], 1, tl.int32), mask=valid, sem="relaxed"
    )
    tl.debug_barrier()
    n = tl.load(scratch_ptr + e2, volatile=True)  # [RANKS, BLOCK] slots per expert
    pres = n > 0
    tile = 1 << tile_log2
    c = tl.where(pres, CG * ((n + tile - 1) >> tile_log2) + CB, 0)
    mode = tl.load(mode_ptr)

    # the count rule (rwp v1): x[b] present experts of block b with the highest local index move
    load = tl.sum(pres.to(tl.int32), axis=1)  # [RANKS]
    _t, x_bal = _ring_flow(load, ranks, RANKS, 1, True)
    x_cnt = tl.where(mode != 0, x_bal, 0)
    gt = lidx[None, :] > lidx[:, None]  # [i, j]: j > i
    above = tl.sum(
        tl.where(gt[None, :, :], pres.to(tl.int32)[:, None, :], 0), axis=2
    )  # [b, i]
    mvn = pres & (above < x_cnt[:, None])

    # the cost rule: continuous ring flow on the block costs (1/840), movers by descending cost
    lc = tl.sum(c, axis=1)
    _ct, x840 = _ring_flow(lc, ranks, RANKS, 840, False)
    x840 = tl.where(mode != 0, x840, 0)
    ci = c[:, :, None]
    cj = c[:, None, :]
    ahead = (cj > ci) | (
        (cj == ci) & (lidx[None, None, :] < lidx[None, :, None])
    )  # [b, i, j]
    cum = tl.sum(tl.where(ahead, cj, 0), axis=2)  # [b, i]
    mvc = pres & ((2 * cum + c) * 420 <= x840[:, None])

    # keep the cost rule iff its max rank cost <= the count rule's
    erc = (ranks[:, None] + mvc.to(tl.int32)) % RANKS  # [b, i]
    ern = (ranks[:, None] + mvn.to(tl.int32)) % RANKS
    rc = tl.sum(
        tl.sum(
            tl.where(erc[:, :, None] == ranks[None, None, :], c[:, :, None], 0), axis=0
        ),
        axis=0,
    )
    rn = tl.sum(
        tl.sum(
            tl.where(ern[:, :, None] == ranks[None, None, :], c[:, :, None], 0), axis=0
        ),
        axis=0,
    )
    use = tl.max(rc, axis=0) <= tl.max(rn, axis=0)
    mv = tl.where(use, mvc, mvn).to(tl.int32)
    tl.store(scratch_ptr + EXPERTS + e2, mv)
    tl.debug_barrier()

    m = tl.load(scratch_ptr + EXPERTS + gg, mask=valid, other=0, volatile=True)
    blk = gg // BLOCK
    i = gg % BLOCK
    er = (blk + m) % RANKS
    local = tl.where(
        er == rank,
        tl.where(blk == rank, i, BLOCK + i),
        2 * BLOCK + gg % (EXPERTS - 2 * BLOCK),
    )
    out = tl.where(valid, (local << 16) | (p & 0xFFFF), p)
    tl.store(packed_ptr + s, out, mask=smask)

    if CENSUS:
        prev = (
            ranks[None, :] == (ranks[:, None] + RANKS - 1) % RANKS
        )  # [r, k]: k = r - 1
        xb_prev = tl.sum(tl.where(prev, x_bal[None, :], 0), axis=1)
        mvb = tl.sum(mv, axis=1)  # movers per block (the chosen rule)
        mv_prev = tl.sum(tl.where(prev, mvb[None, :], 0), axis=1)
        f = tl.arange(0, 8)
        val = tl.where(
            f == 0,
            1,
            tl.where(
                f == 1,
                tl.sum(load, axis=0),
                tl.where(
                    f == 2,
                    tl.max(load, axis=0),
                    tl.where(
                        f == 3,
                        tl.max(load - x_bal + xb_prev, axis=0),
                        tl.max(load - mvb + mv_prev, axis=0),
                    ),
                ),
            ),
        )
        tl.atomic_add(census_ptr + f, val, mask=f < 5, sem="relaxed")


def default_tile(
    num_tokens: int, top_k: int = TOP_K, num_local_experts: int = BLOCK
) -> int:
    """SGLang's ``_trtllm_moe_default_tile_n`` (FlashInfer selectDefaultTileN): the stock EP8 call's tile, autotune off."""
    average = num_tokens * top_k / num_local_experts
    i = next((i for i, t in enumerate(TILES) if t >= average), len(TILES) - 1)
    return TILES[max(i - 1, 0)]


def rule() -> int:
    """1 = the cost rule (a'), 0 = the count rule (default); read per call (mab twins)."""
    v = os.environ.get(ENV_RULE, "").strip().lower()
    if v in ("", "count", "0"):
        return 0
    if v in ("cost", "1"):
        return 1
    raise ValueError(f"{ENV_RULE}={v!r}: count | cost")


def tile_for(num_tokens: int) -> int:
    """The cost rule's TILE at ``num_tokens`` rows (``MUSE_VR_RWP_TILE``: stock = default_tile(T, 8, 32), or an int)."""
    v = os.environ.get(ENV_TILE, "").strip().lower()
    t = default_tile(int(num_tokens)) if v in ("", "stock") else int(v)
    assert t > 0 and t & (t - 1) == 0, t
    return t


def _scratch(device) -> torch.Tensor:
    sc = getattr(STATE, "scratch", None)
    if sc is None or sc.device != device:
        assert not torch.cuda.is_current_stream_capturing(), (
            "rwp v2: cost scratch must be allocated before capture"
        )
        sc = torch.zeros(2 * EXPERTS, dtype=torch.int32, device=device)
        STATE.scratch = sc
    return sc


def place_cost_(
    packed: torch.Tensor,
    rank: int,
    mode: torch.Tensor,
    census: torch.Tensor,
    with_census: bool,
    tile: Optional[int] = None,
) -> torch.Tensor:
    """The cost rule (a') in place (``place_``'s contract); ``tile`` defaults to ``tile_for(rows)``."""
    n = packed.numel()
    slots = max(16, triton.next_power_of_2(n))
    t = tile_for(packed.shape[0]) if tile is None else int(tile)
    _rwp_place_cost_kernel[(1,)](
        packed,
        mode,
        census,
        _scratch(packed.device),
        rank,
        n,
        t.bit_length() - 1,
        SLOTS=slots,
        EXPERTS=EXPERTS,
        RANKS=RANKS,
        BLOCK=BLOCK,
        CENSUS=with_census,
        CG=COST_G,
        CB=COST_B,
        num_warps=8,
    )
    return packed


def place_(
    packed: torch.Tensor,
    rank: int,
    mode: torch.Tensor,
    census: torch.Tensor,
    with_census: bool,
) -> torch.Tensor:
    """Rewrite ``packed`` ([M, 8] int32, contiguous) in place into ``rank``'s two-window id space; returns it.
    v2: ``MUSE_VR_RWP_RULE=cost`` (read per call) takes the cost rule (``place_cost_``); the count rule is unchanged."""
    if rule() == 1:
        return place_cost_(packed, rank, mode, census, with_census)
    n = packed.numel()
    slots = max(16, triton.next_power_of_2(n))
    _rwp_place_kernel[(1,)](
        packed,
        mode,
        census,
        rank,
        n,
        SLOTS=slots,
        EXPERTS=EXPERTS,
        RANKS=RANKS,
        BLOCK=BLOCK,
        CENSUS=with_census,
        # GB300, graph of 60 launches, us per launch (census on) at 4 / 8 warps: M16 2.56 / 4.88, M32 2.43 / 2.49,
        # M64 3.48 / 3.11, M128 4.91 / 4.20
        num_warps=4 if slots <= 256 else 8,
    )
    return packed


# --------------------------------------------------------------------------------------------------------------------
# Serving: the per-forward switch, the routing / prepare / expert hooks, the mode poller and the census log
# --------------------------------------------------------------------------------------------------------------------
STATE = SimpleNamespace(
    installed=False,
    on=False,
    lo=16,
    hi=128,
    rank=0,
    mode=None,
    census=None,
    with_census=True,
    check=False,
    err=None,
    orig={},
    scratch=None,
)


def enabled() -> bool:
    return os.environ.get(ENV_ON, "").strip() == "1"


def arm(forward_batch, ran: bool, num_tokens: int) -> None:
    """Layer 0 of every forward: RWP serves this forward's MoE layers 1-60 when the kernel does not run it and it is a
    target-verify forward of ``lo..hi`` rows (the decision is made in Python, so each CUDA graph captures one path)."""
    STATE.on = bool(
        STATE.installed
        and not ran
        and forward_batch is not None
        and forward_batch.forward_mode.is_target_verify()
        and STATE.lo <= int(num_tokens) <= STATE.hi
    )


def _window(ff) -> SimpleNamespace:
    st = ff._replicated_experts.stacks
    ex = ff.sgl_experts
    w = SimpleNamespace(
        w13=st["w3_w1_weight"][:WINDOW],
        sf13=st["w3_w1_weight_scale"][:WINDOW].view(torch.float8_e4m3fn),
        w2=st["w2_weight"][:WINDOW],
        sf2=st["w2_weight_scale"][:WINDOW].view(torch.float8_e4m3fn),
        alpha1=st["fc31_alpha"][:WINDOW].contiguous(),
        scale_c=st["fc31_scale_c"][:WINDOW].contiguous(),
        alpha2=st["fc2_alpha"][:WINDOW].contiguous(),
        # the activations' global scale, shaped as SGLang's own (fill_expert_stacks: fc31_input_scale = 1 / max)
        in_quant=ff.experts.fc31_input_scale.reshape(ex.w13_input_scale_quant.shape)
        .to(ex.w13_input_scale_quant.dtype)
        .contiguous(),
    )
    assert w.w13.shape[0] == WINDOW and w.alpha1.shape == (WINDOW,), (
        tuple(w.w13.shape),
        tuple(w.alpha1.shape),
    )
    return w


def _hook_routing(block, layer: int) -> None:
    original = block._routing_op

    class _Placed:
        __slots__ = ("op",)

        def __init__(self, op):
            self.op = op

        @property
        def expert_bias(self):
            return self.op.expert_bias

        def __call__(self, *args, **kwargs):
            out = self.op(*args, **kwargs)
            if STATE.on and kwargs.get("want_packed") and out[2] is not None:
                packed = out[2]
                assert (
                    packed.is_contiguous()
                    and packed.dtype == torch.int32
                    and packed.shape[1] == TOP_K
                )
                if STATE.check:
                    STATE.orig[layer] = packed.clone()
                place_(
                    packed,
                    STATE.rank,
                    STATE.mode,
                    STATE.census[layer],
                    STATE.with_census,
                )
            return out

    def routing_op():
        op = original()
        return _Placed(op) if STATE.on else op

    block._routing_op = routing_op


def _hook_experts(ex, win, layer: int) -> None:
    from sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant import (
        fused_norm_fp4_quant_static,
    )

    original_prepare = ex.prepare_input
    original_forward = ex.forward

    def prepare_input(hidden_states, pre_expert_norm=None):
        if not STATE.on:
            return original_prepare(hidden_states, pre_expert_norm)
        hs_fp4, hs_scale_linear = fused_norm_fp4_quant_static(
            hidden_states,
            ex._pre_norm_weight(pre_expert_norm),
            pre_expert_norm.eps,
            win.in_quant,
        )
        hs_scale = hs_scale_linear.view(torch.float8_e4m3fn).reshape(
            *hs_scale_linear.shape[:-1], -1
        )
        return hs_fp4, hs_scale, None

    def forward(
        hidden_states,
        topk_scores,
        topk_ids,
        post_expert_norm,
        pre_expert_norm=None,
        packed_topk_ids=None,
        prepared_input=None,
        *,
        ar_workspace=None,
    ):
        if not STATE.on:
            return original_forward(
                hidden_states,
                topk_scores,
                topk_ids,
                post_expert_norm,
                pre_expert_norm=pre_expert_norm,
                packed_topk_ids=packed_topk_ids,
                prepared_input=prepared_input,
                ar_workspace=ar_workspace,
            )
        # the ids were placed on the router's stream: without them the window call would run foreign ids
        assert packed_topk_ids is not None, "RWP: the routing gave no packed ids"
        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmDeferredFinalizeOutput,
        )

        num_tokens = hidden_states.shape[0]
        if prepared_input is None:
            prepared_input = prepare_input(hidden_states, pre_expert_norm)
        hs_fp4, hs_scale, per_token_scale = prepared_input
        assert per_token_scale is None
        gemm2_out, expert_weights, e2p = trtllm_fp4_block_scale_routed_moe(
            topk_ids=packed_topk_ids,
            routing_bias=None,
            hidden_states=hs_fp4,
            hidden_states_scale=hs_scale,
            gemm1_weights=win.w13,
            gemm1_weights_scale=win.sf13,
            gemm1_bias=None,
            gemm1_alpha=getattr(ex, "gemm1_alpha", None),
            gemm1_beta=getattr(ex, "gemm1_beta", None),
            gemm1_clamp_limit=getattr(ex, "gemm1_clamp_limit", None),
            gemm2_weights=win.w2,
            gemm2_weights_scale=win.sf2,
            gemm2_bias=None,
            output1_scale_scalar=win.scale_c,
            output1_scale_gate_scalar=win.alpha1,
            output2_scale_scalar=win.alpha2,
            per_token_scale=None,
            num_experts=EXPERTS,
            top_k=topk_ids.shape[1],
            n_group=0,
            topk_group=0,
            intermediate_size=ex.intermediate_size_per_partition,
            local_expert_offset=0,
            local_num_experts=WINDOW,
            routed_scaling_factor=1.0,
            routing_method_type=1,
            do_finalize=False,
            activation_type=3,
        )[:3]
        out = ex._finalize_deferred_output(
            FlashInferTrtllmDeferredFinalizeOutput(
                gemm2_out=gemm2_out,
                expert_weights=expert_weights,
                expanded_idx_to_permuted_idx=e2p,
                top_k=topk_ids.shape[1],
            ),
            num_tokens=num_tokens,
            post_expert_norm=post_expert_norm,
            out_dtype=hidden_states.dtype,
            ar_workspace=ar_workspace,
        )
        if STATE.check:
            # the stock call on the same input: SGLang's own prepare (rank-local scale) and ids (own block only)
            ref = original_forward(
                hidden_states,
                topk_scores,
                topk_ids,
                post_expert_norm,
                pre_expert_norm=pre_expert_norm,
                packed_topk_ids=STATE.orig[layer],
                prepared_input=original_prepare(hidden_states, pre_expert_norm),
                ar_workspace=ar_workspace,
            )
            d = out.float() - ref.float()
            r = ref.float()
            STATE.err[layer, 0] += d.pow(2).sum()
            STATE.err[layer, 1] += r.pow(2).sum()
            STATE.err[layer, 2] = torch.maximum(STATE.err[layer, 2], d.abs().max())
            STATE.err[layer, 3] = torch.maximum(STATE.err[layer, 3], r.abs().max())
            STATE.err[layer, 4] += 1
        return out

    ex.prepare_input = prepare_input
    ex.forward = forward


def _refusals(layers) -> List[str]:
    out = []
    for f in layers[1:-1]:
        ex = f.feed_forward.sgl_experts
        if getattr(ex, "use_marlin", False):
            out.append("marlin experts")
        if ex.quant_config.use_per_token_activation:
            out.append(
                "per-token activation scales (RWP serves the static global scale)"
            )
        if f.feed_forward._replicated_experts is None:
            out.append(f"layer {f.self_attn.layer_idx}: no expert stacks")
        if (
            ex.global_num_experts != EXPERTS
            or ex.num_local_experts != BLOCK
            or ex.top_k != TOP_K
        ):
            out.append(
                f"layer {f.self_attn.layer_idx}: experts {ex.global_num_experts}/{ex.num_local_experts}/{ex.top_k}"
            )
    return sorted(set(out))


def install(layers, rank: int) -> None:
    """Hook layers 1-60's MoE (after ``fill_expert_stacks``); local, no communication. Raises on a refusal."""
    reasons = _refusals(layers)
    if reasons:
        raise ValueError("RWP: " + "; ".join(reasons))
    dev = torch.device("cuda", torch.cuda.current_device())
    lo, _, hi = (os.environ.get(ENV_ROWS, "") or "16,128").partition(",")
    STATE.lo, STATE.hi = int(lo), int(hi)
    # FXT-10 12-04 (skew2v02p): rows cap 2048 // TOP_K -> 4096 // TOP_K (T <= 512)
    assert 16 <= STATE.lo <= STATE.hi <= 4096 // TOP_K, (STATE.lo, STATE.hi)
    STATE.rank = rank
    STATE.mode = torch.full(
        (1,), int(os.environ.get(ENV_MODE, "") or 1), dtype=torch.int32, device=dev
    )
    STATE.with_census = (os.environ.get(ENV_CENSUS, "") or "1") == "1"
    STATE.census = torch.zeros(
        (len(layers), len(CENSUS_FIELDS)), dtype=torch.int32, device=dev
    )
    STATE.check = (os.environ.get(ENV_CHECK, "") or "0") == "1"
    STATE.err = torch.zeros((len(layers), 5), dtype=torch.float32, device=dev)
    STATE.scratch = torch.zeros(
        2 * EXPERTS, dtype=torch.int32, device=dev
    )  # v2 cost rule (one launch at a time)
    for f in layers[1:-1]:
        ff = f.feed_forward
        layer = int(f.self_attn.layer_idx)
        _hook_routing(f.sgl_layer.mlp, layer)
        _hook_experts(ff.sgl_experts, _window(ff), layer)
    STATE.mode_host = int(os.environ.get(ENV_MODE, "") or 1)
    STATE.pending_mode, STATE.replays, STATE.flips = None, 0, []
    STATE.census_host = torch.zeros(STATE.census.shape, dtype=torch.int32).pin_memory()
    STATE.err_host = torch.zeros(STATE.err.shape, dtype=torch.float32).pin_memory()
    # The decode replay entry (replay_tick) is reached through skew2's HookRegistry AROUND hook on
    # DecodeCudaGraphRunner.execute, a pass-through until this flag is set.
    STATE.installed = True
    threading.Thread(target=_watch, name="msfp-rwp", daemon=True).start()
    logger.info(
        "[rwp] rank %d: installed on layers %d-%d: two-window placement, rows %d-%d, mode %d, census %d, mode file %s",
        rank,
        int(layers[1].self_attn.layer_idx),
        int(layers[-2].self_attn.layer_idx),
        STATE.lo,
        STATE.hi,
        STATE.mode_host,
        int(STATE.with_census),
        os.environ.get(ENV_MODE_FILE) or "-",
    )


def replay_tick() -> None:
    """The decode graph runner's replay entry (main thread, between steps, never inside a capture): applies a pending
    mode flip on the current stream and every ``COPY_EVERY`` replays enqueues the census / check counters' copy into
    pinned host memory (non-blocking). The watcher thread makes no CUDA call: the flashinfer autotuner and SGLang
    capture graphs in global capture mode, where another thread's synchronize invalidates the capture.

    Called by skew2's AROUND hook on ``DecodeCudaGraphRunner.execute`` (registered through HookRegistry) before the
    original replay, once ``STATE.installed`` is set; the former direct class patch ran the same body at that point."""
    if not STATE.installed or torch.cuda.is_current_stream_capturing():
        return
    pending = STATE.pending_mode
    if pending is not None and pending != STATE.mode_host:
        STATE.mode.fill_(pending)
        STATE.mode_host = pending
        STATE.flips.append((time.time(), pending))
    STATE.replays += 1
    if STATE.replays % COPY_EVERY == 0:
        STATE.census_host.copy_(STATE.census, non_blocking=True)
        if STATE.check:
            STATE.err_host.copy_(STATE.err, non_blocking=True)


COPY_EVERY = 100


def _watch() -> None:
    """Mode file poll (0.5 s) and census / check log from the pinned copies (every ``MUSE_VR_RWP_CENSUS_S`` s while
    they move). No CUDA calls (see ``replay_tick``)."""
    path = os.environ.get(ENV_MODE_FILE, "").strip()
    every = float(os.environ.get(ENV_CENSUS_S, "") or 10)
    seen_mtime, logged_flips = None, 0
    last = STATE.census_host.clone()
    last_log = time.time()
    while True:
        time.sleep(0.5)
        try:
            if path:
                st = os.stat(path)
                if st.st_mtime != seen_mtime:
                    seen_mtime = st.st_mtime
                    STATE.pending_mode = int(open(path).read().strip() or 1)
            while logged_flips < len(STATE.flips):
                t, m = STATE.flips[logged_flips]
                logged_flips += 1
                logger.info(
                    "[rwp] rank %d: mode %d applied at %s",
                    STATE.rank,
                    m,
                    time.strftime("%H:%M:%S", time.localtime(t)),
                )
            if STATE.with_census and time.time() - last_log >= every:
                last_log = time.time()
                host = STATE.census_host.clone()
                d = (host - last).sum(0).tolist()
                last = host
                if d[0] > 0:
                    c = d[0]
                    logger.info(
                        "[rwp] rank %d census: mode %d calls %d distinct %.2f max_load %.3f max_balanced %.3f "
                        "max_placed %.3f (per layer call)",
                        STATE.rank,
                        STATE.mode_host,
                        c,
                        d[1] / c,
                        d[2] / c,
                        d[3] / c,
                        d[4] / c,
                    )
                if STATE.check:
                    e = STATE.err_host.clone()
                    e = e[e[:, 4] > 0]
                    if len(e):
                        rel = (e[:, 0] / e[:, 1].clamp_min(1e-30)).sqrt()
                        logger.info(
                            "[rwp] rank %d check: calls %d layers %d rel_l2 mean %.3e max %.3e max_abs_err %.3e "
                            "max_abs_ref %.3e (cumulative)",
                            STATE.rank,
                            int(e[:, 4].sum()),
                            len(e),
                            float(rel.mean()),
                            float(rel.max()),
                            float(e[:, 2].max()),
                            float(e[:, 3].max()),
                        )
        except Exception:  # never take the server down from the watcher
            logger.exception("[rwp] watcher")
            time.sleep(5)
