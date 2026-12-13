# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replica-window placement (RWP) for the stock multi-request verify steps (slot ``rwp``).

Steps of 2+ requests (16+ rows) run SGLang's stock MoE layers, where every rank runs only its own 32-expert block and
the finalize all-reduce waits for the rank with the most selected experts. When every rank also holds its ring
predecessor's block (the window stacks: verify_mk's ``[own | r-1 | r-2]``, ``facades.fill_expert_stacks``, on a server
that runs verify_mk; skew2's ``[own | r-1]`` otherwise), each selected expert can run on its owner or on the owner's
ring successor (two windows, the stack's first 64 experts), as TensorRT-LLM's ``replicated_experts``
(``ring_buddy_assign``) does:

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

Whoever builds the window stacks installs it (verify_mk's build, or skew2's) when the ``rwp`` slot of
``--enable-nvidia-megakernel`` runs (its rule: ``runtime/slots.py``). It serves
target-verify steps of ``ROWS`` rows with the balanced placement (the program's ``mode`` word is 1), and keeps
per-layer census atomics (calls, distinct experts, max block load, balanced max load) that every rank logs every
``CENSUS_S`` seconds while they move. ``TILES`` / ``default_tile`` are SGLang's expert-call tiles, which skew2 pins.

Hooks (``register``, with the flag through verify_mk's ``register``; class-level AROUND hooks that pass through for
every module ``install`` did not take, so the target's layers 0 and 61 and any other model's stay stock):

* ``MuseSpark1xMoE.route`` (layers 1-60): the placement of the step's packed ids (``place``), on the router's side
  stream right behind the routing op, as SGLang's own route returns them;
* ``MuseSpark1xFp4Experts.prepare_input`` / ``forward`` (layers 1-60): the window call above.

Public entries for the other slots on the same windows: ``window_of(experts)`` (dmoe6), ``wrap_place`` (m9, skew2:
wrappers around the placement call), ``on_install`` / ``on_arm`` (dmoe8: its own BF16 windows, built and armed with
RWP's), ``place_kernel`` (dmoe8: the bare placement launch), and the expert relocation the window stacks are built with
(``relocate_experts`` / ``rebind_megamoe``, SGLang's).
"""

from __future__ import annotations

import functools
import logging
import threading
import time
from types import SimpleNamespace
from typing import Callable, List, Mapping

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
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType", "register", "AROUND"),
    "srt/models/muse_spark.py": ("MuseSpark1xMoE", "route"),
    "srt/layers/muse_spark/muse_spark_fp4_moe.py": (
        "MuseSpark1xFp4Experts",
        "prepare_input",
        "forward",
        "pre_norm_weight",
        "finalize_deferred_output",
        "relocate_local_experts",
    ),
    "srt/layers/muse_spark/muse_spark_megamoe.py": ("rebind_megamoe_shared_weights",),
}
# The expert relocation and the MegaMoE rebind come with the K-group SGLang change (S16: P42 / P43)
SGLANG_REQUIRES = {
    "srt/layers/muse_spark/muse_spark_megamoe.py:rebind_megamoe_shared_weights": (
        "sglang S16 (P43 rebind_megamoe_shared_weights)"
    ),
    "srt/layers/muse_spark/muse_spark_fp4_moe.py:relocate_local_experts": (
        "sglang S16 (P42 relocate_local_experts)"
    ),
}


logger = logging.getLogger(__name__)

EXPERTS = 256
RANKS = 8
BLOCK = EXPERTS // RANKS
WINDOW = 2 * BLOCK  # two windows: [own | predecessor]
TOP_K = 8
CENSUS_FIELDS = ("calls", "distinct", "max_load", "max_balanced", "max_placed")

ROWS = (16, 512)  # the target-verify rows it serves (lo, hi)
MODE = 1  # the program's mode word: 1 = balanced two-window placement (0, every expert on its owner, is not served)
CENSUS_S = 10  # seconds between two census log lines of a rank
RULE = 0  # skew2's fused place + populate (pp2) rule: 0 = the count rule above
TILES = (8, 16, 32, 64, 128, 192, 256)  # SGLang _FP4_MXFP8_TILE_NS
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"
_MS = "sglang.srt.models.muse_spark.MuseSpark1xMoE"
_FP4 = "sglang.srt.layers.muse_spark.muse_spark_fp4_moe.MuseSpark1xFp4Experts"
ROUTE = _MS + ".route"
FP4_PREPARE_INPUT = _FP4 + ".prepare_input"
FP4_FORWARD = _FP4 + ".forward"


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


def place_kernel(
    packed: torch.Tensor,
    rank: int,
    mode: torch.Tensor,
    census: torch.Tensor,
    with_census: bool,
) -> torch.Tensor:
    """Rewrite ``packed`` ([M, 8] int32, contiguous) in place into ``rank``'s two-window id space; returns it. The bare
    launch: ``place`` runs it inside the wrappers ``wrap_place`` added."""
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


# The placement call the routing hook makes; m9 still assigns its wrapper here until it moves to ``wrap_place``
place_ = place_kernel
# Wrappers around the placement call (``wrap_place``), innermost first
_PLACE_WRAPPERS: List[Callable] = []


def wrap_place(wrapper: Callable) -> None:
    """Wrap the placement call: ``wrapper(inner, packed, rank, mode, census, with_census)`` runs in place of ``inner``
    (the call as wrapped so far); the last wrapper added is the outermost. Adding the same wrapper again does nothing."""
    if wrapper not in _PLACE_WRAPPERS:
        _PLACE_WRAPPERS.append(wrapper)


def place(
    packed: torch.Tensor,
    rank: int,
    mode: torch.Tensor,
    census: torch.Tensor,
    with_census: bool,
) -> torch.Tensor:
    """The routing hook's placement: ``place_`` inside the ``wrap_place`` wrappers."""
    fn = place_
    for wrapper in _PLACE_WRAPPERS:
        fn = functools.partial(wrapper, fn)
    return fn(packed, rank, mode, census, with_census)


def default_tile(
    num_tokens: int, top_k: int = TOP_K, num_local_experts: int = BLOCK
) -> int:
    """SGLang's ``_trtllm_moe_default_tile_n`` (FlashInfer selectDefaultTileN): the stock EP8 call's tile, autotune off."""
    average = num_tokens * top_k / num_local_experts
    i = next((i for i, t in enumerate(TILES) if t >= average), len(TILES) - 1)
    return TILES[max(i - 1, 0)]


# --------------------------------------------------------------------------------------------------------------------
# Serving: the per-forward switch, the routing / prepare / expert hooks and the census log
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
)


# id(experts module of layers 1-60) -> the window it runs (``_window``); dmoe6 reads it through window_of
_WINDOWS: dict = {}
# id(MuseSpark1xMoE of layers 1-60) -> its layer index (the census row); the routing hook places only these layers' ids
_ROUTED: dict = {}
# Called after ``install`` with ``(layers, rank)`` / after ``arm`` with ``(forward_batch, ran, num_tokens)`` (dmoe8)
_INSTALL_LISTENERS: List[Callable] = []
_ARM_LISTENERS: List[Callable] = []


def register() -> None:
    """The class-level hooks of the routing and the FP4 experts, with the flag (verify_mk's ``register``): each passes
    through for a module ``install`` did not take."""
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(ROUTE, _route_around, HookType.AROUND)
    HookRegistry.register(FP4_PREPARE_INPUT, _prepare_input_around, HookType.AROUND)
    HookRegistry.register(FP4_FORWARD, _forward_around, HookType.AROUND)
    HOOK_REFUSAL = ""


def on_install(fn: Callable) -> None:
    """Run ``fn(layers, rank)`` at the end of every ``install`` (inside the same collective phase)."""
    if fn not in _INSTALL_LISTENERS:
        _INSTALL_LISTENERS.append(fn)


def on_arm(fn: Callable) -> None:
    """Run ``fn(forward_batch, ran, num_tokens)`` after every ``arm``."""
    if fn not in _ARM_LISTENERS:
        _ARM_LISTENERS.append(fn)


def enabled() -> bool:
    """Whether the ``rwp`` slot runs on this server."""
    from sgl_nvidia_mega.muse_spark import gate

    return gate.on("rwp")


def window_of(ex):
    """The window ``ex`` (an experts module of layers 1-60) runs once installed; None otherwise."""
    return _WINDOWS.get(id(ex))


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
    for fn in _ARM_LISTENERS:
        fn(forward_batch, ran, num_tokens)


# ---- the window stacks' expert relocation (SGLang's; the K group's S16, P42 / P43) ----
def relocate_experts(experts, stacks: Mapping[str, torch.Tensor]) -> None:
    """Move ``experts``' parameters named in ``stacks`` onto the stacks' leading ``num_local_experts`` rows (values
    kept; SGLang re-aliases its MegaMoE views). Assumes the K group's S16 signature:
    ``MuseSpark1x{Fp4,Bf16}Experts.relocate_local_experts(stacks)``, stacks keyed by parameter name."""
    experts.relocate_local_experts(stacks)


def rebind_megamoe(experts) -> None:
    """SGLang binds its MegaMoE views again from the experts' parameters (a no-op for a layer that never bound them).
    Assumes the K group's S16 signature: ``muse_spark_megamoe.rebind_megamoe_shared_weights(layer)``."""
    from sglang.srt.layers.muse_spark.muse_spark_megamoe import (
        rebind_megamoe_shared_weights,
    )

    rebind_megamoe_shared_weights(experts)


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


def _route_around(original, moe, *args, **kwargs):
    """AROUND ``MuseSpark1xMoE.route``: on a layer 1-60 of an armed forward, the packed ids the routing op returned
    (``want_packed``) are placed in place into this rank's window id space, on the router's stream."""
    out = original(moe, *args, **kwargs)
    layer = _ROUTED.get(id(moe))
    if layer is None or not STATE.on or out[3] is None:
        return out
    packed = out[3]
    assert (
        packed.is_contiguous()
        and packed.dtype == torch.int32
        and packed.shape[1] == TOP_K
    )
    place(packed, STATE.rank, STATE.mode, STATE.census[layer], STATE.with_census)
    return out


def _window_input(ex, win, hidden_states, pre_expert_norm=None):
    from sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant import (
        fused_norm_fp4_quant_static,
    )

    hs_fp4, hs_scale_linear = fused_norm_fp4_quant_static(
        hidden_states,
        ex.pre_norm_weight(pre_expert_norm),
        pre_expert_norm.eps,
        win.in_quant,
    )
    hs_scale = hs_scale_linear.view(torch.float8_e4m3fn).reshape(
        *hs_scale_linear.shape[:-1], -1
    )
    return hs_fp4, hs_scale, None


def _prepare_input_around(original, ex, *args, **kwargs):
    """AROUND ``MuseSpark1xFp4Experts.prepare_input``: the window call's input on a layer 1-60 of an armed forward."""
    win = _WINDOWS.get(id(ex))
    if win is None or not STATE.on:
        return original(ex, *args, **kwargs)
    return _window_input(ex, win, *args, **kwargs)


def _forward_around(original, ex, *args, **kwargs):
    """AROUND ``MuseSpark1xFp4Experts.forward``: the window call on a layer 1-60 of an armed forward."""
    win = _WINDOWS.get(id(ex))
    if win is None or not STATE.on:
        return original(ex, *args, **kwargs)
    return _window_forward(ex, win, *args, **kwargs)


def _window_forward(
    ex,
    win,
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
    # the ids were placed on the router's stream: without them the window call would run foreign ids
    assert packed_topk_ids is not None, "RWP: the routing gave no packed ids"
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        FlashInferTrtllmDeferredFinalizeOutput,
    )

    num_tokens = hidden_states.shape[0]
    if prepared_input is None:
        prepared_input = _window_input(ex, win, hidden_states, pre_expert_norm)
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
    return ex.finalize_deferred_output(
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
    STATE.lo, STATE.hi = ROWS
    assert 16 <= STATE.lo <= STATE.hi <= 4096 // TOP_K, (STATE.lo, STATE.hi)
    STATE.rank = rank
    STATE.mode = torch.full((1,), MODE, dtype=torch.int32, device=dev)
    STATE.census = torch.zeros(
        (len(layers), len(CENSUS_FIELDS)), dtype=torch.int32, device=dev
    )
    for f in layers[1:-1]:
        ff = f.feed_forward
        _ROUTED[id(f.sgl_layer.mlp)] = int(f.self_attn.layer_idx)
        _WINDOWS[id(ff.sgl_experts)] = _window(ff)
    STATE.mode_host = MODE
    STATE.replays = 0
    STATE.census_host = torch.zeros(STATE.census.shape, dtype=torch.int32).pin_memory()
    # The decode replay entry (replay_tick) is reached through verify_mk's (or skew2's) HookRegistry AROUND hook on
    # DecodeCudaGraphRunner.execute, and the routing / expert hooks engage, once this flag is set.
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
        "-",
    )
    for fn in _INSTALL_LISTENERS:
        fn(layers, rank)


def replay_tick() -> None:
    """The decode graph runner's replay entry (main thread, between steps, never inside a capture): every
    ``COPY_EVERY`` replays enqueues the census counters' copy into pinned host memory (non-blocking). The watcher
    thread makes no CUDA call: the flashinfer autotuner and SGLang capture graphs in global capture mode, where another
    thread's synchronize invalidates the capture.

    Called by verify_mk's (or skew2's) AROUND hook on ``DecodeCudaGraphRunner.execute`` (registered through
    HookRegistry) before the original replay, once ``STATE.installed`` is set."""
    if not STATE.installed or torch.cuda.is_current_stream_capturing():
        return
    STATE.replays += 1
    if STATE.replays % COPY_EVERY == 0:
        STATE.census_host.copy_(STATE.census, non_blocking=True)


COPY_EVERY = 100


def _watch() -> None:
    """The census log from the pinned copy (every ``CENSUS_S`` s while it moves; polled every 0.5 s). No CUDA calls
    (see ``replay_tick``)."""
    last = STATE.census_host.clone()
    last_log = time.time()
    while True:
        time.sleep(0.5)
        try:
            if time.time() - last_log >= CENSUS_S:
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
        except Exception:  # never take the server down from the watcher
            logger.exception("[rwp] watcher")
            time.sleep(5)
