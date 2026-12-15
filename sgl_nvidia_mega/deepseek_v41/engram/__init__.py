# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/layers/engram.py (Engram.forward) and python/sglang/srt/models/deepseek_v4.py.
"""The Engram layers: table lookup, WKV GEMM and gate, before the layer's attention.

``hashes`` computes the step's token hashes once; ``apply`` runs one Engram layer
on the materialized streams and writes its output back as the residual. Stock:
``Engram.forward`` (lookup -> WKV -> ``engram_gate``) from its own parts, and the
DeepSeek-V4.1 image-token rows keep their residual, as SGLang's layer loop does.
With the ``engram`` slot (``prefetch``), ``hashes`` also issues every layer's own
rows on a side stream, ``before_moe`` / ``before_layer`` run the prefetch's two
main-stream all-reduces at its layers, and ``apply`` only gates. With slot
``prologue_fork``, ``fork`` runs the hashes and the prefetch's lookups on the Engram
stream from the step start (they read only the step's inputs); the prefetch's two
all-reduces stay on the main stream at their layers. With slot ``engram_publish`` the
second all-reduce is gone: each Engram layer's WKV columns are published into every
rank's mailbox from the Engram stream and collected on the main stream at the layer
(prefetch.py, exchange.py). With slot ``engram_tail`` a text-only step's collect, gate
and attention-input combine are one launch behind hop B (tail.py): ``apply`` hands the
boundary the gated streams with the attention's input already built.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

from sgl_nvidia_mega.deepseek_v41 import arch, boundary

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/engram.py": (
        "engram_gate",
        "embed",
        "forward(cp_all_tokens)",
        "wkv",
        "q_weight",
        "k_weight",
        "eps",
        "clamp_value",
        "layer_hash_index",
        "image_token_id",
    ),
    "srt/models/deepseek_v4.py": ("engram_hasher", "engram", "config"),
    "srt/configs/deepseek_v41.py": ("vision_n_layers",),
    "srt/model_executor/forward_batch_info.py": ("contains_mm_inputs",),
}


class Bound(NamedTuple):
    """``st.bound["engram"]``: the prefetch (or None) and why it is off; with slot
    ``prologue_fork`` the stream the hashes fork onto (the prefetch's when built)."""

    prefetch: object
    reason: str
    stream: object = None


def build(model, ctx, group):
    import torch

    from sgl_nvidia_mega.deepseek_v41 import runtime
    from sgl_nvidia_mega.deepseek_v41.engram import prefetch

    if "engram" not in runtime.SLOTS:
        bound = Bound(None, "stock (SGLANG_NVIDIA_MEGAKERNEL_SLOTS)")
    else:
        publish = "engram_publish" in runtime.SLOTS
        heads = model.model.layers[model.model.start_layer].self_attn.n_local_heads
        # a default start takes engram_split_wkv at attention TP8 only
        # (RUBIN_ATTN_TP8_SLOTS), and engram_tail with it
        split_wkv = runtime.default_takes("engram_split_wkv", heads)
        # engram_wkv_ll / engram_gate_fuse: sm103's (SLOT_ARCHES)
        wkv_ll = runtime.takes("engram_wkv_ll")
        fused_gate = publish and runtime.takes("engram_gate_fuse")
        built, why = prefetch.build(
            model,
            ctx,
            group,
            publish=publish,
            split_wkv=split_wkv,
            tail=runtime.default_takes("engram_tail", heads),
            wkv_ll=wkv_ll,
            fused_gate=fused_gate,
        )
        if built is not None:
            built.split_wkv = split_wkv
        bound = Bound(built, why)
    if "prologue_fork" in runtime.SLOTS and model.model.engram_hasher is not None:
        stream = bound.prefetch.stream if bound.prefetch else torch.cuda.Stream()
        bound = bound._replace(stream=stream)
    return bound


_FORKED = "engram.forked"  # st.scratch: the hashes were forked at the step start
# st.scratch: the forked hashes' event until the stock apply joins it (the prefetch
# joins its own later events instead)
_HASHED = "engram.hashed"
# st.scratch: layer id whose mailbox collect + gate + hc_combine_norm_mxfp8 are fused
_FUSED_LAYER = "engram.fused_layer"
# st.scratch: list of fused Engram layer ids whose publish events join at finish()
_FUSED_JOINS = "engram.fused_joins"
# st.scratch: layer id where prefetch.reduce() already launched early on the side stream
_REDUCED = "engram.reduced"


def fork(st) -> None:
    """Slot prologue_fork, at the step start: ``hashes`` on the Engram stream (with
    the prefetch's lookups behind them)."""
    import torch

    hasher, side = st.model.engram_hasher, st.bound["engram"].stream
    if hasher is None or side is None:
        return
    main = torch.cuda.current_stream()
    side.wait_stream(main)
    with torch.cuda.stream(side):
        st.hash_ids = hasher(st.input_ids, st.fb)
        if st.slots.engram_prefetch:
            st.bound["engram"].prefetch.issue(st.hash_ids)
        else:
            st.scratch[_HASHED] = torch.cuda.Event()
            st.scratch[_HASHED].record(side)
    st.hash_ids.record_stream(main)
    st.scratch[_FORKED] = True


def hashes(st) -> None:
    """The step's token hashes [rows, Engram layers, hash columns], or None; with the
    prefetch, every Engram layer's lookup + WKV issued right after them. A no-op
    after ``fork``."""
    if _FORKED in st.scratch:
        return
    hasher = st.model.engram_hasher
    st.hash_ids = hasher(st.input_ids, st.fb) if hasher is not None else None
    if st.slots.engram_prefetch and st.hash_ids is not None:
        st.bound["engram"].prefetch.issue(st.hash_ids)


def _join_hashes(st) -> None:
    """The main stream waits for the forked hashes before reading them."""
    import torch

    hashed = st.scratch.pop(_HASHED, None)
    if hashed is not None:
        torch.cuda.current_stream().wait_event(hashed)


def _can_fuse_gate(layer, st) -> bool:
    """Whether layer ``layer``'s Engram collect, gate, and attention mHC pre-norm +
    MXFP8 quantize run in one fused PDL cluster kernel (slot engram_gate_fuse)."""
    from sgl_nvidia_mega.deepseek_v41.engram.exchange import FUSED_HC, FUSED_HIDDEN

    prefetch = st.bound["engram"].prefetch
    if (
        not getattr(prefetch, "fused_gate", False)
        or prefetch.exchange is None
        or layer is None
        or layer.engram is None
        or st.layer_id not in prefetch.layers
    ):
        return False
    config = st.model.config
    if (
        config.model_type == "deepseek_v41"
        and config.vision_n_layers > 0
        and st.fb.contains_mm_inputs()
    ):
        return False
    if boundary.engram_input_norm(layer, st) is None:
        return False
    state = boundary.materialize(layer, st)
    x, pre = state.residual, state.pre
    if (
        pre is None
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.shape[1:] != (FUSED_HC, FUSED_HIDDEN)
        or not 0 < x.shape[0] <= prefetch.exchange.max_rows
        or pre.dtype != torch.float32
        or not pre.is_contiguous()
        or pre.shape != (x.shape[0], FUSED_HC)
    ):
        return False
    e = layer.engram
    return (
        e.q_weight.is_contiguous()
        and e.k_weight.is_contiguous()
        and e.q_weight.shape == (FUSED_HC, FUSED_HIDDEN)
        and e.k_weight.shape == (FUSED_HC, FUSED_HIDDEN)
        and e.q_weight.dtype in (torch.bfloat16, torch.float32)
        and e.k_weight.dtype in (torch.bfloat16, torch.float32)
    )


def _layer_attn_private_hop(layer, st, rows: int) -> bool:
    """Whether ``layer``'s attention post is guaranteed to run on a private hop."""
    if not boundary.uses_private_hop(layer, "attn", rows, st):
        return False
    b = st.bound.get("boundary")
    if b._two_shot_fits(rows, layer, "attn"):
        return True
    return bool(
        getattr(st.slots, "hop_a", False)
    ) and layer.self_attn.layer_id in st.bound.get("attention", {})


def _layer_moe_private_hop(layer, st, rows: int) -> bool:
    """Whether ``layer``'s MoE post is guaranteed to run on a private hop."""
    if not boundary.uses_private_hop(layer, "ffn", rows, st):
        return False
    moe_bound = st.bound.get("moe") if getattr(st.slots, "routed", False) else None
    return moe_bound is not None and layer.layer_id in moe_bound.slots


def before_moe(i: int, st, layer=None) -> None:
    """Layer ``i`` between its attention and its MoE: the prefetch's lookup reduce."""
    if st.slots.engram_prefetch and st.hash_ids is not None:
        prefetch = st.bound["engram"].prefetch
        if i == prefetch.reduce_at:
            scratch = getattr(st, "scratch", None)
            if scratch is not None and scratch.pop(_REDUCED, None) == i:
                return
            on_side = (
                layer is not None
                and _reduces_on_side()
                and getattr(prefetch, "exchange", None) is not None
                and _layer_moe_private_hop(layer, st, prefetch.rows)
            )
            if on_side:
                prefetch.reduce(on_side_stream=True)
            else:
                prefetch.reduce()


def _multimodal(st) -> bool:
    """A DeepSeek-V4.1 step with image tokens (their rows keep the residual)."""
    config = st.model.config
    return (
        config.model_type == "deepseek_v41"
        and config.vision_n_layers > 0
        and st.fb.contains_mm_inputs()
    )


def _tail(i: int, st):
    """Slot engram_tail: the tail that serves Engram layer ``i`` this step, or None. A
    text-only step of the prefetch's widths; decided before the layer's publish join,
    since the tail then reads the mailbox itself."""
    if not st.slots.engram_prefetch:
        return None
    tail = getattr(st.bound["engram"].prefetch, "tail", None)
    if tail is None or i not in tail.layers or st.hash_ids is None:
        return None
    if st.hash_ids.size(0) > tail.max_rows:
        return None
    return None if _multimodal(st) else tail


_served: set = set()


def _reduces_on_side() -> bool:
    """The Engram lookup reduce on the side stream where the layer's posts run on
    private hops (``before_layer`` / ``before_moe``): sm103's schedule. sm107 keeps the
    reduce on the main stream at ``reduce_at``, the schedule it was measured with."""
    return arch.directory() == "sm103"


def before_layer(i: int, st, layer=None) -> None:
    """Layer ``i`` before its Engram: the prefetch's WKV gather (with slot
    engram_publish: a later layer's WKV columns, and an Engram layer's collect, which
    slot engram_tail leaves to the tail and slot engram_gate_fuse to its fused kernel,
    after the late projection it starts here); on sm103 (``_reduces_on_side``), the
    lookup reduce on the side stream at ``reduce_at`` when the layer runs on private
    hops."""
    if st.slots.engram_prefetch and st.hash_ids is not None:
        prefetch = st.bound["engram"].prefetch
        if (
            layer is not None
            and _reduces_on_side()
            and i == getattr(prefetch, "reduce_at", None)
            and getattr(prefetch, "exchange", None) is not None
            and _layer_attn_private_hop(layer, st, prefetch.rows)
            and _layer_moe_private_hop(layer, st, prefetch.rows)
        ):
            prefetch.reduce(on_side_stream=True)
            scratch = getattr(st, "scratch", None)
            if scratch is not None:
                scratch[_REDUCED] = i
        if prefetch.exchange is None:
            if i == prefetch.gather_at:
                prefetch.gather()
        elif layer is not None and _can_fuse_gate(layer, st):
            prefetch.start_late_project(i)
            st.scratch[_FUSED_LAYER] = i
        elif _tail(i, st) is None:
            prefetch.at_layer(i)
        else:
            prefetch.at_layer(i, collect=False)


def finish(st) -> None:
    """Join any deferred fused Engram publish events back to the main stream at the
    end of the layer loop (avoiding mid-layer DAG join nodes that break PDL)."""
    scratch = getattr(st, "scratch", None)
    if scratch is None:
        return
    joins = scratch.pop(_FUSED_JOINS, None)
    if not joins:
        return
    bound = st.bound.get("engram")
    prefetch = bound.prefetch if bound is not None else None
    if prefetch is None:
        return
    for layer_id in joins:
        prefetch.join_published(layer_id)


def apply(layer, st) -> None:
    """``layer.engram`` on ``st.state.residual`` (materialized by the runtime)."""
    from sglang.srt.layers.engram import engram_gate

    scratch = getattr(st, "scratch", None)
    if scratch is not None and scratch.pop(_FUSED_LAYER, None) == st.layer_id:
        prefetch = st.bound["engram"].prefetch
        norm_weight, norm_eps = boundary.engram_input_norm(layer, st)
        o, y, q, s = prefetch.collect_gate_combine_norm_mxfp8(
            st.layer_id,
            st.state.residual,
            st.state.pre,
            norm_weight,
            norm_eps,
        )
        boundary.set_residual_quantized(st, o, y, q, s)
        scratch.setdefault(_FUSED_JOINS, []).append(st.layer_id)
        return

    engram, config = layer.engram, st.model.config
    x = st.state.residual
    tail = _tail(st.layer_id, st)
    if tail is not None:
        if tail.takes(st.layer_id, x, st.state.pre):
            if (st.layer_id, x.size(0)) not in _served:
                _served.add((st.layer_id, x.size(0)))
                logging.getLogger(__name__).info(
                    "NVIDIA megakernel: Engram tail serves layer %d at %d rows",
                    st.layer_id,
                    x.size(0),
                )
            gated, rows, q, sf = tail(st.layer_id, x, st.state.pre)
            boundary.set_input(st, gated, rows, q, sf)
            return
        # the tail declined this call after its publish join: collect as without it
        st.bound["engram"].prefetch.collect(st.layer_id)
    if st.slots.engram_prefetch:
        out = st.bound["engram"].prefetch.gate(st.layer_id, x)
    else:
        _join_hashes(st)
        ids = st.hash_ids[:, engram.layer_hash_index]
        emb = engram.embed(ids, st.fb, cp_all_tokens=False)
        kv, _ = engram.wkv(emb.flatten(-2))
        # Match Engram.forward's gate specialization even for text-only batches.
        # Omitting its token IDs selects a different compiled kernel.
        out = engram_gate(
            x,
            kv,
            engram.q_weight,
            engram.k_weight,
            engram.eps,
            engram.clamp_value,
            st.input_ids if engram.image_token_id is not None else None,
            engram.image_token_id,
        )
    # The stock gate handles image rows itself. The prefetch still gates without
    # token IDs, so only its multimodal batches need this separate select.
    if st.slots.engram_prefetch and _multimodal(st):
        image = st.input_ids == config.image_token_id
        out = torch.where(image[:, None, None], x, out)
    boundary.set_residual(st, out)
