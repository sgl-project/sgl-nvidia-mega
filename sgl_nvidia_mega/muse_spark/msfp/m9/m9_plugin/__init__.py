# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""m9: TP8 decode / verify MoE side-chain levers (router logits, routing metadata, RWP placement).

At TP8 decode the router runs on the MoE side stream (cuBLAS TF32 split-K GEMM + splitKreduce + route_warp) and
trtllm-gen's routingIndices runs on the main stream after the join, so FC1 starts well after the main chain
(pre_expert GEMM + all-gather + FP4 quant) is ready. This plugin:

* RK-TC: router logits for RK_MIN_ROWS..M9_RK_MAX tokens from rk_tc.router_logits: TF32 tcgen05 split-K in one launch
  (the served cuBLAS TF32 class; summation order differs, deterministic). Replaces MuseSpark1xRouter.forward's F.linear.
  ``M9_RK_MAX`` (default 64, up to 256 = rk_tc.MAX_T) is the largest token count.
* RSIDE: builds the trtllm-gen routing metadata on the side stream right after route_warp (FlashInfer
  populate_trtllm_moe_routing_metadata_, one kernel) and launches the FP4 expert body from it
  (trtllm_fp4_block_scale_routed_moe(routing_metadata=...)), so routingIndices leaves the main stream. The slot's tile
  is the autotuner's tile for that token count (recorded on the first eager call per layer and T, which runs stock);
  later calls (the second warmup and the CUDA-graph capture) use it. ``M9_RSIDE_MAX`` (default 64) is the token cap.
* RSIDE under RWP: on a verify_mk server with MUSE_VR_RWP=1, RWP's _Placed wrapper rewrites the packed ids in place
  (rwp.place_, side stream) AFTER forward_jit returns, into this rank's window id space (expert call offset 0, 64 local
  experts). On a forward RWP serves (rwp.STATE.on), RSIDE skips the populate inside forward_jit and populates right
  after place_ (a wrapper on the module global rwp.place_, which _Placed looks up per call), from a slot keyed
  (layer, T, rwp) and sized by the window call's own kw (offset 0, nloc 64). Forwards RWP does not serve (B1
  megakernel, prefill / extend) keep the stock RSIDE slots.
* ``M9_A2=1``: under RWP, replace rwp.place_ + populate with ONE CuTe DSL launch (pp.place_populate: one CTA, PDL):
  integer index work only, same window ids, census, tile maps and BF16 weights; the within-expert slot order is atomic
  as in the stock kernel. Falls back to place_ + populate when pp.supported() says no (T > 64, other tile layouts).
  The kernel is JIT-compiled on eager calls, never inside graph capture.
* ``M9_RK_PUB=1``: RK-TC also publishes per-layer ready words for an early-starting expert kernel (dmoe6 E1-R): pub.py
  (control block, consumer protocol, engaged()). Logits bitwise the plain RK-TC call's; adds a step bump (one torch
  kernel) at MuseSpark1xModel.forward's start and, per router owner CTA, one named barrier + fence.acq_rel.gpu + its
  tile's relaxed ready stores.
Numerics: RSIDE and a2-P are bitwise identical to the stock step (same tile and config, the routing kernels only build
index maps); RK-PUB changes no value.

Other plugins use this module through sys.modules["m9_plugin"] (skew2: ``_S``, ``_rside_on``, ``_rwp_mod``,
``_alloc_meta``) and import ``rk_tc`` (fxt1) and ``pub`` (dmoe6).
"""

from __future__ import annotations

import logging
import os
import sys

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/layers/moe/moe_runner/flashinfer_trtllm.py": ("_trtllm_moe_default_tile_n",),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("m9_plugin")

RK_MIN_ROWS = 2  # T=1 stays on the exact FP32 cuBLAS GEMV


def _on(name: str) -> bool:
    return os.environ.get(name, "0") not in ("", "0")


class _State:
    def __init__(self):
        self.layer = None
        self.last_tactic = None
        self.meta = {}  # (id(layer), T) -> TrtllmMoERoutingMetadata (one slot)
        self.pool = {}  # (T, tile, E, top_k, offset, nloc) -> shared slot
        self.pending = None  # (packed topk tensor, metadata)
        self.rk_max = int(os.environ.get("M9_RK_MAX", "64"))
        self.rside_max = int(os.environ.get("M9_RSIDE_MAX", "64"))
        self.logged = set()
        self.n_meta = 0
        self.rwp = None  # the verify_mk rwp module once found
        self.rwp_looked = False
        self.n_rwp_pop = 0
        self.rside_hooked = (
            False  # the FlashInfer RSIDE hooks are registered (HookRegistry)
        )


_S = _State()


def _rside_on():
    if os.environ.get("MUSE_VR_RWP", "").strip() == "1" and _rwp_mod() is None:
        if _S.rwp_looked:
            _log_once(
                "rside-rwp-missing",
                "RSIDE refused: MUSE_VR_RWP=1 but no verify_mk rwp module is loaded",
            )
        return False
    return True


def _rwp_mod():
    """The verify_mk rwp module, found once in sys.modules; its place_ gets wrapped."""
    if _S.rwp is not None or _S.rwp_looked:
        return _S.rwp
    for name, mod in list(sys.modules.items()):
        if (
            name.endswith(".verify_mk.rwp")
            and hasattr(mod, "STATE")
            and callable(getattr(mod, "place_", None))
        ):
            _S.rwp = mod
            break
    if _S.rwp is not None:
        _install_place_wrap(_S.rwp)
        _S.rwp_looked = True
    else:  # rwp is imported at install_megakernel (model load, before any forward): stop scanning after a while
        _S.n_rwp_miss = getattr(_S, "n_rwp_miss", 0) + 1
        _S.rwp_looked = _S.n_rwp_miss > 2000
    return _S.rwp


def _rwp_live():
    """RWP serves this forward (verify_mk's layer 0 armed it): the expert call runs the window ids."""
    m = _rwp_mod() if os.environ.get("MUSE_VR_RWP", "").strip() == "1" else None
    return bool(
        m is not None
        and getattr(m.STATE, "installed", False)
        and getattr(m.STATE, "on", False)
    )


def _install_place_wrap(mod):
    if getattr(mod.place_, "_m9_wrapped", False):
        return
    orig = mod.place_

    def place_(packed, rank, mode, census, with_census):
        layer = _S.layer
        md = (
            _S.meta.get((id(layer), packed.shape[0], True))
            if layer is not None and _rside_on()
            else None
        )
        a2 = _on("M9_A2")
        if md is not None and a2 and not _capturing():
            from . import pp

            if pp.supported(md, packed.numel()):  # JIT outside graph capture
                pp.precompile(md, packed.numel(), with_census)
        if md is not None and a2 and packed.is_contiguous():
            from . import pp

            if pp.supported(
                md, packed.numel()
            ):  # a2-P: place_ + populate in one CuTe DSL launch
                pp.place_populate(packed, rank, mode, census, with_census, md)
                _S.pending = (packed, md)
                _S.n_rwp_pop += 1
                _log_once(
                    ("a2p", packed.shape[0]),
                    "a2-P fused place_+populate engaged at T=%d (after route_warp)",
                    packed.shape[0],
                )
                return packed
        out = orig(packed, rank, mode, census, with_census)
        if layer is not None and _rside_on():
            if md is not None:
                from flashinfer.fused_moe.core import (
                    populate_trtllm_moe_routing_metadata_,
                )

                populate_trtllm_moe_routing_metadata_(
                    md, packed
                )  # current stream = the MoE side stream, after place_
                _S.pending = (packed, md)
                _S.n_rwp_pop += 1
        return out

    place_._m9_wrapped = True
    mod.place_ = place_
    logger.warning("m9: RSIDE-after-RWP wrapper installed on %s.place_", mod.__name__)


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("m9: " + msg, *a)


def _capturing():
    import torch

    return torch.cuda.is_current_stream_capturing()


# ------------------------------------------------------------------------------------------------ RK
def _router_forward_around(original, self, hidden_states, *args, **kwargs):
    w = self.weight
    t = hidden_states.shape[0] if hidden_states.dim() == 2 else -1
    if args or kwargs or not (RK_MIN_ROWS <= t <= _S.rk_max):
        return original(self, hidden_states, *args, **kwargs)
    from . import rk_tc

    if rk_tc.covered(hidden_states, w):
        _log_once(
            ("rktc", t),
            "RK-TC (TF32 tcgen05 split-K) router logits engaged at T=%d (tactic %s)",
            t,
            rk_tc.tactic_for(t),
        )
        layer = getattr(self, "_m9_layer", None)
        rk_pub = _on("M9_RK_PUB")
        if rk_pub and layer is not None:
            from . import pub

            pub.LAST[layer] = t
            _log_once(
                ("rkpub", t),
                "RK-PUB ready words engaged at T=%d (layer %d first)",
                t,
                layer,
            )
            return rk_tc.router_logits(
                hidden_states, w, ctl=pub.row(layer, hidden_states.device)
            )
        if rk_pub:
            _log_once(
                ("rkpub-nolayer",),
                "RK-PUB: router has no _m9_layer tag (MoE init hook missed); plain RK-TC",
            )
        return rk_tc.router_logits(hidden_states, w)
    _log_once(
        ("rktc-skip", t),
        "RK-TC not covered at T=%d (dtype %s stride %s); stock router",
        t,
        hidden_states.dtype,
        tuple(hidden_states.stride()),
    )
    return original(self, hidden_states, *args, **kwargs)


# ------------------------------------------------------------------------------------------------ RSIDE
def _is_fp4_layer(layer):
    ex = getattr(layer, "experts", None)
    return ex is not None and type(ex).__name__ == "MuseSpark1xFp4Experts"


def _forward_experts_around(original, self, *args, **kwargs):
    prev = _S.layer
    _S.layer = self
    try:
        return original(self, *args, **kwargs)
    finally:
        _S.layer = prev
        _S.pending = None


def _route_jit_around(original, self, *args, **kwargs):
    res = original(self, *args, **kwargs)
    want_packed = kwargs.get("want_packed", args[4] if len(args) > 4 else False)
    layer = _S.layer
    if (
        not _rside_on()
        or not want_packed
        or layer is None
        or not isinstance(res, tuple)
        or len(res) != 3
    ):
        return res
    packed = res[2]
    if packed is None:
        return res
    if _rwp_live():
        return res  # RWP places these ids after forward_jit returns; populate runs after rwp.place_ instead
    md = _S.meta.get((id(layer), packed.shape[0], False))
    if md is not None:
        from flashinfer.fused_moe.core import populate_trtllm_moe_routing_metadata_

        populate_trtllm_moe_routing_metadata_(
            md, packed
        )  # current stream = the MoE side stream
        _S.pending = (packed, md)
    return res


def _choose_one_around(orig, self, custom_op, *args, **kwargs):
    """AROUND flashinfer.autotuner.AutoTuner.choose_one: records the FP4 MoE tactic the tuner picked (RSIDE slot tile)."""
    r = orig(self, custom_op, *args, **kwargs)
    if custom_op == "flashinfer::trtllm_fp4_block_scale_moe":
        try:
            tac = r[1]
            _S.last_tactic = -1 if isinstance(tac, int) else [int(v) for v in tac]
        except Exception:  # noqa: BLE001
            _S.last_tactic = None
    return r


def _alloc_meta(layer, kw, topk, rw):
    import torch
    from flashinfer.fused_moe.core import (
        trtllm_moe_allocate_routing_metadata_multi_tile,
    )
    from flashinfer.tllm_enums import RoutingInputMode
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        _trtllm_moe_default_tile_n,
    )

    t = topk.shape[0]
    top_k = int(kw["top_k"])
    nloc = int(kw["local_num_experts"])
    tac = _S.last_tactic
    if tac is None:
        return
    tile = tac[0] if tac != -1 else _trtllm_moe_default_tile_n(t, top_k, nloc)
    if topk.dtype != torch.int32 or topk.dim() != 2:
        return
    # One slot per (T, tile, routing shape), shared by every layer: a layer's populate runs on the side stream after
    # main reached that layer's router fork, i.e. after the previous layer's expert body consumed the slot (one slot
    # is ~50 MiB, so per-layer slots would take ~3 GB per batch size).
    key = (
        t,
        int(tile),
        int(kw["num_experts"]),
        top_k,
        int(kw["local_expert_offset"]),
        nloc,
    )
    md = _S.pool.get(key)
    if md is None:
        md = trtllm_moe_allocate_routing_metadata_multi_tile(
            topk,
            num_experts=int(kw["num_experts"]),
            top_k=top_k,
            local_expert_offset=int(kw["local_expert_offset"]),
            num_local_experts=nloc,
            tile_ns=(int(tile),),
            routing_input_mode=RoutingInputMode.PackedPrecomputed,
        )
        _S.pool[key] = md
        _log_once(
            ("meta", t, rw),
            "RSIDE slot T=%d tile %d (tactic %s) offset %s nloc %d rwp %d (shared by all layers)",
            t,
            tile,
            tac,
            kw["local_expert_offset"],
            nloc,
            int(rw),
        )
    _S.meta[(id(layer), t, rw)] = md
    _S.n_meta += 1


def _moe_around(orig, *args, **kw):
    """AROUND flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe: the RSIDE metadata path (see module doc)."""
    import torch

    if not _rside_on():
        _S.pending = None
        return orig(*args, **kw)
    p = _S.pending
    topk = kw.get("topk_ids", args[0] if args else None)
    same = (
        p is not None
        and isinstance(topk, torch.Tensor)
        and (
            topk is p[0]
            or (topk.data_ptr() == p[0].data_ptr() and topk.shape == p[0].shape)
        )
    )
    if (
        same
        and not args
        and kw.get("routing_metadata") is None
        and kw.get("workspace_buffer") is None
        and kw.get("gemm1_lora_delta") is None
    ):
        _S.pending = None
        kw2 = dict(kw, routing_metadata=p[1].slots[0])
        _log_once(
            ("use", topk.shape[0], int(kw.get("local_num_experts", 0))),
            "RSIDE metadata path engaged at T=%d (offset %s nloc %s%s)",
            topk.shape[0],
            kw.get("local_expert_offset"),
            kw.get("local_num_experts"),
            ", after rwp.place_" if _rwp_live() else "",
        )
        return orig(**kw2)
    _S.last_tactic = None
    out = orig(*args, **kw)
    layer = _S.layer
    rw = _rwp_live()
    if (
        not args
        and layer is not None
        and _is_fp4_layer(layer)
        and isinstance(topk, torch.Tensor)
        and topk.shape[0] <= _S.rside_max
        and not _capturing()
        and (id(layer), topk.shape[0], rw) not in _S.meta
    ):
        try:
            _alloc_meta(layer, kw, topk, rw)
        except Exception as ex:  # noqa: BLE001
            _log_once(
                ("allocfail", topk.shape[0]),
                "RSIDE slot allocation failed at T=%d (%r); stock path kept",
                topk.shape[0],
                ex,
            )
    return out


# FlashInfer targets of the RSIDE wrappers, registered at register(). A megakernel component that rebinds
# ``trtllm_fp4_block_scale_routed_moe`` at plugin load (sp_fp4_dispatch) ends up inside m9's wrapper.
_MOE_TARGET = "flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe"
_CHOOSE_ONE_TARGET = "flashinfer.autotuner.AutoTuner.choose_one"


def _register_rside(HookRegistry, HookType):
    if _S.rside_hooked:
        return
    HookRegistry.register(_MOE_TARGET, _moe_around, HookType.AROUND)
    HookRegistry.register(_CHOOSE_ONE_TARGET, _choose_one_around, HookType.AROUND)
    _S.rside_hooked = True


def _moe_init_after(result, self, *args, **kwargs):
    """RK-PUB: tag the router with its MoE layer and allocate the control block eagerly, outside any graph capture."""
    gate, layer = getattr(self, "gate", None), getattr(self, "layer_idx", None)
    if gate is not None and layer is not None:
        from . import pub

        gate._m9_layer = int(layer)
        pub.ctl()
    return None


def _model_forward_around(original, self, *args, **kwargs):
    """RK-PUB: bump the forward's step word before the forward."""
    import torch

    if torch.cuda.is_available():
        from . import pub

        pub.bump()
    return original(self, *args, **kwargs)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    on = []
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xRouter.forward",
        _router_forward_around,
        HookType.AROUND,
    )
    on.append(f"rk-tc[{RK_MIN_ROWS}..{_S.rk_max}]")
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xMoE._forward_experts",
        _forward_experts_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.moe.muse_spark_routing.FusedMuseSparkRouting.forward_jit",
        _route_jit_around,
        HookType.AROUND,
    )
    on.append(f"rside[<= {_S.rside_max}]")
    _register_rside(HookRegistry, HookType)
    if _on("M9_RK_PUB"):
        HookRegistry.register(
            "sglang.srt.models.muse_spark.MuseSpark1xMoE.__init__",
            _moe_init_after,
            HookType.AFTER,
        )
        HookRegistry.register(
            "sglang.srt.models.muse_spark.MuseSpark1xModel.forward",
            _model_forward_around,
            HookType.AROUND,
        )
        on.append("rk-pub (ready words, pub.py)")
    logger.warning("m9 plugin v7 loaded: %s", on)
