# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""m9: TP8 decode / verify MoE side-chain levers (router logits, routing metadata, RWP placement).

At TP8 decode the router runs on the MoE side stream (cuBLAS TF32 split-K GEMM + splitKreduce + route_warp) and
trtllm-gen's routingIndices runs on the main stream after the join, so FC1 starts well after the main chain
(pre_expert GEMM + all-gather + FP4 quant) is ready. This plugin:

* RK-TC: router logits for RK_MIN_ROWS..RK_MAX tokens from rk_tc.router_logits: TF32 tcgen05 split-K in one launch
  (the served cuBLAS TF32 class; summation order differs, deterministic). Replaces MuseSpark1xRouter.forward's F.linear.
  Up to 256 tokens (rk_tc.MAX_T) here, beyond it with fxt1's lean32 router.
* RSIDE: builds the trtllm-gen routing metadata on the side stream right after the routing (``MuseSpark1xMoE.route``; FlashInfer
  populate_trtllm_moe_routing_metadata_, one kernel) and launches the FP4 expert body from it
  (trtllm_fp4_block_scale_routed_moe(routing_metadata=...)), so routingIndices leaves the main stream. The slot's tile
  is the autotuner's tile for that token count (recorded on the first eager call per layer and T, which runs stock);
  later calls (the second warmup and the CUDA-graph capture) use it. The token cap: ``RSIDE_MAX``.
* RSIDE under RWP: where RWP runs (``rwp.enabled()``: the ``rwp`` slot), RWP's
  _Placed wrapper rewrites the packed ids in place
  (rwp.place_, side stream) AFTER the routing returns, into this rank's window id space (expert call offset 0, 64 local
  experts). On a forward RWP serves (rwp.STATE.on), RSIDE skips the populate after the routing and populates right
  after place_ (a wrapper on the module global rwp.place_, which _Placed looks up per call), from a slot keyed
  (layer, T, rwp) and sized by the window call's own kw (offset 0, nloc 64). The MoE layer in flight is the one whose
  ``MuseSpark1xMoE.forward`` is running (``_S.layer``). Forwards RWP does not serve (B1
  megakernel, prefill / extend) keep the stock RSIDE slots.
* a2-P (where RWP runs without skew2, whose pp2 fold is the outer placement wrapper):
  under RWP, replace rwp.place_ + populate with ONE CuTe DSL launch (pp.place_populate: one CTA, PDL):
  integer index work only, same window ids, census, tile maps and BF16 weights; the within-expert slot order is atomic
  as in the stock kernel. Falls back to place_ + populate when pp.supported() says no (T > 64, other tile layouts).
  The kernel is JIT-compiled on eager calls, never inside graph capture.
* RK-PUB (where the dmoe6 slot runs, the only reader of the words): RK-TC also
  publishes per-layer ready words for an early-starting expert kernel (dmoe6 E1-R): pub.py
  (control block, consumer protocol, engaged()). Logits bitwise the plain RK-TC call's; adds a step bump (one torch
  kernel) at MuseSpark1xModel.forward's start and, per router owner CTA, one named barrier + fence.acq_rel.gpu + its
  tile's relaxed ready stores.
Numerics: RSIDE and a2-P are bitwise identical to the stock step (same tile and config, the routing kernels only build
index maps); RK-PUB changes no value.

Slot ``m9``: every hook passes through unless ``msfp.slot_on("m9")`` (the flag's decision). skew2 imports this module
(``_S``, ``_rside_on``, ``_rwp_mod``, ``meta_allocator`` / ``set_meta_allocator``); fxt1 imports ``rk_tc`` and
``_rk_pub``, dmoe6 ``pub``.
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/layers/moe/moe_runner/flashinfer_trtllm.py": ("_trtllm_moe_default_tile_n",),
    "srt/models/muse_spark.py": (
        "MuseSpark1xModel",
        "MuseSpark1xMoE",
        "MuseSpark1xRouter",
        "forward",
        "layer_idx",
        "route",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("m9_plugin")

RK_MIN_ROWS = 2  # T=1 stays on the exact FP32 cuBLAS GEMV
# The router / RSIDE token caps, the largest verify step of the served decode (64 B x 8 rows; fxt1's
# lean32 router takes T 264-512). A cap above a server's widest step changes nothing (both only gate calls by T).
RK_MAX = 512
RSIDE_MAX = 512
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("m9")


def _rk_pub() -> bool:
    """RK-PUB ready words: their reader is dmoe6's expert kernel."""
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("dmoe6")


def _a2() -> bool:
    """a2-P: place_ + populate fused; skew2's pp2 fold, when it runs, wraps place_ outside this one."""
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("rwp") and not msfp.slot_on("skew2")


def _rwp_on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103.verify_mk import rwp

    return rwp.enabled()


class _State:
    def __init__(self):
        self.layer = None
        self.last_tactic = None
        self.meta = {}  # (id(layer), T) -> TrtllmMoERoutingMetadata (one slot)
        self.pool = {}  # (T, tile, E, top_k, offset, nloc) -> shared slot
        self.pending = None  # (packed topk tensor, metadata)
        self.logged = set()
        self.n_meta = 0
        self.rwp = None  # the rwp module once its place_ is wrapped
        self.rwp_looked = (
            False  # kept for skew2 (it resets both before it asks for the module)
        )
        self.n_rwp_pop = 0
        self.rside_hooked = (
            False  # the FlashInfer RSIDE hooks are registered (HookRegistry)
        )
        self.alloc_meta = None  # set_meta_allocator's allocator, else _alloc_meta


_S = _State()


def _rside_on():
    if _rwp_on():
        _rwp_mod()  # wrap rwp.place_ (RSIDE-after-RWP) before the first placement
    return True


def _rwp_mod():
    """The rwp module (sm103/verify_mk/rwp.py), its place_ wrapped on the first call."""
    if _S.rwp is None:
        from sgl_nvidia_mega.muse_spark.sm103.verify_mk import rwp

        _install_place_wrap(rwp)
        _S.rwp, _S.rwp_looked = rwp, True
    return _S.rwp


def _rwp_live():
    """RWP serves this forward (its builder armed it on layer 0): the expert call runs the window ids."""
    m = _rwp_mod() if _rwp_on() else None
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
        a2 = _a2()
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
    if not _on():
        return original(self, hidden_states, *args, **kwargs)
    w = self.weight
    t = hidden_states.shape[0] if hidden_states.dim() == 2 else -1
    if args or kwargs or not (RK_MIN_ROWS <= t <= RK_MAX):
        return original(self, hidden_states, *args, **kwargs)
    from . import rk_tc

    if rk_tc.covered(hidden_states, w):
        _log_once(
            ("rktc", t),
            "RK-TC (TF32 tcgen05 split-K) router logits engaged at T=%d (tactic %s)",
            t,
            rk_tc.tactic_for(t),
        )
        layer = self.layer_idx
        rk_pub = _rk_pub()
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
                "RK-PUB: router has no layer_idx; plain RK-TC",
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


def _moe_forward_around(original, self, *args, **kwargs):
    """AROUND ``MuseSpark1xMoE.forward``: the MoE layer in flight, for the routing and FlashInfer hooks under it."""
    if not _on():
        return original(self, *args, **kwargs)
    prev = _S.layer
    _S.layer = self
    try:
        return original(self, *args, **kwargs)
    finally:
        _S.layer = prev
        _S.pending = None


def _route_around(original, self, *args, **kwargs):
    """AROUND ``MuseSpark1xMoE.route`` (the MoE side stream): populate the RSIDE slot from the packed ids."""
    res = original(self, *args, **kwargs)
    if not _on() or not _rside_on() or _S.layer is not self:
        return res
    packed = res[3]
    if packed is None:
        return res
    if _rwp_live():
        return res  # RWP places these ids after the routing; populate runs after rwp.place_ instead
    md = _S.meta.get((id(self), packed.shape[0], False))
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
    if _on() and custom_op == "flashinfer::trtllm_fp4_block_scale_moe":
        try:
            tac = r[1]
            _S.last_tactic = -1 if isinstance(tac, int) else [int(v) for v in tac]
        except Exception:  # noqa: BLE001
            _S.last_tactic = None
    return r


def meta_allocator():
    """The RSIDE slot allocator ``fn(layer, kw, topk, rw)`` the expert-call hook runs (``_alloc_meta`` by default)."""
    return _S.alloc_meta or _alloc_meta


def set_meta_allocator(fn) -> None:
    """Replace the RSIDE slot allocator (skew2 pins the RWP slot's tile around ``meta_allocator()``)."""
    _S.alloc_meta = fn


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

    if not _on() or not _rside_on():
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
        and topk.shape[0] <= RSIDE_MAX
        and not _capturing()
        and (id(layer), topk.shape[0], rw) not in _S.meta
    ):
        try:
            meta_allocator()(layer, kw, topk, rw)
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
    """RK-PUB: allocate the control block eagerly, outside any graph capture (its rows are the routers' layer_idx)."""
    if not (_on() and _rk_pub()):
        return None
    from . import pub

    pub.ctl()
    return None


def _model_forward_around(original, self, *args, **kwargs):
    """RK-PUB: bump the forward's step word before the forward."""
    import torch

    if _on() and _rk_pub() and torch.cuda.is_available():
        from . import pub

        pub.bump()
    return original(self, *args, **kwargs)


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    on = []
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xRouter.forward",
        _router_forward_around,
        HookType.AROUND,
    )
    on.append("rk-tc")
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xMoE.forward",
        _moe_forward_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xMoE.route",
        _route_around,
        HookType.AROUND,
    )
    on.append("rside")
    _register_rside(HookRegistry, HookType)
    # RK-PUB's hooks register always and act where RK-PUB runs (decided at the call)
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
    on.append("rk-pub")
    HOOK_REFUSAL = ""
    logger.warning("m9 plugin v7 loaded: %s", on)
