"""MEGA-9 SGLang general plugin (SGLang 1119 / 6b374a55): TP8 decode MoE side-chain levers. Every switch defaults off.

At TP8 decode the router runs on the MoE side stream (cuBLAS TF32 split-K GEMM + splitKreduce + route_warp, ~13 us at
B4) and trtllm-gen's routingIndices runs on the main stream after the join, so FC1 starts ~6.5 us after the main
chain (pre_expert GEMM + all-gather + FP4 quant) is ready (MEGA-9 bkS1 profile, B1-B8 at 311k context).

  M9_RK=tc         Router logits for M9_RK_MIN..M9_RK_MAX tokens (default 2..64) from rk_tc.router_logits: TF32 tcgen05 split-K
                   in one launch (the served cuBLAS TF32 class, Q2 accumulation order), 3.3-6.0 us cold vs cuBLAS 7.6-8.8 us
                   (T 8-64). v8: M9_RK_MAX (read per call) up to 256 = TP8 verify B9-B32: 5.8 / 6.1 / 7.4 / 7.7 us vs
                   cuBLAS TF32 9.1 / 9.3 / 9.6 / 11.0 at T 96 / 128 / 192 / 256 (bench_rk 12-03 20:00).
  M9_RK=1          Router logits for M9_RK_MIN..M9_RK_MAX tokens (default 2..64) from rk.router_logits: FP32 math in
                   one launch (cluster split-K over DSMEM, fixed order). Replaces MuseSpark1xRouter.forward's
                   F.linear (TF32 + splitK reduce). Numerics Q8 (FP32 vs TF32), deterministic.
  M9_RSIDE=1       Build the trtllm-gen routing metadata on the side stream right after route_warp (FlashInfer
                   populate_trtllm_moe_routing_metadata_, one kernel) and launch the FP4 expert body from it
                   (trtllm_fp4_block_scale_routed_moe(routing_metadata=...)), so routingIndices leaves the main stream.
                   The slot's tile is the autotuner's tile for that token count (recorded on the first eager call per
                   layer and T, which runs stock); later calls (the second warmup and the CUDA-graph capture) use it.
    M9_RSIDE_MAX   token cap (default 64)
    M9_RSIDE_CHECK=1  on eager calls that take the metadata path, also run the stock call and compare the FC2 rows
                   (through each path's own permutation) and expert weights bitwise; logs the result.
  M9_DYN=1         Register every hook and read M9_RK / M9_RSIDE at call time (both may start off), so msfp_dev
                   ``knobs --env M9_RK=tc --env M9_RSIDE=1 --graphs decode`` (env + decode/verify recapture) flips a
                   live server for same-server A/Bs (tog_m9.py). Captured graphs keep the mode they were captured with.
  RSIDE under RWP (MEGA-10 rel/v5, lever a0): on a verify_mk server with MUSE_VR_RWP=1, RWP's _Placed wrapper rewrites
                   the packed ids in place (rwp.place_, side stream) AFTER forward_jit returns, into this rank's window
                   id space (expert call offset 0, 64 local experts). On a forward RWP serves (rwp.STATE.on), RSIDE now
                   skips the populate inside forward_jit and populates right after place_ (a wrapper on the module
                   global rwp.place_, which _Placed looks up per call), from a slot keyed (layer, T, rwp) and sized
                   by the window call's own kw (offset 0, nloc 64). Forwards RWP does not serve (B1 megakernel,
                   prefill / extend) keep the stock RSIDE slots. M9_RSIDE_RWP=0 restores the v4 refusal.
  M9_SIDE_SPIN=<cycles>  (dev pricing only, never served) under RWP: torch.cuda._sleep(cycles) on the side stream
                   right after place_ (+ populate): prices how much of each side-chain microsecond reaches the step
                   (lever a2's ceiling). Read at call time.
  M9_A2=1          (MEGA-10 rel/m9v7, lever a2-P; needs M9_RSIDE=1 under RWP) replace rwp.place_ + populate with ONE
                   CuTe DSL launch (pp.place_populate: one CTA, PDL). Q1: integer index work only, same window ids,
                   census, tile maps and BF16 weights; the within-expert slot order is atomic as in the stock kernel.
                   Lab (d002-T04, test_pp.py): 768 cases bitwise, graph == eager; T16/32/64 4.6/5.6/6.0 us -> 2.2/2.7/2.6
                   us. Falls back to place_ + populate when pp.supported() says no (T > 64, other tile layouts).
                   Read at call time (mab twins). M9_A2_PRE=1 JIT-compiles the kernel on eager calls without engaging
                   it, so a mab B arm with M9_A2=1 never compiles inside graph capture.
  M9_RK_PUB=1      (MEGA-11 v8, needs M9_RK=tc) RK-TC also publishes per-layer ready words for an early-starting
                   expert kernel (DMOE-5 E1-R): pub.py (control block, consumer protocol, engaged()). Logits bitwise
                   the plain RK-TC call's; adds a step bump (one torch kernel) at MuseSpark1xModel.forward's start and,
                   per router owner CTA, one named barrier + fence.acq_rel.gpu + its tile's relaxed ready stores (v8c:
                   +0.28..+0.54 us/call, T 8-256, test_pub 12-03 20:10). T 2..M9_RK_MAX (<= 256). Read at call time
                   (registering its hooks needs M9_RK_PUB=1 or M9_DYN=1 at start); captured graphs keep their mode.
Numerics: RSIDE is Q1 by construction (same tile and config, the routing kernel only builds index maps); CHECK verifies.
RK-PUB is Q1 (no value changes).
"""
from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger("m9_plugin")


def _on(name: str) -> bool:
    return os.environ.get(name, "0") not in ("", "0")


class _State:
    def __init__(self):
        self.layer = None
        self.last_tactic = None
        self.meta = {}  # (id(layer), T) -> TrtllmMoERoutingMetadata (one slot)
        self.pool = {}  # (T, tile, E, top_k, offset, nloc) -> shared slot
        self.pending = None  # (packed topk tensor, metadata)
        self.rk_min = int(os.environ.get("M9_RK_MIN", "2"))  # T=1 stays on the exact FP32 cuBLAS GEMV
        self.rk_max = int(os.environ.get("M9_RK_MAX", "64"))
        self.rside_max = int(os.environ.get("M9_RSIDE_MAX", "64"))
        self.check = _on("M9_RSIDE_CHECK")
        self.logged = set()
        self.n_meta = 0
        self.n_check_ok = 0
        self.n_check_bad = 0
        self.gen, self.last_m = 0, None  # mode generation (M9_DYN toggles): engage lines log once per T per generation
        self.rwp = None  # the verify_mk rwp module once found (lever a0)
        self.rwp_looked = False
        self.n_rwp_pop = 0
        self.rside_hooked = False  # the FlashInfer RSIDE hooks are registered (HookRegistry)


_S = _State()


def _rk_mode():
    v = os.environ.get("M9_RK", "0")
    return None if v in ("", "0") else ("tc" if v == "tc" else "fp32")


def _rside_on():
    if not _on("M9_RSIDE"):
        return False
    if os.environ.get("MUSE_VR_RWP", "").strip() == "1":
        if os.environ.get("M9_RSIDE_RWP", "1").strip() == "0":
            # v4 behaviour: refuse (RWP rewrites the packed ids after forward_jit)
            _log_once("rside-rwp", "RSIDE refused: MUSE_VR_RWP=1 and M9_RSIDE_RWP=0; stock path")
            return False
        if _rwp_mod() is None:
            if _S.rwp_looked:
                _log_once("rside-rwp-missing", "RSIDE refused: MUSE_VR_RWP=1 but no verify_mk rwp module is loaded")
            return False
    return True


def _rwp_mod():
    """The verify_mk rwp module (sgl-nvidia-mega tree m45r+), found once in sys.modules; place_ gets wrapped (a0)."""
    if _S.rwp is not None or _S.rwp_looked:
        return _S.rwp
    for name, mod in list(sys.modules.items()):
        if name.endswith(".verify_mk.rwp") and hasattr(mod, "STATE") and callable(getattr(mod, "place_", None)):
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
    return bool(m is not None and getattr(m.STATE, "installed", False) and getattr(m.STATE, "on", False))


def _install_place_wrap(mod):
    if getattr(mod.place_, "_m9_wrapped", False):
        return
    orig = mod.place_

    def place_(packed, rank, mode, census, with_census):
        layer = _S.layer
        md = _S.meta.get((id(layer), packed.shape[0], True)) if layer is not None and _rside_on() else None
        if md is not None and (_on("M9_A2") or _on("M9_A2_PRE")) and not _capturing():
            from . import pp

            if pp.supported(md, packed.numel()):  # JIT outside graph capture (mab twins capture B after A's warmup)
                pp.precompile(md, packed.numel(), with_census)
        if md is not None and _on("M9_A2") and packed.is_contiguous():
            from . import pp

            if pp.supported(md, packed.numel()):  # lever a2-P: place_ + populate in one CuTe DSL launch (Q1)
                pp.place_populate(packed, rank, mode, census, with_census, md)
                _S.pending = (packed, md)
                _S.n_rwp_pop += 1
                _log_once(("a2p", packed.shape[0], _gen()), "a2-P fused place_+populate engaged at T=%d (after route_warp)",
                          packed.shape[0])
                return packed
        out = orig(packed, rank, mode, census, with_census)
        if layer is not None and _rside_on():
            if md is not None:
                from flashinfer.fused_moe.core import populate_trtllm_moe_routing_metadata_

                populate_trtllm_moe_routing_metadata_(md, packed)  # current stream = the MoE side stream, after place_
                _S.pending = (packed, md)
                _S.n_rwp_pop += 1
        spin = int(os.environ.get("M9_SIDE_SPIN", "0") or 0)
        if spin > 0:  # dev pricing knob: extra device time at the END of the RWP side chain (d step / d side us)
            import torch

            torch.cuda._sleep(spin)
        return out

    place_._m9_wrapped = True
    mod.place_ = place_
    logger.warning("m9: RSIDE-after-RWP wrapper installed on %s.place_ (lever a0)", mod.__name__)


def _gen():
    m = (os.environ.get("M9_RK", "0"), os.environ.get("M9_RSIDE", "0"), os.environ.get("M9_A2", "0"),
         os.environ.get("M9_RK_PUB", "0"))
    if m != _S.last_m:
        _S.last_m = m
        _S.gen += 1
    return _S.gen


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
    mode = _rk_mode()
    # v8: M9_RK_MAX read per call (64 default; up to 256 with RK-TC), so same-server twins can A/B the T 65-256 rows
    rk_max = int(os.environ.get("M9_RK_MAX", "") or _S.rk_max)
    if mode is None or args or kwargs or not (_S.rk_min <= t <= rk_max):
        return original(self, hidden_states, *args, **kwargs)
    if mode == "tc":
        from . import rk_tc

        if rk_tc.covered(hidden_states, w):
            _log_once(("rktc", t, _gen()), "RK-TC (TF32 tcgen05 split-K) router logits engaged at T=%d (tactic %s)", t,
                      rk_tc.tactic_for(t))
            layer = getattr(self, "_m9_layer", None)
            if _on("M9_RK_PUB") and layer is not None:
                from . import pub

                pub.LAST[layer] = t
                _log_once(("rkpub", t, _gen()), "RK-PUB ready words engaged at T=%d (layer %d first)", t, layer)
                return rk_tc.router_logits(hidden_states, w, ctl=pub.row(layer, hidden_states.device))
            if _on("M9_RK_PUB"):
                _log_once(("rkpub-nolayer",), "RK-PUB: router has no _m9_layer tag (MoE init hook missed); plain RK-TC")
            return rk_tc.router_logits(hidden_states, w)
        _log_once(("rktc-skip", t), "RK-TC not covered at T=%d (dtype %s stride %s); stock router", t,
                  hidden_states.dtype, tuple(hidden_states.stride()))
        return original(self, hidden_states, *args, **kwargs)
    from . import rk

    if rk.covered(hidden_states, w):
        _log_once(("rk", t), "RK router logits engaged at T=%d (plan %s)", t, rk.plan(t))
        return rk.router_logits(hidden_states, w)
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
    if not _rside_on() or not want_packed or layer is None or not isinstance(res, tuple) or len(res) != 3:
        return res
    packed = res[2]
    if packed is None:
        return res
    if _rwp_live():
        return res  # a0: RWP places these ids after forward_jit returns; populate runs after rwp.place_ instead
    md = _S.meta.get((id(layer), packed.shape[0], False))
    if md is not None:
        from flashinfer.fused_moe.core import populate_trtllm_moe_routing_metadata_

        populate_trtllm_moe_routing_metadata_(md, packed)  # current stream = the MoE side stream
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
    from flashinfer.fused_moe.core import trtllm_moe_allocate_routing_metadata_multi_tile
    from flashinfer.tllm_enums import RoutingInputMode

    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import _trtllm_moe_default_tile_n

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
    key = (t, int(tile), int(kw["num_experts"]), top_k, int(kw["local_expert_offset"]), nloc)
    md = _S.pool.get(key)
    if md is None:
        md = trtllm_moe_allocate_routing_metadata_multi_tile(
            topk, num_experts=int(kw["num_experts"]), top_k=top_k,
            local_expert_offset=int(kw["local_expert_offset"]), num_local_experts=nloc,
            tile_ns=(int(tile),), routing_input_mode=RoutingInputMode.PackedPrecomputed)
        _S.pool[key] = md
        _log_once(("meta", t, rw), "RSIDE slot T=%d tile %d (tactic %s) offset %s nloc %d rwp %d (shared by all layers)",
                  t, tile, tac, kw["local_expert_offset"], nloc, int(rw))
    _S.meta[(id(layer), t, rw)] = md
    _S.n_meta += 1


def _check(orig, kw, kw2):
    import torch

    a = orig(**kw)
    a = [x.clone() if isinstance(x, torch.Tensor) else x for x in a]
    b = orig(**kw2)
    ok = True
    try:
        g_a, w_a, p_a = a[0], a[1], a[2]
        g_b, w_b, p_b = b[0], b[1], b[2]
        ok = torch.equal(w_a, w_b)
        pa, pb = p_a.flatten().long(), p_b.flatten().long()
        valid = pa >= 0
        ok = ok and torch.equal(valid, pb >= 0)
        if bool(valid.any()):
            ok = ok and torch.equal(g_a[pa[valid]], g_b[pb[valid]])
    except Exception as ex:  # noqa: BLE001
        logger.warning("m9: RSIDE check could not compare: %r", ex)
        ok = False
    if ok:
        _S.n_check_ok += 1
    else:
        _S.n_check_bad += 1
    if _S.n_check_bad == 1 and not ok or (_S.n_check_ok + _S.n_check_bad) % 50 == 1:
        logger.warning("m9: RSIDE check ok %d bad %d (T=%d)", _S.n_check_ok, _S.n_check_bad, kw["topk_ids"].shape[0])
    return b


def _moe_around(orig, *args, **kw):
    """AROUND flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe: the RSIDE metadata path (see module doc)."""
    import torch

    if not _rside_on():
        _S.pending = None
        return orig(*args, **kw)
    p = _S.pending
    topk = kw.get("topk_ids", args[0] if args else None)
    same = p is not None and isinstance(topk, torch.Tensor) and (
        topk is p[0] or (topk.data_ptr() == p[0].data_ptr() and topk.shape == p[0].shape))
    if (same and not args and kw.get("routing_metadata") is None
            and kw.get("workspace_buffer") is None and kw.get("gemm1_lora_delta") is None):
        _S.pending = None
        kw2 = dict(kw, routing_metadata=p[1].slots[0])
        _log_once(("use", topk.shape[0], _gen(), int(kw.get("local_num_experts", 0))),
                  "RSIDE metadata path engaged at T=%d (offset %s nloc %s%s)", topk.shape[0],
                  kw.get("local_expert_offset"), kw.get("local_num_experts"),
                  ", after rwp.place_" if _rwp_live() else "")
        if _S.check and not _capturing() and kw.get("do_finalize") is False:
            return _check(orig, kw, kw2)
        return orig(**kw2)
    _S.last_tactic = None
    out = orig(*args, **kw)
    layer = _S.layer
    rw = _rwp_live()
    if (not args and layer is not None and _is_fp4_layer(layer) and isinstance(topk, torch.Tensor)
            and topk.shape[0] <= _S.rside_max and not _capturing()
            and (id(layer), topk.shape[0], rw) not in _S.meta):
        try:
            _alloc_meta(layer, kw, topk, rw)
        except Exception as ex:  # noqa: BLE001
            _log_once(("allocfail", topk.shape[0]), "RSIDE slot allocation failed at T=%d (%r); stock path kept",
                      topk.shape[0], ex)
    return out


# FlashInfer targets of the RSIDE wrappers. They were patched directly at the first MuseSpark1xMoE.__init__ (behind
# the module flag ``fm._m9_wrapped``); they are registered through HookRegistry at register() now, under the same
# condition (M9_RSIDE or M9_DYN, which a process does not change between plugin load and model construction).
# Wrapper order on the shared ``trtllm_fp4_block_scale_routed_moe`` target is unchanged: a megakernel component that
# rebinds it at plugin load (sp_fp4_dispatch) still ends up inside m9's wrapper, as when m9 patched at model build.
_MOE_TARGET = "flashinfer.fused_moe.trtllm_fp4_block_scale_routed_moe"
_CHOOSE_ONE_TARGET = "flashinfer.autotuner.AutoTuner.choose_one"


def _register_rside(HookRegistry, HookType):
    if _S.rside_hooked:  # plugin state (was the flag fm._m9_wrapped on the FlashInfer module)
        return
    HookRegistry.register(_MOE_TARGET, _moe_around, HookType.AROUND)
    HookRegistry.register(_CHOOSE_ONE_TARGET, _choose_one_around, HookType.AROUND)
    _S.rside_hooked = True


def _moe_init_after(result, self, *args, **kwargs):
    if _on("M9_RK_PUB") or _on("M9_DYN"):
        gate, layer = getattr(self, "gate", None), getattr(self, "layer_idx", None)
        if gate is not None and layer is not None:
            from . import pub

            gate._m9_layer = int(layer)
            pub.ctl()  # allocate eagerly, outside any graph capture
    return None


def _model_forward_around(original, self, *args, **kwargs):
    if _on("M9_RK_PUB"):
        import torch

        if torch.cuda.is_available():
            from . import pub

            pub.bump()
    return original(self, *args, **kwargs)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    on = []
    dyn = _on("M9_DYN")
    if dyn:
        on.append("dyn (M9_RK / M9_RSIDE read at call time; now %s / %s)" % (_rk_mode(), _rside_on()))
    if _on("M9_RK") or dyn:
        HookRegistry.register("sglang.srt.models.muse_spark.MuseSpark1xRouter.forward", _router_forward_around,
                              HookType.AROUND)
        on.append(f"rk-{_rk_mode()}[{_S.rk_min}..{_S.rk_max}] (v8: M9_RK_MAX per call, RK-TC to 256)")
    pub_on = _on("M9_RK_PUB") or dyn
    if _on("M9_RSIDE") or dyn:
        HookRegistry.register("sglang.srt.models.muse_spark.MuseSpark1xMoE._forward_experts",
                              _forward_experts_around, HookType.AROUND)
        HookRegistry.register("sglang.kernels.ops.moe.muse_spark_routing.FusedMuseSparkRouting.forward_jit",
                              _route_jit_around, HookType.AROUND)
        on.append(f"rside[<= {_S.rside_max}{', check' if _S.check else ''}]")
    if _on("M9_RSIDE") or dyn:
        _register_rside(HookRegistry, HookType)
    if pub_on:
        HookRegistry.register("sglang.srt.models.muse_spark.MuseSpark1xMoE.__init__", _moe_init_after,
                              HookType.AFTER)
    if pub_on:
        HookRegistry.register("sglang.srt.models.muse_spark.MuseSpark1xModel.forward", _model_forward_around,
                              HookType.AROUND)
        on.append("v8 rk-pub (ready words, pub.py)")
    logger.warning("m9 plugin v7 loaded: %s", on or "nothing")
