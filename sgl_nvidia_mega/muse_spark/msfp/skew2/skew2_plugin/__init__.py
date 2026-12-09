"""SKEW-2 SGLang general plugin (SGLang 1119 / 6b374a55; the stock fx-T TP8 = EP8 D tree, no verify_mk): MoE rank-skew
lever S1 arm (a'), RWP two-window ring placement with the cost-aware rule, for MoE layers 1-60 of the target-verify
steps, plus the F1 fold (placement + trtllm-gen routing metadata in one CuTe DSL launch, pp2) and the F2 tile pin.

What it does (every switch off unless SKEW2=1; the per-forward switches are read at call time, so mab twins can A/B them):
* AROUND ``install_megakernel`` (model load, after the post-load transforms, before KV sizing; target model only):
  builds per layer 1-60 the window stacks ``[own | r-1]`` of the trtllm-shuffled FP4 experts (gate_up / down weights and
  block scales; P2P over the TP device group: send the own block to r+1, receive r-1's), rebinds SGLang's experts to the
  stack's own window (no copy kept), and the window scalars as verify_mk's ``facades.fill_expert_stacks`` (the input
  scales' maxima over all 256 experts: fc31_alpha = ws13_gate mg, fc31_scale_c = ws13_up mg / md, fc2_alpha = ws2 md,
  activations at 1 / mg). +32 experts x 60 layers (~54 GB / GPU). Checks the received bytes against the senders'
  fingerprints ("skew2: fingerprint ok"). Then ``rwp.install`` (rwp v2 = verify_mk rwp m45r + the cost rule, loaded as
  ``skew2_plugin.verify_mk.rwp`` so m9's RSIDE-after-RWP wrapper finds it), which hooks the routing and expert calls.
* AROUND ``MuseSpark1xModel.forward``: ``rwp.arm`` per forward when ``SKEW2_RWP=1`` (read per call): RWP serves the
  target-verify forwards of ``MUSE_VR_RWP_ROWS`` rows (default here 16,256); ``SKEW2_RWP=0``: stock.
* the placement call (outermost wrapper of ``rwp.place_``): with ``SKEW2_PP2=1`` (per call) and m9's RWP metadata slot
  present, pp2.place_populate (rule ``MUSE_VR_RWP_RULE``: count | cost) replaces place_ + populate (one launch, PDL);
  else m9's wrapper (a2-P at T <= 64 when M9_A2=1, else place_ + populate). ``SKEW2_MODE0=1`` (per call) runs the window
  call with every expert on its owner (mode word 0): the in-server window-call price at the stock placement.
  ``SKEW2_PP2V`` (per call, default 3; v0.2): pp2 kernel version bits (pp2.py header; 0 = the v0.1 kernel).
* F2 (``SKEW2_TILE=stock``, default): m9's RWP slot is allocated at SGLang's default tile for 32 local experts
  (``_trtllm_moe_default_tile_n(T, 8, 32)``, the stock EP8 call's tile with autotune off) instead of 64 local (smaller
  tiles: 8 at T96/128, 16 at T192/256). With routing metadata the expert body runs the slot's tile at the default config.
  ``SKEW2_TILE=m9`` keeps m9's own choice.

Numerics: placement = the same expert math on another rank (Q1 per expert); the window call quantizes the activations at
the global input scale 1 / max over 256 experts and regroups the finalize all-reduce's per-rank partial sums (Q2, as
verify_mk RWP; eplb.md). Placement is a function of the step's own live routing only (no trace statistics, no static
or offline expert placement); the windows are the fixed ring neighbours.
Requires: m9 plugin with M9_RSIDE=1 (and M9_DYN=1 for mab twins), MUSE_VR_RWP=1, flashinfer_trtllm FP4 experts, TP8=EP8.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from types import SimpleNamespace

logger = logging.getLogger("skew2_plugin")

VERSION = "0.2"
LOCAL = 32
RANKS = 8
STACK_PARAMS = (
    ("w3_w1_weight", "gate_up_proj"),
    ("w3_w1_weight_scale", "gate_up_proj_weight_scale"),
    ("w2_weight", "down_proj"),
    ("w2_weight_scale", "down_proj_weight_scale"),
)
TARGET = "sglang.srt.kernel_plugins.nvidia.binding.install_megakernel"
FORWARD = "sglang.srt.models.muse_spark.MuseSpark1xModel.forward"
EXECUTE = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.execute"


def _on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip() == "1"


class _St:
    def __init__(self):
        self.rwp = None
        self.m9 = None
        self.rank = 0
        self.installed = False
        self.mode0 = None
        self.logged = set()
        self.n_pp2 = 0
        self.n_fallback = 0


_S = _St()


def _log_once(key, msg, *a):
    if key in _S.logged:
        return
    _S.logged.add(key)
    logger.warning("skew2: " + msg, *a)


def _capturing() -> bool:
    import torch

    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


# ----------------------------------------------------------------------------------------------- stacks + install
def _facades(layers):
    out = []
    for i, sl in enumerate(layers):
        f = SimpleNamespace(self_attn=SimpleNamespace(layer_idx=i), sgl_layer=sl)
        if 1 <= i <= len(layers) - 2:
            f.feed_forward = SimpleNamespace(
                sgl_experts=sl.mlp.experts,
                experts=SimpleNamespace(fc31_input_scale=None),
                _replicated_experts=None,
            )
        out.append(f)
    return out


def _rebind_megamoe(ex) -> None:
    if not getattr(ex, "_megamoe_weights_built", False):
        return
    from sglang.srt.layers.muse_spark.muse_spark_megamoe import bind_megamoe_shared_weights

    ex._megamoe_weights_built = False
    bind_megamoe_shared_weights(ex, ex._megamoe_mma_type)


def _fp(t):
    """Byte fingerprint of a tensor (int64 [2]): the int32 words' sum and an index-weighted sum over a strided sample."""
    import torch

    v = t.reshape(-1).view(torch.int32)
    sub = v[::4093].to(torch.int64)
    w = torch.arange(1, sub.numel() + 1, device=v.device, dtype=torch.int64)
    return torch.stack([v.sum(dtype=torch.int64), (sub * w).sum()])


def fill_window_stacks(layers, group, rank):
    """The two-window stacks [own | r-1] and window scalars of layers 1-60 (collective over the TP device group)."""
    import torch
    import torch.distributed as dist

    world = dist.get_world_size(group)
    assert world == RANKS and dist.get_rank(group) == rank, (world, dist.get_rank(group), rank)
    nxt = dist.get_global_rank(group, (rank + 1) % RANKS)
    prv = dist.get_global_rank(group, (rank - 1) % RANKS)
    blocks = [rank, (rank - 1) % RANKS]
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    own_fp, recv_fp = [], []
    for f in layers[1:-1]:
        ff, ex = f.feed_forward, f.feed_forward.sgl_experts
        stacks = {}
        for key, name in STACK_PARAMS:
            p = getattr(ex, name)
            assert p.shape[0] == LOCAL and p.is_contiguous(), (name, tuple(p.shape))
            st = torch.empty((2 * LOCAL,) + tuple(p.shape[1:]), dtype=p.dtype, device=p.device)
            st[:LOCAL].copy_(p.data)
            p.data = st[:LOCAL]  # SGLang's experts now live in the stack's own window
            stacks[key] = st
        ops = []
        for key, _ in STACK_PARAMS:
            s = stacks[key].view(torch.uint8)
            ops += [dist.P2POp(dist.isend, s[:LOCAL], nxt, group), dist.P2POp(dist.irecv, s[LOCAL:], prv, group)]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        _rebind_megamoe(ex)
        for key, _ in STACK_PARAMS:
            own_fp.append(_fp(stacks[key][:LOCAL]))
            recv_fp.append(_fp(stacks[key][LOCAL:]))
        ws13 = ex.gate_up_proj_weight_scale_2.float()  # [32, 2]: gate (w1), up (w3)
        ws2 = ex.down_proj_weight_scale_2.float().reshape(LOCAL)
        gathered = torch.empty(RANKS, LOCAL, 3, dtype=torch.float32, device=ws13.device)
        dist.all_gather_into_tensor(gathered, torch.cat([ws13, ws2.view(-1, 1)], dim=1).contiguous(), group=group)
        maxima = torch.stack([ex.gate_up_proj_input_scale.float().max(), ex.down_proj_input_scale.float().max()])
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=group)
        if not bool(torch.isfinite(maxima).all()) or float(maxima.min()) <= 0:
            raise ValueError(f"layer {f.self_attn.layer_idx}: input-scale maxima {maxima.tolist()}")
        mg, md = maxima[0], maxima[1]
        w = gathered[blocks].reshape(2 * LOCAL, 3)  # the window order
        stacks["fc31_alpha"] = (w[:, 0] * mg).contiguous()
        stacks["fc31_scale_c"] = (w[:, 1] * mg / md).contiguous()
        stacks["fc2_alpha"] = (w[:, 2] * md).contiguous()
        ff.experts.fc31_input_scale = (1.0 / mg).reshape(1).contiguous()
        ff._replicated_experts = SimpleNamespace(stacks=stacks)
    # fingerprint: what rank r received from r-1 must equal r-1's own window bytes
    own = torch.stack(own_fp)  # [60 x 4, 2]
    allown = torch.empty((RANKS,) + tuple(own.shape), dtype=own.dtype, device=own.device)
    dist.all_gather_into_tensor(allown, own.contiguous(), group=group)
    ok = bool(torch.equal(torch.stack(recv_fp), allown[(rank - 1) % RANKS]))
    flag = torch.tensor([0 if ok else 1], dtype=torch.int32, device=own.device)
    dist.all_reduce(flag, group=group)
    torch.cuda.synchronize()
    grown = (torch.cuda.memory_allocated() - before) / 2**30
    if int(flag.item()) != 0:
        raise RuntimeError(f"skew2: window stack fingerprint mismatch on {int(flag.item())} rank(s) (this rank ok={ok})")
    return grown


def _load_rwp():
    from .verify_mk import rwp  # registered as skew2_plugin.verify_mk.rwp (m9 scans for *.verify_mk.rwp)

    return rwp


def _pp2v() -> int:
    try:
        v = int(os.environ.get("SKEW2_PP2V", "3").strip())
    except ValueError:
        v = 3
    return v & 7


def _wrap_place(rwp):
    """Outermost wrapper of rwp.place_ (after m9's): pp2 fold and the mode-0 twin."""
    inner = rwp.place_
    if getattr(inner, "_skew2_wrapped", False):
        return
    from . import pp2

    m9 = _S.m9

    def place_(packed, rank, mode, census, with_census):
        if _on("SKEW2_MODE0"):
            mode = _S.mode0
        rule = rwp.rule()
        layer = m9._S.layer if m9 is not None else None
        md = None
        if layer is not None and m9 is not None and m9._rside_on():
            md = m9._S.meta.get((id(layer), packed.shape[0], True))
        if md is not None and _on("SKEW2_PP2") and packed.is_contiguous() and pp2.supported(md, packed.numel()):
            ver = _pp2v()
            if not _capturing():
                pp2.precompile(md, packed.numel(), with_census, rule, ver)
            pp2.place_populate(packed, rank, mode, census, with_census, md, rule=rule, ver=ver)
            m9._S.pending = (packed, md)
            m9._S.n_rwp_pop += 1
            _S.n_pp2 += 1
            if True:
                _log_once(("pp2", packed.shape[0], rule, int(_on("SKEW2_MODE0")), ver),
                          "engaged: RWP rule %s pp2 fold at T=%d rank %d tile %d mode0 %d pp2v %d (v%s)",
                          "cost" if rule else "count", packed.shape[0], _S.rank, int(md.slots[0].tile_n),
                          int(_on("SKEW2_MODE0")), ver, VERSION)
            return packed
        _S.n_fallback += 1
        _log_once(("unfused", packed.shape[0], rule, md is not None),
                  "engaged: RWP rule %s unfused place_ at T=%d rank %d (metadata slot %s, SKEW2_PP2 %s) (v%s)",
                  "cost" if rule else "count", packed.shape[0], _S.rank, md is not None,
                  os.environ.get("SKEW2_PP2", "0"), VERSION)
        return inner(packed, rank, mode, census, with_census)

    place_._skew2_wrapped = True
    place_._m9_wrapped = True  # m9 must not re-wrap on top
    rwp.place_ = place_


def _pin_tile(m9):
    """F2: m9's RWP metadata slot at the stock 32-local default tile (autotune off: the tactic is -1)."""
    orig = m9._alloc_meta
    if getattr(orig, "_skew2_pin", False):
        return

    def _alloc_meta(layer, kw, topk, rw):
        mode = os.environ.get("SKEW2_TILE", "stock").strip()
        tac = m9._S.last_tactic
        if rw and mode == "stock" and tac == -1:
            t = int(topk.shape[0])
            tile = _S.rwp.default_tile(t, int(kw["top_k"]), LOCAL)
            m9._S.last_tactic = [tile, -1]
            try:
                orig(layer, kw, topk, rw)
            finally:
                m9._S.last_tactic = tac
            _log_once(("tile", t), "F2 tile pin: RWP slot T=%d tile %d (stock 32-local default; 64-local default %d)",
                      t, tile, _S.rwp.default_tile(t, int(kw["top_k"]), 2 * LOCAL))
            return
        return orig(layer, kw, topk, rw)

    _alloc_meta._skew2_pin = True
    m9._alloc_meta = _alloc_meta


def install(model) -> None:
    import torch
    from sglang.srt.distributed.parallel_state import get_tp_group

    group = get_tp_group()
    rank = int(group.rank_in_group)
    _S.rank = rank
    t0 = time.time()
    m9 = sys.modules.get("m9_plugin")
    reasons = []
    if m9 is None:
        reasons.append("m9 plugin not loaded")
    if os.environ.get("MUSE_VR_RWP", "").strip() != "1":
        reasons.append("MUSE_VR_RWP != 1 (m9 RSIDE-after-RWP needs it)")
    if int(group.world_size) != RANKS:
        reasons.append(f"TP {group.world_size} != 8")
    layers = _facades(list(model.get_layers()))
    for f in layers[1:-1]:
        ex = f.feed_forward.sgl_experts
        if type(ex).__name__ != "MuseSpark1xFp4Experts":
            reasons.append(f"layer {f.self_attn.layer_idx}: {type(ex).__name__}")
            break
    if reasons:
        raise RuntimeError("skew2: refused: " + "; ".join(reasons))
    os.environ.setdefault("MUSE_VR_RWP_ROWS", "16,256")
    rwp = _load_rwp()
    _S.rwp = rwp
    grown = fill_window_stacks(layers, group.device_group, rank)
    rwp.install(layers, rank)
    _S.mode0 = torch.zeros(1, dtype=torch.int32, device=rwp.STATE.mode.device)
    # m9: find rwp now (wraps place_ with RSIDE-after-RWP), then the tile pin and the outermost pp2 wrapper
    _S.m9 = m9
    m9._S.rwp, m9._S.rwp_looked = None, False
    if m9._rwp_mod() is not rwp:
        raise RuntimeError("skew2: m9 did not pick up skew2_plugin.verify_mk.rwp")
    _pin_tile(m9)
    _wrap_place(rwp)
    _S.installed = True
    logger.warning(
        "skew2: installed v%s rank %d: window stacks [own | r-1] layers 1-%d (+%.2f GiB), fingerprint ok, rows %s, "
        "rule %s, tile %s, pp2 %s, %.1f s", VERSION, rank, len(layers) - 2, grown,
        os.environ.get("MUSE_VR_RWP_ROWS"), os.environ.get("MUSE_VR_RWP_RULE", "count"),
        os.environ.get("SKEW2_TILE", "stock"), os.environ.get("SKEW2_PP2", "0"), time.time() - t0)


def _around_install(original, *args, **kwargs):
    out = original(*args, **kwargs)
    if not kwargs.get("is_draft", True) and not _S.installed:
        install(kwargs["model"])
    return out


def _forward_around(original, self, *args, **kwargs):
    """MuseSpark1xModel.forward(input_ids, positions, forward_batch, input_embeds=None): arm RWP for this forward."""
    if _S.installed:
        if _on("SKEW2_RWP", "1"):
            positions = args[1] if len(args) > 1 else kwargs.get("positions")
            forward_batch = args[2] if len(args) > 2 else kwargs.get("forward_batch")
            n = int(positions.shape[0])
            _S.rwp.arm(forward_batch, False, n)
            if _S.rwp.STATE.on:
                _log_once(("arm", n), "RWP armed at %d rows (rank %d)", n, _S.rank)
        else:
            _S.rwp.STATE.on = False
    return original(self, *args, **kwargs)


def _execute_around(original, self, forward_batch, *args, **kwargs):
    """AROUND ``DecodeCudaGraphRunner.execute``: skew2's rwp replay entry (mode flip, census copy), then the replay.
    A pass-through until ``install`` ran ``rwp.install`` on this rank (``rwp.replay_tick`` checks ``STATE.installed``)."""
    rwp = _S.rwp
    if rwp is not None:
        rwp.replay_tick()
    return original(self, forward_batch, *args, **kwargs)


def register():
    if not _on("SKEW2"):
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, _around_install, HookType.AROUND)
    HookRegistry.register(FORWARD, _forward_around, HookType.AROUND)
    HookRegistry.register(EXECUTE, _execute_around, HookType.AROUND)
    logger.warning("skew2 plugin v%s loaded: RWP (a') + pp2 fold + F2 tile pin (SKEW2_RWP %s, rule %s, pp2 %s, pp2v %s)",
                   VERSION, os.environ.get("SKEW2_RWP", "1"), os.environ.get("MUSE_VR_RWP_RULE", "count"),
                   os.environ.get("SKEW2_PP2", "0"), os.environ.get("SKEW2_PP2V", "3"))
