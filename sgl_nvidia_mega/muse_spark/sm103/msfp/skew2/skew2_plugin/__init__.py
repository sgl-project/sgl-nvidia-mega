# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""skew2: MoE rank-skew fix for the TP8 = EP8 decode, RWP two-window ring placement (count rule), for MoE
layers 1-60 of the target-verify steps, plus the placement + routing metadata fold (pp2) and the expert tile pin.

* ``install`` (the flag's build, ``runtime.build``, after the model and its post-load transforms load, before KV
  sizing; target model only): builds per layer 1-60 the window stacks ``[own | r-1]`` of the trtllm-shuffled FP4
  experts (gate_up / down weights and block scales): SGLang moves its own experts onto the stack's own window
  (``rwp.relocate_experts``; no copy kept), then P2P over the TP device group (send the own block to r+1, receive
  r-1's), and the window scalars as verify_mk's ``facades.fill_expert_stacks`` (the input scales' maxima over all 256
  experts: fc31_alpha = ws13_gate mg, fc31_scale_c = ws13_up mg / md, fc2_alpha = ws2 md, activations at 1 / mg).
  +32 experts x 60 layers (~54 GB / GPU). Checks the received bytes against the senders' fingerprints ("skew2:
  fingerprint ok"). Then ``rwp.install`` (``sm103/verify_mk/rwp.py``, the one RWP module verify_mk also installs),
  whose hooks serve the routing and expert calls of layers 1-60.
* AROUND ``MuseSpark1xModel.forward``: ``rwp.arm`` per forward: RWP serves the target-verify forwards of
  ``rwp.ROWS`` rows (16-512).
* the placement call (the outermost ``rwp.wrap_place`` wrapper): when m9's RWP metadata slot is present,
  pp2.place_populate (the count rule, ``rwp.RULE``; kernel version bits PP2_VER, see pp2.py) replaces place_ +
  populate (one launch, PDL); else m9's wrapper.
* tile pin (``m9_plugin.set_meta_allocator``): m9's RWP metadata slot is allocated at SGLang's default tile for 32
  local experts (``_trtllm_moe_default_tile_n(T, 8, 32)``, the stock EP8 call's tile with autotune off) instead of 64
  local (smaller tiles: 8 at T96/128, 16 at T192/256). With routing metadata the expert body runs the slot's tile at
  the default config.
* AROUND ``DecodeCudaGraphRunner.execute``: ``rwp.replay_tick`` before each replay.

Numerics: placement = the same expert math on another rank (bitwise per expert); the window call quantizes the
activations at the global input scale 1 / max over 256 experts and regroups the finalize all-reduce's per-rank partial
sums. Placement is a function of the step's own live routing only (no trace statistics, no static or offline expert
placement); the windows are the fixed ring neighbours.
Slot ``skew2`` (its rule: ``runtime/slots.py``): every hook passes through unless ``msfp.slot_on("skew2")``. Requires
the m9 slot, RWP (``rwp.enabled()``: the ``rwp`` slot), flashinfer_trtllm FP4 experts,
TP8=EP8; install refuses (raises) otherwise.
m9 interface (``sm103/msfp/m9/m9_plugin``): ``_S.layer``, ``_S.meta``, ``_S.pending``, ``_S.n_rwp_pop``, ``_S.rwp``,
``_S.rwp_looked``, ``_rside_on()``, ``_rwp_mod()``, ``_S.last_tactic`` and
``meta_allocator()`` / ``set_meta_allocator(fn)``.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/distributed/parallel_state.py": ("get_tp_group",),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("skew2_plugin")
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("skew2")


VERSION = "0.2"
LOCAL = 32
RANKS = 8
STACK_PARAMS = (
    ("w3_w1_weight", "gate_up_proj"),
    ("w3_w1_weight_scale", "gate_up_proj_weight_scale"),
    ("w2_weight", "down_proj"),
    ("w2_weight_scale", "down_proj_weight_scale"),
)
PP2_VER = 3  # pp2 kernel version bits (pp2.py header)
FORWARD = "sglang.srt.models.muse_spark.MuseSpark1xModel.forward"
EXECUTE = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.execute"


class _St:
    def __init__(self):
        self.rwp = None
        self.m9 = None
        self.rank = 0
        self.installed = False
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
    assert world == RANKS and dist.get_rank(group) == rank, (
        world,
        dist.get_rank(group),
        rank,
    )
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
            stacks[key] = torch.empty(
                (2 * LOCAL,) + tuple(p.shape[1:]), dtype=p.dtype, device=p.device
            )
        # SGLang's experts now live in the stack's own window (its MegaMoE views follow them)
        _S.rwp.relocate_experts(ex, {name: stacks[key] for key, name in STACK_PARAMS})
        ops = []
        for key, _ in STACK_PARAMS:
            s = stacks[key].view(torch.uint8)
            ops += [
                dist.P2POp(dist.isend, s[:LOCAL], nxt, group),
                dist.P2POp(dist.irecv, s[LOCAL:], prv, group),
            ]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        for key, _ in STACK_PARAMS:
            own_fp.append(_fp(stacks[key][:LOCAL]))
            recv_fp.append(_fp(stacks[key][LOCAL:]))
        ws13 = ex.gate_up_proj_weight_scale_2.float()  # [32, 2]: gate (w1), up (w3)
        ws2 = ex.down_proj_weight_scale_2.float().reshape(LOCAL)
        gathered = torch.empty(RANKS, LOCAL, 3, dtype=torch.float32, device=ws13.device)
        dist.all_gather_into_tensor(
            gathered,
            torch.cat([ws13, ws2.view(-1, 1)], dim=1).contiguous(),
            group=group,
        )
        maxima = torch.stack(
            [
                ex.gate_up_proj_input_scale.float().max(),
                ex.down_proj_input_scale.float().max(),
            ]
        )
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX, group=group)
        if not bool(torch.isfinite(maxima).all()) or float(maxima.min()) <= 0:
            raise ValueError(
                f"layer {f.self_attn.layer_idx}: input-scale maxima {maxima.tolist()}"
            )
        mg, md = maxima[0], maxima[1]
        w = gathered[blocks].reshape(2 * LOCAL, 3)  # the window order
        stacks["fc31_alpha"] = (w[:, 0] * mg).contiguous()
        stacks["fc31_scale_c"] = (w[:, 1] * mg / md).contiguous()
        stacks["fc2_alpha"] = (w[:, 2] * md).contiguous()
        ff.experts.fc31_input_scale = (1.0 / mg).reshape(1).contiguous()
        ff._replicated_experts = SimpleNamespace(stacks=stacks)
    # fingerprint: what rank r received from r-1 must equal r-1's own window bytes
    own = torch.stack(own_fp)  # [60 x 4, 2]
    allown = torch.empty(
        (RANKS,) + tuple(own.shape), dtype=own.dtype, device=own.device
    )
    dist.all_gather_into_tensor(allown, own.contiguous(), group=group)
    ok = bool(torch.equal(torch.stack(recv_fp), allown[(rank - 1) % RANKS]))
    flag = torch.tensor([0 if ok else 1], dtype=torch.int32, device=own.device)
    dist.all_reduce(flag, group=group)
    torch.cuda.synchronize()
    grown = (torch.cuda.memory_allocated() - before) / 2**30
    if int(flag.item()) != 0:
        raise RuntimeError(
            f"skew2: window stack fingerprint mismatch on {int(flag.item())} rank(s) (this rank ok={ok})"
        )
    return grown


def _load_rwp():
    from sgl_nvidia_mega.muse_spark.sm103.verify_mk import rwp

    return rwp


def _load_m9():
    from sgl_nvidia_mega.muse_spark.sm103.msfp.m9 import m9_plugin

    return m9_plugin


def _place(inner, packed, rank, mode, census, with_census):
    """The outermost wrapper of RWP's placement (``rwp.wrap_place``, after m9's): the pp2 fold."""
    from . import pp2

    rwp, m9 = _S.rwp, _S.m9
    rule = rwp.RULE
    layer = m9._S.layer if m9 is not None else None
    md = None
    if layer is not None and m9 is not None and m9._rside_on():
        md = m9._S.meta.get((id(layer), packed.shape[0], True))
    if md is not None and packed.is_contiguous() and pp2.supported(md, packed.numel()):
        ver = PP2_VER
        if not _capturing():
            pp2.precompile(md, packed.numel(), with_census, rule, ver)
        pp2.place_populate(
            packed, rank, mode, census, with_census, md, rule=rule, ver=ver
        )
        m9._S.pending = (packed, md)
        m9._S.n_rwp_pop += 1
        _S.n_pp2 += 1
        _log_once(
            ("pp2", packed.shape[0], rule, ver),
            "engaged: RWP rule %s pp2 fold at T=%d rank %d tile %d mode0 0 pp2v %d (v%s)",
            "count",
            packed.shape[0],
            _S.rank,
            int(md.slots[0].tile_n),
            ver,
            VERSION,
        )
        return packed
    _S.n_fallback += 1
    _log_once(
        ("unfused", packed.shape[0], rule, md is not None),
        "engaged: RWP rule %s unfused place_ at T=%d rank %d (metadata slot %s) (v%s)",
        "count",
        packed.shape[0],
        _S.rank,
        md is not None,
        VERSION,
    )
    return inner(packed, rank, mode, census, with_census)


def _pinned_tile(num_tokens: int, top_k: int) -> int:
    """m9's RWP metadata slot tile with autotune off: SGLang's default for the stock 32-local call."""
    tile = _S.rwp.default_tile(num_tokens, top_k, LOCAL)
    _log_once(
        ("tile", num_tokens),
        "tile pin: RWP slot T=%d tile %d (stock 32-local default; 64-local default %d)",
        num_tokens,
        tile,
        _S.rwp.default_tile(num_tokens, top_k, 2 * LOCAL),
    )
    return tile


def _pin_tile(m9) -> None:
    """m9's RWP metadata slot at the stock 32-local default tile (autotune off: the tactic is -1)."""
    inner = m9.meta_allocator()

    def alloc(layer, kw, topk, rw):
        tac = m9._S.last_tactic
        if not (rw and tac == -1):
            return inner(layer, kw, topk, rw)
        m9._S.last_tactic = [_pinned_tile(int(topk.shape[0]), int(kw["top_k"])), -1]
        try:
            return inner(layer, kw, topk, rw)
        finally:
            m9._S.last_tactic = tac

    m9.set_meta_allocator(alloc)


def install(model) -> None:
    """Build the window stacks of ``model``'s layers 1-60 and install RWP on them (the flag's build, every TP rank,
    collective); raises on every rank when the setup does not serve."""
    if _S.installed:
        return
    from sglang.srt.distributed.parallel_state import get_tp_group

    group = get_tp_group()
    rank = int(group.rank_in_group)
    _S.rank = rank
    t0 = time.time()
    m9 = _load_m9()
    rwp = _load_rwp()
    reasons = []
    if not m9._on():
        reasons.append("the m9 plugin does not run")
    if not rwp.enabled():
        reasons.append("RWP does not run (m9 RSIDE-after-RWP needs it)")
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
    _S.rwp = rwp
    grown = fill_window_stacks(layers, group.device_group, rank)
    rwp.install(layers, rank)
    # m9: find rwp now (wraps place_ with RSIDE-after-RWP), then the tile pin and the outermost pp2 wrapper
    _S.m9 = m9
    m9._S.rwp, m9._S.rwp_looked = None, False
    if m9._rwp_mod() is not rwp:
        raise RuntimeError("skew2: m9 did not pick up the rwp module")
    _pin_tile(m9)
    rwp.wrap_place(_place)
    _S.installed = True
    logger.warning(
        "skew2: installed v%s rank %d: window stacks [own | r-1] layers 1-%d (+%.2f GiB), fingerprint ok, rows %s, "
        "rule %s, pp2v %d, %.1f s",
        VERSION,
        rank,
        len(layers) - 2,
        grown,
        "%d,%d" % rwp.ROWS,
        "count",
        PP2_VER,
        time.time() - t0,
    )


def _forward_around(original, self, *args, **kwargs):
    """MuseSpark1xModel.forward(input_ids, positions, forward_batch, input_embeds=None): arm RWP for this forward."""
    if _S.installed and _on():
        positions = args[1] if len(args) > 1 else kwargs.get("positions")
        forward_batch = args[2] if len(args) > 2 else kwargs.get("forward_batch")
        n = int(positions.shape[0])
        _S.rwp.arm(forward_batch, False, n)
        if _S.rwp.STATE.on:
            _log_once(("arm", n), "RWP armed at %d rows (rank %d)", n, _S.rank)
    return original(self, *args, **kwargs)


def _execute_around(original, self, forward_batch, *args, **kwargs):
    """AROUND ``DecodeCudaGraphRunner.execute``: skew2's rwp replay entry (census copy), then the replay.
    A pass-through until ``install`` ran ``rwp.install`` on this rank (``rwp.replay_tick`` checks ``STATE.installed``)."""
    rwp = _S.rwp
    if rwp is not None and _on():
        rwp.replay_tick()
    return original(self, forward_batch, *args, **kwargs)


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(FORWARD, _forward_around, HookType.AROUND)
    HookRegistry.register(EXECUTE, _execute_around, HookType.AROUND)
    HOOK_REFUSAL = ""
    logger.warning(
        "skew2 plugin v%s loaded: RWP + pp2 fold + tile pin (rule %s, pp2v %d)",
        VERSION,
        "count",
        PP2_VER,
    )
