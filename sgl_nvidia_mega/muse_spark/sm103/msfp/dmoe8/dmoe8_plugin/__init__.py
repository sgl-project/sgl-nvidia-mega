# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""dmoe8: RWP two-window ring placement (W2-BF16) for the two BF16 routed-expert layers 0 and 61 of the TP8 = EP8 verify.

Why. RWP (``verify_mk.rwp``) serves layers 1-60 only (``layers[1:-1]``); layers 0 and 61 are BF16 experts (the
checkpoint's ``exclude_modules``) and run stock EP8 (``MuseSpark1xBf16Experts._forward_trtllm``: own 32-expert block,
``local_expert_offset 32 r``), so their binding rank streams the stock max own-block load (w1). With this plugin those
two layers run the same two-window ring as RWP: every selected expert runs on its owner or on the owner's ring
successor (``rwp.place_kernel``, RWP's rule), so the binding rank streams w2.

What it does.
* At ``rwp.install`` (``rwp.on_install``, inside verify_mk's collective "rwp" phase, every TP rank): builds per layer
  0 / 61 the window stacks ``[own | r-1]`` of the trtllm-shuffled BF16 ``gate_up_proj`` / ``down_proj`` (SGLang moves
  its own experts onto the stack's first window, ``rwp.relocate_experts``; then P2P over the TP device group: send own
  block to r+1, receive r-1's block; the shuffled layout is per expert, so the bytes equal a local shuffle). No copy is
  kept. +2 x 32 x 100.66 MB = 6.44 GB / GPU.
* ``rwp.arm`` (``rwp.on_arm``): per forward, serves layers 0 / 61 of target-verify forwards of ``ROWS`` rows.
* AROUND ``MuseSpark1xMoE.route`` (layers 0 / 61 of the target only): after the fused routing op, on the router's
  side stream, the packed ids are rewritten in place into this rank's window id space by RWP's own Triton kernel
  (``rwp.place_kernel``: balanced ring placement, mode 1).
* AROUND ``MuseSpark1xBf16Experts.forward`` (layers 0 / 61 of the target only): SGLang's own TRT-LLM BF16 expert call
  over the 64-expert window (offset 0; its ``window`` argument), then its fused post-norm finalize + AR, unchanged.
* Autotune: during SGLang's FlashInfer autotune pass (``AutoTuner.is_tuning_mode``), the experts wrap also issues the
  window call (64 local, offset 0; ids mode-0 placed on a clone, scratch census, output discarded) next to the stock
  call, so the window config gets its own tuned tactics at the same token buckets as stock (the autotune cache key
  carries ``local_num_experts``, 64 vs 32). The extra call is local (no collective; the tuner's own tactic sync sees
  the same key on every rank: offset 0, 64 local).
* Census: the placement kernel accumulates per-layer counters (calls, distinct, max_load = w1, max_balanced,
  max_placed = w2) of the engaged calls; every rank logs them every ``CENSUS_PERIOD_S`` s.

Numerics: partial-sum regrouping only, as RWP: the fused finalize rounds each rank's partial to BF16 before the fp32
rank-order AR sum; which rank holds an expert changes which partial it lands in. The expert rows themselves are the
same kernel on the same BF16 weights and inputs.

Slot ``dmoe8`` (its rule: ``runtime/slots.py``): every hook passes through unless ``msfp.slot_on("dmoe8")``.

Log lines: "dmoe8 plugin w2b_v2 loaded (build <hash>)"; "dmoe8: W2-BF16 stacks rank <r>: layers 0,61 ... (build <hash>)";
"dmoe8: W2-BF16 engaged at T=<t> layer <l> rank <r> (mode 1, window 64, build <hash>[, capture])"; "dmoe8: census ...";
"dmoe8: W2-BF16 window call tuned at T=<t> (tune_max <n>) layer <l> rank <r> (build <hash>)". Refusals: "dmoe8: W2-BF16 refused: ...".
"""

from __future__ import annotations

import logging
import threading
import time

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/distributed/parallel_state.py": ("get_tp_group",),
    "srt/layers/muse_spark/muse_spark_bf16_moe.py": (
        "_ROUTING_METHOD_UNUSED",
        "_SWIGLU",
        "MuseSpark1xBf16Experts",
        "forward",
        "forward(window)",
        "TrtllmExpertWindow",
    ),
    "srt/models/muse_spark.py": ("MuseSpark1xMoE", "route"),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/utils/triton_utils.py": ("next_power_of_2",),
}
# The expert window of the BF16 call comes with the K-group SGLang change (S16: P42)
SGLANG_REQUIRES = {
    "srt/layers/muse_spark/muse_spark_bf16_moe.py:forward(window)": (
        "sglang S16 (P42 MuseSpark1xBf16Experts.forward window)"
    ),
    "srt/layers/muse_spark/muse_spark_bf16_moe.py:TrtllmExpertWindow": (
        "sglang S16 (P42 TrtllmExpertWindow)"
    ),
}


logger = logging.getLogger("dmoe8_plugin")

VERSION = "w2b_v2"
TOP_K, BLOCK, RANKS, EXPERTS = 8, 32, 8, 256
WINDOW = 2 * BLOCK
BF16_LAYERS = (0, 61)
COPY_EVERY = 100  # decode-graph replays between census copies to pinned host memory
CENSUS_PERIOD_S = 10.0
ROWS = (16, 128)  # verify rows served (lo, hi)
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("dmoe8")


class _State:
    def __init__(self):
        self.installed = False
        self.on = False  # armed for this forward (verify rows in range)
        self.rank = 0
        self.rwp = None
        self.win = {}  # layer -> (w13 stack [64, ...], w2 stack [64, ...])
        self.window = {}  # layer -> SGLang's expert window over those stacks (``_expert_window``)
        self.ex = {}  # layer -> MuseSpark1xBf16Experts
        self.routed = {}  # id(MuseSpark1xMoE of layers 0 / 61) -> layer
        self.experts_of = {}  # id(MuseSpark1xBf16Experts of layers 0 / 61) -> layer
        self.placed = (
            set()
        )  # layers whose packed ids the routing hook placed; popped by forward
        self.mode1 = None
        self.mode0 = None
        self.census = (
            None  # [2 layers, 5] int32 device (rwp CENSUS_FIELDS per BF16 layer)
        )
        self.census_host = None
        self.census_tune = (
            None  # [5] int32 scratch census of the autotune-pass window calls
        )
        self.replays = 0
        self.logged = set()


_S = _State()


def _log_once(key, msg, *a):
    if key not in _S.logged:
        _S.logged.add(key)
        logger.warning("dmoe8: " + msg, *a)


def _slot(layer: int) -> int:
    return BF16_LAYERS.index(layer)


# ------------------------------------------------------------------------------------------------ install
def _refusals(mlps, rank):
    out = []
    for layer, mlp in mlps.items():
        ex = mlp.experts
        if getattr(mlp, "nvfp4_checkpoint", True):
            out.append(f"layer {layer} is not a BF16 expert layer")
            continue
        if not getattr(ex, "use_trtllm", False):
            out.append(f"layer {layer}: BF16 experts not on the TRT-LLM path")
        if (
            ex.num_experts != EXPERTS
            or ex.num_local_experts != BLOCK
            or ex.top_k != TOP_K
        ):
            out.append(
                f"layer {layer}: experts {ex.num_experts}/{ex.num_local_experts}/{ex.top_k}"
            )
        if ex.local_expert_offset != BLOCK * rank:
            out.append(
                f"layer {layer}: local offset {ex.local_expert_offset} != {BLOCK * rank}"
            )
        for name in ("gate_up_proj", "down_proj"):
            p = getattr(ex, name)
            if p.shape[0] != BLOCK or not p.is_contiguous():
                out.append(
                    f"layer {layer}: {name} {tuple(p.shape)} contiguous {p.is_contiguous()}"
                )
    return out


def _fill(mlps, rank):
    """Window stacks [own | r-1] of layers 0 / 61 (collective P2P over the TP device group)."""
    import torch
    import torch.distributed as dist
    from sglang.srt.distributed.parallel_state import get_tp_group

    group = get_tp_group().device_group
    assert dist.get_world_size(group) == RANKS and dist.get_rank(group) == rank
    nxt = dist.get_global_rank(group, (rank + 1) % RANKS)
    prv = dist.get_global_rank(group, (rank - 1) % RANKS)
    dev = torch.device("cuda", torch.cuda.current_device())
    reasons = _refusals(mlps, rank)
    flag = torch.tensor([0 if reasons else 1], dtype=torch.int32, device=dev)
    dist.all_reduce(
        flag, op=dist.ReduceOp.MIN, group=group
    )  # every rank agrees before any P2P
    if reasons or int(flag.item()) != 1:
        logger.warning(
            "dmoe8: W2-BF16 refused on rank %d: %s",
            rank,
            "; ".join(reasons) or "another rank refused",
        )
        return False
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    for layer, mlp in mlps.items():
        ex = mlp.experts
        names = ("gate_up_proj", "down_proj")
        stacks = [
            torch.empty(
                (WINDOW,) + tuple(getattr(ex, name).shape[1:]),
                dtype=getattr(ex, name).dtype,
                device=getattr(ex, name).device,
            )
            for name in names
        ]
        # SGLang's own experts now live in the stack's own window (its SP-prefill MegaMoE views follow them)
        _S.rwp.relocate_experts(ex, dict(zip(names, stacks)))
        ops = []
        for stack in stacks:
            s = stack.view(torch.uint8)
            ops += [
                dist.P2POp(dist.isend, s[:BLOCK], nxt, group),
                dist.P2POp(dist.irecv, s[BLOCK:], prv, group),
            ]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        _S.win[layer] = (stacks[0], stacks[1])
        _S.window[layer] = _expert_window(stacks[0], stacks[1])
        _S.ex[layer] = ex
    torch.cuda.synchronize()
    grown = (torch.cuda.memory_allocated() - before) / 2**30

    # self-check: the received window must be the predecessor's bytes (cheap fingerprint: byte sums per expert)
    def _fp(half):  # [2 layers x 2 params, 32] strided byte sums per expert
        return torch.stack(
            [
                st.view(torch.uint8)[half]
                .reshape(BLOCK, -1)[:, ::4099]
                .sum(1, dtype=torch.int64)
                for l in BF16_LAYERS
                for st in _S.win[l]
            ]
        )

    fp = _fp(slice(BLOCK, WINDOW))  # r-1's experts as received
    mine = _fp(slice(0, BLOCK))
    sent = torch.empty_like(mine)
    reqs = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, mine, nxt, group),
            dist.P2POp(dist.irecv, sent, prv, group),
        ]
    )
    for r in reqs:
        r.wait()
    ok = bool(torch.equal(fp, sent))
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    if int(flag.item()) != 1:
        raise RuntimeError(
            f"dmoe8: W2-BF16 window fingerprint mismatch on rank {rank} (ok {ok})"
        )
    _S.mode1 = torch.ones(1, dtype=torch.int32, device=dev)
    _S.mode0 = torch.zeros(1, dtype=torch.int32, device=dev)
    _S.census = torch.zeros((len(BF16_LAYERS), 5), dtype=torch.int32, device=dev)
    _S.census_host = torch.zeros(_S.census.shape, dtype=torch.int32).pin_memory()
    _S.census_tune = torch.zeros(5, dtype=torch.int32, device=dev)
    want = (
        sum(st.numel() * st.element_size() for pair in _S.win.values() for st in pair)
        / 2
        / 2**30
    )
    logger.warning(
        "dmoe8: W2-BF16 stacks rank %d: layers 0,61 window 64 [own | r-1], +%.2f GiB allocated (window "
        "half %.2f GiB), fingerprint ok",
        rank,
        grown,
        want,
    )
    return True


def _expert_window(w13, w2):
    """SGLang's window of the BF16 expert call: the 64 experts ``[own | r-1]`` of the stacks, from expert 0 of this
    rank's id space. Assumes the K group's S16 signature: ``muse_spark_bf16_moe.TrtllmExpertWindow(gate_up_proj,
    down_proj, local_expert_offset, num_local_experts)``, taken by ``MuseSpark1xBf16Experts.forward(..., window=)``."""
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import TrtllmExpertWindow

    return TrtllmExpertWindow(
        gate_up_proj=w13,
        down_proj=w2,
        local_expert_offset=0,
        num_local_experts=WINDOW,
    )


def _route_around(original, moe, *args, **kwargs):
    """AROUND ``MuseSpark1xMoE.route``: on layer 0 / 61 of an armed forward, the packed ids the routing op returned
    are placed in place into this rank's window id space, on the router's stream."""
    out = original(moe, *args, **kwargs)
    layer = _S.routed.get(id(moe))
    if layer is None or not _S.on or out[3] is None:
        return out
    packed = out[3]
    if (
        packed.is_contiguous()
        and packed.dtype.itemsize == 4
        and packed.shape[-1] == TOP_K
    ):
        import torch

        capturing = torch.cuda.is_current_stream_capturing()
        _place(packed, 1, _S.census[_slot(layer)])
        _S.placed.add(layer)
        _log_once(
            ("eng", int(packed.shape[0]), layer, capturing),
            "W2-BF16 engaged at T=%d layer %d rank %d (mode 1, window 64%s)",
            int(packed.shape[0]),
            layer,
            _S.rank,
            ", capture" if capturing else "",
        )
    else:
        _log_once(
            ("badpk", layer),
            "W2-BF16 refused at layer %d: packed ids %s %s contiguous %s",
            layer,
            tuple(packed.shape),
            packed.dtype,
            packed.is_contiguous(),
        )
    return out


def _bf16_forward_around(original, ex, *args, **kwargs):
    """AROUND ``MuseSpark1xBf16Experts.forward``: layer 0 / 61 run their window when the routing hook placed this
    call's ids."""
    layer = _S.experts_of.get(id(ex))
    if layer is None:
        return original(ex, *args, **kwargs)
    return _layer_forward(original, ex, layer, *args, **kwargs)


def _layer_forward(
    original,
    ex,
    layer,
    hidden_states,
    topk_scores,
    topk_ids,
    post_expert_norm,
    packed_topk_ids=None,
    *,
    ar_workspace=None,
):
    placed = layer in _S.placed
    _S.placed.discard(layer)
    if not placed or packed_topk_ids is None:
        if _S.installed and packed_topk_ids is not None and _tuning():
            _tune_window(ex, layer, hidden_states, topk_ids.shape[1], packed_topk_ids)
        return original(
            ex,
            hidden_states,
            topk_scores,
            topk_ids,
            post_expert_norm,
            packed_topk_ids=packed_topk_ids,
            ar_workspace=ar_workspace,
        )
    return original(
        ex,
        hidden_states,
        topk_scores,
        topk_ids,
        post_expert_norm,
        packed_topk_ids=packed_topk_ids,
        ar_workspace=ar_workspace,
        window=_S.window[layer],
    )


def _tuning():
    try:
        from flashinfer.autotuner import AutoTuner

        return bool(AutoTuner.get().is_tuning_mode)
    except Exception:  # noqa: BLE001
        return False


def _tune_window(ex, layer, hidden_states, top_k, packed):
    """Autotune pass only: the window call (mode-0 placed ids on a clone, scratch census, outputs discarded) so the
    64-local config is profiled at the same buckets (tune_max_num_tokens = next_pow2(T)) as the stock call."""
    from flashinfer.fused_moe import trtllm_bf16_routed_moe
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import (
        _ROUTING_METHOD_UNUSED,
        _SWIGLU,
    )
    from sglang.srt.utils.triton_utils import next_power_of_2

    pk = packed.clone()
    _place(pk, 0, _S.census_tune)
    w13, w2 = _S.win[layer]
    t = int(hidden_states.shape[0])
    trtllm_bf16_routed_moe(
        topk_ids=pk,
        hidden_states=hidden_states,
        gemm1_weights=w13,
        gemm2_weights=w2,
        num_experts=EXPERTS,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=ex.intermediate_size,
        local_expert_offset=0,
        local_num_experts=WINDOW,
        routed_scaling_factor=1.0,
        routing_method_type=_ROUTING_METHOD_UNUSED,
        do_finalize=False,
        tune_max_num_tokens=next_power_of_2(t),
        activation_type=_SWIGLU,
    )
    _log_once(
        ("tune", t, layer),
        "W2-BF16 window call tuned at T=%d (tune_max %d) layer %d rank %d",
        t,
        next_power_of_2(t),
        layer,
        _S.rank,
    )


def _place(packed, mode, census):
    """RWP's bare placement launch (mode 1 balanced, 0 every expert on its owner), census on."""
    _S.rwp.place_kernel(packed, _S.rank, _S.mode1 if mode else _S.mode0, census, True)


# ------------------------------------------------------------------------------------------------ hooks
def _after_arm(forward_batch, ran, num_tokens):
    """``rwp.on_arm``: after RWP decided this forward."""
    if not _S.installed:
        return
    lo, hi = ROWS
    try:
        _S.on = bool(
            _S.installed
            and forward_batch is not None
            and forward_batch.forward_mode.is_target_verify()
            and lo <= int(num_tokens) <= hi
        )
    except Exception:  # noqa: BLE001
        _S.on = False
    if not _S.on:
        _S.placed.clear()


def _after_install(layers, rank):
    """``rwp.on_install``: after RWP installed on layers 1-60 (every TP rank, collective)."""
    if not _on():
        return
    mlps = {layer: layers[layer].sgl_layer.mlp for layer in BF16_LAYERS}
    _S.rank = int(rank)
    if _fill(mlps, int(rank)):
        for layer, mlp in mlps.items():
            _S.routed[id(mlp)] = layer
            _S.experts_of[id(mlp.experts)] = layer
        # The replay hook (_execute_around) is registered through HookRegistry at register() and is a pass-through
        # until this flag is set.
        _S.installed = True
        threading.Thread(target=_watch, name="dmoe8-w2b", daemon=True).start()
        logger.warning(
            "dmoe8: W2-BF16 installed on rank %d: layers 0,61, rows %s",
            rank,
            ROWS,
        )


_EXECUTE_TARGET = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.execute"


def _execute_around(original, self, forward_batch, *args, **kwargs):
    """Decode-graph replay entry (main thread, between steps, never inside a capture): every COPY_EVERY replays,
    enqueue the census counters' copy into pinned host memory (non-blocking). The watcher makes no CUDA call.

    AROUND hook on ``DecodeCudaGraphRunner.execute``; a pass-through until ``_after_install`` installed the stacks
    on this rank."""
    if _S.installed:
        import torch

        if not torch.cuda.is_current_stream_capturing():
            _S.replays += 1
            if _S.replays % COPY_EVERY == 0:
                _S.census_host.copy_(_S.census, non_blocking=True)
    return original(self, forward_batch, *args, **kwargs)


def _watch():
    every = CENSUS_PERIOD_S
    last = _S.census_host.clone()
    while True:
        time.sleep(every)
        try:
            host = _S.census_host.clone()
            d = (host - last).tolist()
            last = host
            parts = []
            for i, l in enumerate(BF16_LAYERS):
                q = d[i]
                c = q[0]
                if c > 0:
                    parts.append(
                        f"L{l} mode 1 calls {c} distinct {q[1] / c:.2f} max_load(w1) {q[2] / c:.3f} "
                        f"max_balanced {q[3] / c:.3f} max_placed(w2) {q[4] / c:.3f}"
                    )
            if parts:
                logger.warning(
                    "dmoe8: census rank %d (per layer call, last %.0f s): %s",
                    _S.rank,
                    every,
                    " | ".join(parts),
                )
        except Exception:  # noqa: BLE001  (never take the server down from the watcher)
            logger.exception("dmoe8: watcher")
            time.sleep(5)


_ROUTE_TARGET = "sglang.srt.models.muse_spark.MuseSpark1xMoE.route"
_BF16_FORWARD_TARGET = (
    "sglang.srt.layers.muse_spark.muse_spark_bf16_moe.MuseSpark1xBf16Experts.forward"
)


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from sgl_nvidia_mega.muse_spark.sm103.verify_mk import rwp

    _S.rwp = rwp
    rwp.on_install(_after_install)
    rwp.on_arm(_after_arm)
    HookRegistry.register(_ROUTE_TARGET, _route_around, HookType.AROUND)
    HookRegistry.register(_BF16_FORWARD_TARGET, _bf16_forward_around, HookType.AROUND)
    HookRegistry.register(_EXECUTE_TARGET, _execute_around, HookType.AROUND)
    HOOK_REFUSAL = ""
    logger.warning(
        "dmoe8 plugin %s loaded: W2-BF16 RWP ring for BF16 layers 0/61 (rows %s)",
        VERSION,
        ROWS,
    )
