"""DMOE-8 SGLang general plugin (SGLang 1119 / 6b374a55, verify_mk m45r+ tree): lever W2-BF16, RWP two-window ring
placement for the two BF16 routed-expert layers 0 and 61 of the TP8 = EP8 mk D.

Why. RWP (``verify_mk.rwp``, MEGA-4) serves layers 1-60 only (``layers[1:-1]``); layers 0 and 61 are BF16 experts
(the checkpoint's ``exclude_modules``) and run stock EP8 (``MuseSpark1xBf16Experts._forward_trtllm``: own 32-expert
block, ``local_expert_offset 32 r``), so their binding rank streams the stock max own-block load (w1) of 100.7 MB BF16
experts. With this plugin those two layers run the same two-window ring as RWP: every selected expert runs on its owner
or on the owner's ring successor (``rwp._rwp_place_kernel``, bitwise RWP's rule), so the binding rank streams w2.

What it does.
* At ``rwp.install`` (AROUND, inside verify_mk's collective "rwp" phase, every TP rank): builds per layer 0 / 61 the
  window stacks ``[own | r-1]`` of the trtllm-shuffled BF16 ``gate_up_proj`` / ``down_proj`` (P2P over the TP device
  group: send own block to r+1, receive r-1's block; the shuffled layout is per expert, so the bytes equal a local
  shuffle). SGLang's own experts then live in the stack's first window (no copy kept). +2 x 32 x 100.66 MB =
  6.44 GB / GPU.
* ``rwp.arm`` (AROUND): per forward, W2-BF16 serves layers 0 / 61 of target-verify forwards of ``DMOE8_W2B_ROWS`` rows
  (default 16..128, as RWP; the B1 megakernel leaves layers 0 / 61 to stock, so 8 is allowed too).
* Layers 0 / 61 ``_routing_op`` (instance wrap, as ``rwp._hook_routing``): after the fused routing op, on the router's
  side stream, the packed ids are rewritten in place into this rank's window id space by RWP's own Triton kernel
  (mode 1; mode 0 = every expert on its owner through the same window call, for exactness A/Bs).
* Layers 0 / 61 experts ``forward`` (instance wrap): ``trtllm_bf16_routed_moe`` over the 64-expert window (offset 0),
  then SGLang's own fused post-norm finalize + AR (``_finalize_op``), unchanged.

* Autotune (w2b_v2): during SGLang's FlashInfer autotune pass (``AutoTuner.is_tuning_mode``), the experts wrap also
  issues the window call (64 local, offset 0; ids mode-0 placed on a clone, scratch census, output discarded) next to
  the stock call, so the window config gets its own tuned tactics at the same token buckets as stock. w2b_v1 skipped
  this: the window call missed the autotune cache (key carries ``local_num_experts`` 64 vs 32) and ran the default
  tactic, +5 / +14 / +17 / +27 / +35 us/step at B2 / 3 / 4 / 6 / 8 in-server (mode-0 arm D-A, bkW2B1). The extra call is
  local (no collective; the tuner's own tactic sync sees the same key on every rank: offset 0, 64 local).

Numerics: Q2 (partial-sum regrouping only, as RWP: the fused finalize rounds each rank's partial to BF16 before the
fp32 rank-order AR sum; which rank holds an expert changes which partial it lands in). The expert rows themselves are
the same kernel on the same BF16 weights and inputs (mode 0 checks that against stock in-server).

Env (read at call time unless noted, so mab twins can A/B it):
  DMOE8_W2B=1             engage (default 0)
  DMOE8_W2B_PRE=1         build the stacks at install even when DMOE8_W2B is unset at install (mab arms) [install]
  DMOE8_W2B_ROWS=lo,hi    verify rows served (default 16,128)
  DMOE8_W2B_MODE=1|0      1 balanced ring placement (default), 0 every expert on its owner via the window call
  DMOE8_W2B_CHECK=1       eager engaged calls also run the stock call (original ids, own block) and accumulate the
                          difference (dev only; never timed; collective: every rank runs the same eager forward)
  DMOE8_W2B_TUNE=1        autotune the window call in SGLang's FlashInfer autotune pass (default 1) [w2b_v2]
  DMOE8_CENSUS=1          per-layer census atomics (calls, distinct, max_load = w1, max_balanced, max_placed = w2) of
                          the engaged calls, logged every DMOE8_CENSUS_S [10] s by every rank (default 1)
Log lines: "dmoe8 plugin w2b_v2 loaded (build <hash>)"; "dmoe8: W2-BF16 stacks rank <r>: layers 0,61 ... (build <hash>)";
"dmoe8: W2-BF16 engaged at T=<t> layer <l> rank <r> (mode <m>, window 64, build <hash>[, capture])"; "dmoe8: census ...";
"dmoe8: check ..."; "dmoe8: W2-BF16 window call tuned at T=<t> (tune_max <n>) layer <l> rank <r> (build <hash>)". Refusals: "dmoe8: W2-BF16 refused: ...".
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import time

logger = logging.getLogger("dmoe8_plugin")

VERSION = "w2b_v2"
TOP_K, BLOCK, RANKS, EXPERTS = 8, 32, 8, 256
WINDOW = 2 * BLOCK
BF16_LAYERS = (0, 61)
_RWP_MOD = "sgl_nvidia_mega.muse_spark.sm103.verify_mk.rwp"
COPY_EVERY = 100


def _build_hash() -> str:
    try:
        with open(os.path.abspath(__file__), "rb") as f:
            return hashlib.md5(f.read()).hexdigest()[:12]
    except OSError:
        return "unknown"


BUILD = _build_hash()


def _on(name, default="0"):
    return os.environ.get(name, default).strip() not in ("", "0")


def _rows():
    lo, _, hi = (os.environ.get("DMOE8_W2B_ROWS", "") or "16,128").partition(",")
    return int(lo), int(hi or lo)


class _State:
    def __init__(self):
        self.installed = False
        self.on = False  # armed for this forward (verify rows in range)
        self.rank = 0
        self.rwp = None
        self.win = {}  # layer -> (w13 stack [64, ...], w2 stack [64, ...])
        self.ex = {}  # layer -> MuseSpark1xBf16Experts
        self.placed = {}  # layer -> (mode, original packed clone or None): set by the routing hook, popped by forward
        self.mode1 = None
        self.mode0 = None
        self.census = None  # [2 layers, 2 modes, 5] int32 device (rwp CENSUS_FIELDS per BF16 layer and mode)
        self.census_host = None
        self.census_tune = None  # [5] int32 scratch census of the autotune-pass window calls
        self.err = None  # [2, 6] float32 device: sumsq diff, sumsq ref, max|d|, max|ref|, calls, n_elem_diff
        self.err_host = None
        self.replays = 0
        self.logged = set()
        self.n_check = 0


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
        if ex.num_experts != EXPERTS or ex.num_local_experts != BLOCK or ex.top_k != TOP_K:
            out.append(f"layer {layer}: experts {ex.num_experts}/{ex.num_local_experts}/{ex.top_k}")
        if ex.local_expert_offset != BLOCK * rank:
            out.append(f"layer {layer}: local offset {ex.local_expert_offset} != {BLOCK * rank}")
        for name in ("gate_up_proj", "down_proj"):
            p = getattr(ex, name)
            if p.shape[0] != BLOCK or not p.is_contiguous():
                out.append(f"layer {layer}: {name} {tuple(p.shape)} contiguous {p.is_contiguous()}")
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
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)  # every rank agrees before any P2P
    if reasons or int(flag.item()) != 1:
        logger.warning("dmoe8: W2-BF16 refused on rank %d: %s", rank, "; ".join(reasons) or "another rank refused")
        return False
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    for layer, mlp in mlps.items():
        ex = mlp.experts
        stacks = []
        ops = []
        for name in ("gate_up_proj", "down_proj"):
            p = getattr(ex, name)
            stack = torch.empty((WINDOW,) + tuple(p.shape[1:]), dtype=p.dtype, device=p.device)
            stack[:BLOCK].copy_(p.data)
            p.data = stack[:BLOCK]  # SGLang's own experts now live in the stack's own window
            stacks.append(stack)
            s = stack.view(torch.uint8)
            ops += [dist.P2POp(dist.isend, s[:BLOCK], nxt, group), dist.P2POp(dist.irecv, s[BLOCK:], prv, group)]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        if getattr(ex, "_megamoe_weights_built", False):  # SP-prefill MegaMoE holds views of the old storage
            from sglang.srt.layers.muse_spark.muse_spark_megamoe import bind_megamoe_shared_weights

            ex._megamoe_weights_built = False
            bind_megamoe_shared_weights(ex, getattr(ex, "_megamoe_mma_type", "bf16xbf16"))
        _S.win[layer] = (stacks[0], stacks[1])
        _S.ex[layer] = ex
    torch.cuda.synchronize()
    grown = (torch.cuda.memory_allocated() - before) / 2**30
    # self-check: the received window must be the predecessor's bytes (cheap fingerprint: byte sums per expert)
    def _fp(half):  # [2 layers x 2 params, 32] strided byte sums per expert
        return torch.stack([st.view(torch.uint8)[half].reshape(BLOCK, -1)[:, ::4099].sum(1, dtype=torch.int64)
                            for l in BF16_LAYERS for st in _S.win[l]])

    fp = _fp(slice(BLOCK, WINDOW))  # r-1's experts as received
    mine = _fp(slice(0, BLOCK))
    sent = torch.empty_like(mine)
    reqs = dist.batch_isend_irecv([dist.P2POp(dist.isend, mine, nxt, group), dist.P2POp(dist.irecv, sent, prv, group)])
    for r in reqs:
        r.wait()
    ok = bool(torch.equal(fp, sent))
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=dev)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    if int(flag.item()) != 1:
        raise RuntimeError(f"dmoe8: W2-BF16 window fingerprint mismatch on rank {rank} (ok {ok})")
    _S.mode1 = torch.ones(1, dtype=torch.int32, device=dev)
    _S.mode0 = torch.zeros(1, dtype=torch.int32, device=dev)
    _S.census = torch.zeros((len(BF16_LAYERS), 2, 5), dtype=torch.int32, device=dev)
    _S.census_host = torch.zeros(_S.census.shape, dtype=torch.int32).pin_memory()
    _S.census_tune = torch.zeros(5, dtype=torch.int32, device=dev)
    _S.err = torch.zeros((len(BF16_LAYERS), 6), dtype=torch.float32, device=dev)
    _S.err_host = torch.zeros(_S.err.shape, dtype=torch.float32).pin_memory()
    want = sum(st.numel() * st.element_size() for pair in _S.win.values() for st in pair) / 2 / 2**30
    logger.warning("dmoe8: W2-BF16 stacks rank %d: layers 0,61 window 64 [own | r-1], +%.2f GiB allocated (window "
                   "half %.2f GiB), fingerprint ok, build %s", rank, grown, want, BUILD)
    return True


def _hook_layer(mlp, layer):
    """Instance wraps of layer ``layer``'s routing op and BF16 experts forward."""
    ex = mlp.experts
    original_routing = mlp._routing_op

    class _Placed:
        __slots__ = ("op",)

        def __init__(self, op):
            self.op = op

        @property
        def expert_bias(self):
            return self.op.expert_bias

        def __call__(self, *args, **kwargs):
            out = self.op(*args, **kwargs)
            if _S.on and _on("DMOE8_W2B") and kwargs.get("want_packed") and out[2] is not None:
                packed = out[2]
                if packed.is_contiguous() and packed.dtype.itemsize == 4 and packed.shape[-1] == TOP_K:
                    import torch

                    mode = 0 if os.environ.get("DMOE8_W2B_MODE", "1").strip() == "0" else 1
                    capturing = torch.cuda.is_current_stream_capturing()
                    orig = packed.clone() if (_on("DMOE8_W2B_CHECK") and not capturing) else None
                    _place(packed, mode, _slot(layer))
                    _S.placed[layer] = (mode, orig)
                    _log_once(("eng", int(packed.shape[0]), layer, mode, capturing),
                              "W2-BF16 engaged at T=%d layer %d rank %d (mode %d, window 64, build %s%s)",
                              int(packed.shape[0]), layer, _S.rank, mode, BUILD, ", capture" if capturing else "")
                else:
                    _log_once(("badpk", layer), "W2-BF16 refused at layer %d: packed ids %s %s contiguous %s", layer,
                              tuple(packed.shape), packed.dtype, packed.is_contiguous())
            return out

    def routing_op():
        op = original_routing()
        return _Placed(op) if (_S.on and _on("DMOE8_W2B")) else op

    mlp._routing_op = routing_op

    original_forward = ex.forward

    def forward(hidden_states, topk_scores, topk_ids, post_expert_norm, packed_topk_ids=None, *, ar_workspace=None):
        rec = _S.placed.pop(layer, None)
        if rec is None or packed_topk_ids is None:
            if _S.installed and packed_topk_ids is not None and _on("DMOE8_W2B_TUNE", "1") and _tuning():
                _tune_window(ex, layer, hidden_states, topk_ids.shape[1], packed_topk_ids)
            return original_forward(hidden_states, topk_scores, topk_ids, post_expert_norm,
                                    packed_topk_ids=packed_topk_ids, ar_workspace=ar_workspace)
        out = _window_forward(ex, layer, hidden_states, topk_ids.shape[1], packed_topk_ids, post_expert_norm,
                              ar_workspace)
        mode, orig = rec
        if orig is not None:
            ref = original_forward(hidden_states, topk_scores, topk_ids, post_expert_norm, packed_topk_ids=orig,
                                   ar_workspace=ar_workspace)
            _accumulate(layer, out, ref)
        return out

    ex.forward = forward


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
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import _ROUTING_METHOD_UNUSED, _SWIGLU
    from sglang.srt.utils.triton_utils import next_power_of_2

    pk = packed.clone()
    _place(pk, 0, None, census=_S.census_tune)
    w13, w2 = _S.win[layer]
    t = int(hidden_states.shape[0])
    trtllm_bf16_routed_moe(
        topk_ids=pk, hidden_states=hidden_states, gemm1_weights=w13, gemm2_weights=w2, num_experts=EXPERTS,
        top_k=top_k, n_group=None, topk_group=None, intermediate_size=ex.intermediate_size, local_expert_offset=0,
        local_num_experts=WINDOW, routed_scaling_factor=1.0, routing_method_type=_ROUTING_METHOD_UNUSED,
        do_finalize=False, tune_max_num_tokens=next_power_of_2(t), activation_type=_SWIGLU)
    _log_once(("tune", t, layer), "W2-BF16 window call tuned at T=%d (tune_max %d) layer %d rank %d (build %s)", t,
              next_power_of_2(t), layer, _S.rank, BUILD)


def _place(packed, mode, slot, census=None):
    rwp = _S.rwp
    import triton

    n = packed.numel()
    slots = max(16, triton.next_power_of_2(n))
    rwp._rwp_place_kernel[(1,)](
        packed, _S.mode1 if mode else _S.mode0, _S.census[slot, mode] if census is None else census, _S.rank, n,
        SLOTS=slots, EXPERTS=EXPERTS, RANKS=RANKS, BLOCK=BLOCK, CENSUS=_on("DMOE8_CENSUS", "1"),
        num_warps=4 if slots <= 256 else 8,
    )


def _window_forward(ex, layer, hidden_states, top_k, packed, post_expert_norm, ar_workspace):
    """``MuseSpark1xBf16Experts._forward_trtllm`` over the 64-expert window (offset 0) with the placed packed ids."""
    import torch
    from flashinfer.fused_moe import trtllm_bf16_routed_moe
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import _ROUTING_METHOD_UNUSED, _SWIGLU
    from sglang.srt.utils.triton_utils import next_power_of_2

    w13, w2 = _S.win[layer]
    num_tokens = hidden_states.shape[0]
    gemm2_out, expert_weights, e2p = trtllm_bf16_routed_moe(
        topk_ids=packed,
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
        tune_max_num_tokens=next_power_of_2(num_tokens),
        activation_type=_SWIGLU,
    )[:3]
    if ex._finalize_op is None:
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import finalize_with_post_expert_norm

        output = finalize_with_post_expert_norm(
            gemm2_out=gemm2_out, expert_weights=expert_weights, expanded_idx_to_permuted_idx=e2p,
            num_tokens=num_tokens, hidden_size=ex.expert_hidden_size, top_k=top_k,
            post_expert_norm=post_expert_norm, out_dtype=hidden_states.dtype)
        if ar_workspace is not None:
            torch.distributed.all_reduce(output, group=ar_workspace.group)
        return output
    output = torch.empty(num_tokens, ex.expert_hidden_size, dtype=torch.bfloat16, device=gemm2_out.device)
    ex._finalize_op(gemm2_output=gemm2_out, expert_weights=expert_weights, expanded_idx_to_permuted_idx=e2p,
                    rms_norm_weight=ex._post_expert_norm_weight, output=output, ar_workspace=ar_workspace)
    return output.to(hidden_states.dtype)


def _accumulate(layer, out, ref):
    import torch

    i = _slot(layer)
    d = out.float() - ref.float()
    r = ref.float()
    e = _S.err[i]
    e[0] += d.pow(2).sum()
    e[1] += r.pow(2).sum()
    e[2] = torch.maximum(e[2], d.abs().max())
    e[3] = torch.maximum(e[3], r.abs().max())
    e[4] += 1
    e[5] += (out.view(torch.int16) != ref.view(torch.int16)).sum().float()
    _S.n_check += 1
    if _S.n_check % 20 == 1:
        _S.err_host.copy_(_S.err, non_blocking=True)


# ------------------------------------------------------------------------------------------------ hooks
def _arm_around(original, forward_batch, ran, num_tokens):
    out = original(forward_batch, ran, num_tokens)
    lo, hi = _rows()
    try:
        _S.on = bool(_S.installed and forward_batch is not None
                     and forward_batch.forward_mode.is_target_verify() and lo <= int(num_tokens) <= hi)
    except Exception:  # noqa: BLE001
        _S.on = False
    if not _S.on:
        _S.placed.clear()
    return out


def _install_around(original, layers, rank):
    out = original(layers, rank)
    if not (_on("DMOE8_W2B") or _on("DMOE8_W2B_PRE")):
        logger.warning("dmoe8: W2-BF16 not installed (DMOE8_W2B / DMOE8_W2B_PRE unset at install), build %s", BUILD)
        return out
    import sys

    _S.rwp = sys.modules.get(_RWP_MOD) or next(
        (m for n, m in sys.modules.items() if n.endswith(".verify_mk.rwp") and hasattr(m, "_rwp_place_kernel")), None)
    mlps = {l: layers[l].sgl_layer.mlp for l in BF16_LAYERS}
    _S.rank = int(rank)
    if _S.rwp is None or not hasattr(_S.rwp, "_rwp_place_kernel"):
        logger.warning("dmoe8: W2-BF16 refused on rank %d: no verify_mk rwp module with _rwp_place_kernel", rank)
        return out
    if _fill(mlps, int(rank)):
        for l, mlp in mlps.items():
            _hook_layer(mlp, l)
        # The replay hook (_execute_around) is registered through HookRegistry at register() and is a pass-through
        # until this flag is set, so it starts counting from the same replay the former direct patch did.
        _S.installed = True
        threading.Thread(target=_watch, name="dmoe8-w2b", daemon=True).start()
        logger.warning("dmoe8: W2-BF16 installed on rank %d: layers 0,61, rows %s, build %s", rank, _rows(), BUILD)
    return out


_EXECUTE_TARGET = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.execute"


def _execute_around(original, self, forward_batch, *args, **kwargs):
    """Decode-graph replay entry (main thread, between steps, never inside a capture): every COPY_EVERY replays,
    enqueue the census / check counters' copy into pinned host memory (non-blocking). The watcher makes no CUDA call.

    AROUND hook on ``DecodeCudaGraphRunner.execute``; a pass-through until ``_install_around`` installed the stacks
    on this rank (the former direct patch was only applied at that point)."""
    if _S.installed:
        import torch

        if not torch.cuda.is_current_stream_capturing():
            _S.replays += 1
            if _S.replays % COPY_EVERY == 0:
                _S.census_host.copy_(_S.census, non_blocking=True)
                _S.err_host.copy_(_S.err, non_blocking=True)
    return original(self, forward_batch, *args, **kwargs)


def _watch():
    every = float(os.environ.get("DMOE8_CENSUS_S", "") or 10)
    last = _S.census_host.clone()
    last_e = None
    while True:
        time.sleep(every)
        try:
            host = _S.census_host.clone()
            d = (host - last).tolist()
            last = host
            parts = []
            for i, l in enumerate(BF16_LAYERS):
                for m in (1, 0):
                    q = d[i][m]
                    c = q[0]
                    if c > 0:
                        parts.append(f"L{l} mode {m} calls {c} distinct {q[1] / c:.2f} max_load(w1) {q[2] / c:.3f} "
                                     f"max_balanced {q[3] / c:.3f} max_placed(w2) {q[4] / c:.3f}")
            if parts:
                logger.warning("dmoe8: census rank %d (per layer call, last %.0f s): %s", _S.rank, every,
                               " | ".join(parts))
            e = _S.err_host.clone()
            if float(e[:, 4].sum()) > 0 and (last_e is None or not bool((e == last_e).all())):
                last_e = e
                ps = []
                for i, l in enumerate(BF16_LAYERS):
                    if e[i, 4] > 0:
                        rel = (float(e[i, 0]) / max(float(e[i, 1]), 1e-30)) ** 0.5
                        ps.append(f"L{l} calls {int(e[i, 4])} rel_l2 {rel:.3e} max_abs_err {float(e[i, 2]):.3e} "
                                  f"max_abs_ref {float(e[i, 3]):.3e} elems_ne {int(e[i, 5])}")
                logger.warning("dmoe8: check rank %d vs stock (cumulative): %s", _S.rank, " | ".join(ps))
        except Exception:  # noqa: BLE001  (never take the server down from the watcher)
            logger.exception("dmoe8: watcher")
            time.sleep(5)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(f"{_RWP_MOD}.install", _install_around, HookType.AROUND)
    HookRegistry.register(f"{_RWP_MOD}.arm", _arm_around, HookType.AROUND)
    HookRegistry.register(_EXECUTE_TARGET, _execute_around, HookType.AROUND)
    logger.warning("dmoe8 plugin %s loaded (build %s): W2-BF16 RWP ring for BF16 layers 0/61 (W2B %s pre %d rows %s "
                   "mode %s check %d)", VERSION, BUILD, os.environ.get("DMOE8_W2B", "0"), int(_on("DMOE8_W2B_PRE")),
                   _rows(), os.environ.get("DMOE8_W2B_MODE", "1"), int(_on("DMOE8_W2B_CHECK")))
