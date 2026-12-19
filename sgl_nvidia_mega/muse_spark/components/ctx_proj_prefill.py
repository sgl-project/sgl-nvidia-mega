# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot ``ctx_proj_prefill_shard`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``). The hooks
register at plugin load and pass through unless ``gate.on`` says the slot runs; the slot then runs from one extend row
up.

On a sequence-parallel prefill pass (``--enable-layernorm-sp``; ``layernorm_sp.runs_sp``), every tensor-parallel rank
holds the target's DFLASH taps for its own rows only. SGLang's Muse Spark causal-LM wrapper packs them
(``[rows / tp, 5 x hidden]``) and all-gathers them to every rank (``MuseSparkTextForCausalLM.exit_gather_taps``), so
that the DFLASH worker can run the draft's context projection (``DFlashWorkerV2.project_context``: the draft's
``project_target_hidden``, the ``fc`` GEMM, then ``hidden_norm``) on all rows on every rank.

With this component, that exit runs the ``fc`` GEMM on the rank's own rows and all-gathers its result (``[rows / tp,
hidden]``, five times fewer bytes than the taps) on the same group with the same call; the worker's
``project_context`` call on that tensor then applies only ``hidden_norm``, the stock call on the same values.

Equality with the stock projection. Each row of the stock ``fc`` output is the reduction over the input features in
the order the library's configuration for the full shape fixes: its split of the reduction dimension and the reduction
of the split parts. The rank's GEMM runs through ``ctx_proj_lt`` with a configuration for its own shape that keeps the
full shape's split count and reduction scheme (the heuristic's first pick for the local shape with those two values put
in), on a workspace of its own. That this gives the same bits is not assumed: a class of passes (the full shape's
complete configuration at that row count, the local configuration, the group width) is engaged only after a check on
the first pass of that class, on every rank: that pass runs the stock gather, the stock ``fc`` on the gathered taps and the sharded
form, compares them bit for bit, agrees the verdict over the group (minimum), and RETURNS the stock gather (the worker
then projects as stock). Later passes of a verified class run the sharded form; a class that failed stays stock.

Every rank must take the same form on a pass (the two forms issue different collectives), so the decision for a row
count is agreed over the group once (host collective on the group's CPU communicator) and cached: the class key must
be equal on every rank and verified on every rank.

Engaged only for the call it is meant for: the first taps exit of a DFLASH extend round (the worker's round view,
``DFlashRoundView``, says ``extend`` and gives the batch's extend token count), whose input is 2-D, ``bf16``,
contiguous, CUDA, as wide as the draft ``fc`` input, with the pass's token count at least the batch's extend token
count (rows past it are the trailing padding of the forward's token dimension: the attention tensor-parallel alignment
and the token buckets of the prefill pass; the consumer drops them before it projects, so both forms are compared and
served on the leading extend rows), outside compilation, for an eligible draft (its own local projection,
``DFlashDraftModel.projection_is_local``, an unquantized ``torch.nn.Linear`` without bias). The worker is the one
whose ``project_context`` this process has run, so the extend rounds before the first projection run stock on every
rank. A pass with fewer rows than the extend count runs stock. Everything else calls the stock function. The extend
forward is eager: the exit hook raises if it finds itself inside CUDA-graph capture. The projection hook takes only the
tensor the exit returned on that pass (or a leading-row view of it); any other projected-width tensor is refused loudly. Replicated
(non-SP) passes never reach the exit and run stock. A library error in the first-pass check keeps the check's
collective sequence (that rank votes 0, the class stays stock).

Stream use: the current stream only (no new streams, events or cross-stream edges); the gather is the stock group's
``all_gather_into_tensor``.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import math
import threading
import weakref

import torch

from . import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/models/dflash.py": (
        "DFlashDraftModel",
        "projection_is_local",
        "hidden_norm",
        "fc",
        "quantizable",
    ),
    "srt/models/muse_spark.py": (
        "MuseSparkTextForCausalLM",
        "exit_gather_taps",
        "exit_gather_taps(num_tokens)",
    ),
    "srt/speculative/dflash_worker_v2.py": (
        "DFlashWorkerV2",
        "project_context",
        "draft_model",
    ),
    "srt/kernel_plugins/nvidia/dflash_binding.py": (
        "DFlashBinding",
        "round_view",
        "phase",
        "num_extend_tokens",
    ),
    "srt/arg_groups/fields/exec_.py": ("enable_encoder_swa_bounded_replay",),
    "srt/runtime_context.py": ("get_parallel", "get_exec"),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
}


logger = logging.getLogger(__name__)

NAME = "ctx_proj_prefill_shard"
TARGET_GATHER = "sglang.srt.models.muse_spark.MuseSparkTextForCausalLM.exit_gather_taps"
TARGET_PROJ = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.project_context"

CACHE_MAX = 8192  # row counts whose agreed decision is cached (oldest dropped first)

_state: dict = {
    "worker": None,  # weakref to the DFLASH worker whose project_context this process ran
    "view": None,  # the round view whose taps exit this component already took (one per round)
}
_pending: dict = {}  # id(draft model) -> the projected rows handed out on this pass (pre-norm, [tokens, hidden])
_plans: dict = {}  # (device, rows, width) -> plan dict or None (library rejected / no configuration)
_decisions: dict = {}  # (device, projected rows, local rows, width) -> agreed engage decision (bool)
_verdicts: dict = {}  # class key -> agreed verdict of the first-pass check (bool)
_ws: dict = {}  # device index -> workspace of this component (current stream only)
_lock = threading.Lock()


# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark import gate

    return gate.on(NAME)


def _eligible_draft(dm) -> bool:
    from sglang.srt.models.dflash import DFlashDraftModel

    # the stock projection is the draft's own full fc GEMM only: not a TP-split fc or the sharded gfx95 projection
    return (
        isinstance(dm, DFlashDraftModel)
        and dm.projection_is_local()
        and _eligible_fc(dm)
    )


def _eligible_fc(dm) -> bool:
    fc = dm.fc
    return (
        type(fc) is torch.nn.Linear
        and fc.bias is None
        and not dm.quantizable
        and fc.weight.dtype == torch.bfloat16
        and fc.weight.is_contiguous()
    )


def _cache_put(d: dict, key, value) -> None:
    if len(d) >= CACHE_MAX:
        d.pop(next(iter(d)))
    d[key] = value


def _workspace(device: torch.device, nbytes: int) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _ws.get(idx)
    if buf is None or buf.numel() < nbytes:
        buf = torch.empty(max(nbytes, 256), dtype=torch.uint8, device=device)
        _ws[idx] = buf
    return buf


def plan(device: torch.device, rows: int, local_rows: int, n: int, k: int):
    """The local GEMM for a pass of ``rows`` tokens, ``local_rows`` of them on this rank (padded share): {algo, ws,
    key} with ``key`` = (full split count, full reduction scheme, local configuration), or None (no configuration)."""
    ck = (device.index, rows, local_rows)
    if ck in _plans:
        return _plans[ck]
    from . import ctx_proj_lt as lt

    out = None
    full = lt.full_shape_algo(device, rows, n, k)
    if full is not None:
        fcfg = lt.config(full)
        cands = lt.slice_candidates(device, full, local_rows, n, k, count=1)
        if cands:
            algo, ws = cands[0]
            # class key: the full pick's complete descriptor and the local configuration's (all nine config values)
            out = {
                "algo": algo,
                "ws": ws,
                "key": (tuple(int(v) for v in fcfg), tuple(lt.config(algo))),
            }
    _cache_put(_plans, ck, out)
    return out


def _key_hash(key) -> int:
    return int.from_bytes(
        hashlib.sha256(repr(key).encode()).digest()[:7], "little"
    )  # fits int64 (MIN of +/-)


def _agree(group, values: list) -> list:
    """Elementwise minimum over the group (host collective on its CPU communicator)."""
    t = torch.tensor(values, dtype=torch.int64)
    torch.distributed.all_reduce(
        t, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    return [int(v) for v in t.tolist()]


def _local_fc(p: dict, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    from . import ctx_proj_lt as lt

    return lt.run_slice(p["algo"], x, weight, workspace=_workspace(x.device, p["ws"]))


def _row_form(
    group, p: dict, taps: torch.Tensor, weight: torch.Tensor, rows: int
) -> torch.Tensor:
    local = _local_fc(p, taps, weight)
    out = local.new_empty((local.shape[0] * group.world_size, local.shape[1]))
    group.all_gather_into_tensor(out, local)
    return out[:rows]


def _step_aside(original, why: str, *args, **kwargs):
    bed.count(NAME, "stock:" + why)
    return original(*args, **kwargs)


def _extend_round():
    """(draft model, the round's extend token count) for a DFLASH extend round's first taps exit, or None."""
    ref = _state["worker"]
    worker = None if ref is None else ref()
    if worker is None:
        return None
    from sglang.srt.kernel_plugins.nvidia.dflash_binding import DFlashBinding

    view = DFlashBinding(worker, frozenset()).round_view()
    if view is None or view.phase != "extend" or view is _state["view"]:
        return None
    _state["view"] = view  # one taps exit per extend round
    dm = worker.draft_model
    if _pending.pop(id(dm), None) is not None:
        bed.count(NAME, "drop:stale handout")
    if not _eligible_draft(dm):
        bed.count(NAME, "stock:not eligible")
        return None
    from sglang.srt.runtime_context import get_exec

    if get_exec().features.enable_encoder_swa_bounded_replay:
        # the replay fold drops rows of the captured taps
        bed.count(NAME, "stock:encoder swa replay")
        return None
    return dm, view.num_extend_tokens


def _around_gather(original, model, hidden_states, *, num_tokens):
    def stock(why=None):
        if why is not None:
            bed.count(NAME, "stock:" + why)
        return original(model, hidden_states, num_tokens=num_tokens)

    if not _on():
        return stock()
    ctx = _extend_round()
    if ctx is None:
        return stock()
    dm, expected = ctx
    fc = dm.fc
    if not (
        isinstance(hidden_states, torch.Tensor)
        and hidden_states.ndim == 2
        and hidden_states.shape[1] == fc.in_features
    ):
        return stock("taps width")
    args, kwargs = (), {"num_tokens": num_tokens}
    original = functools.partial(original, model)
    if torch.cuda.is_current_stream_capturing():
        # the marked forward is an eager extend: a capture here breaks this component's contract
        raise RuntimeError(
            f"{NAME}: the SP exit of a marked DFLASH extend runs inside CUDA-graph capture"
        )
    if torch.compiler.is_compiling():
        return _step_aside(original, "compiling", hidden_states, *args, **kwargs)
    if not (
        hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
    ):
        return _step_aside(original, "taps layout", hidden_states, *args, **kwargs)
    rows = int(num_tokens)
    if (
        rows < expected
    ):  # fewer rows than the batch's extend tokens: not a padded pass of this batch
        return _step_aside(original, "padded rows", hidden_states, *args, **kwargs)
    if expected < 1:
        return _step_aside(original, "below min rows", hidden_states, *args, **kwargs)
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    w = group.world_size
    local_rows = int(hidden_states.shape[0])
    if w < 2 or local_rows * w < rows or local_rows != math.ceil(rows / w):
        return _step_aside(original, "shape", hidden_states, *args, **kwargs)
    # Rows past ``expected`` are trailing padding of the forward's token dimension (attention-TP alignment and token
    # buckets); the stock consumer drops them before it projects (the DFLASH worker trims the captured rows to its cache
    # locations), so the stock GEMM it runs has ``expected`` rows: the full shape of the plan, the reference of the
    # first-pass check and the rows compared are the leading ``expected`` rows; the local GEMM covers this rank's
    # ceil(rows / w) rows as for any SP pass (pad rows are computed, never read).
    device = hidden_states.device
    dk = (device.index, expected, local_rows, w)
    engage = _decisions.get(dk)
    try:
        p = plan(device, expected, local_rows, fc.out_features, fc.in_features)
    except Exception as e:  # noqa: BLE001 - no configuration on this rank: the agreement below keeps every rank stock
        bed.count(NAME, f"plan error: {type(e).__name__}")
        p = None
    if engage is None:
        key = None if p is None else (p["key"], w)
        h = 0 if key is None else _key_hash(key)
        verified = 1 if (key is not None and _verdicts.get(key) is True) else 0
        failed = 1 if (key is not None and _verdicts.get(key) is False) else 0
        lo, neg_hi, all_verified, none_failed, all_planned = _agree(
            group, [h, -h, verified, 1 - failed, 1 if p is not None else 0]
        )
        same = lo == -neg_hi and all_planned == 1
        if same and all_verified == 1:
            engage = True
        elif same and none_failed == 1 and key is not None and key not in _verdicts:
            return _check_pass(
                original,
                group,
                dm,
                p,
                key,
                hidden_states,
                expected,
                rows,
                w,
                *args,
                **kwargs,
            )
        else:
            engage = False
            bed.count(
                NAME,
                "decide:stock " + ("classes differ" if not same else "class failed"),
            )
        _cache_put(_decisions, dk, engage)
    if not engage:
        return _step_aside(
            original, "class not verified", hidden_states, *args, **kwargs
        )
    out = _row_form(group, p, hidden_states, fc.weight, rows)
    _pending[id(dm)] = out
    bed.count(NAME, f"row:w{w}")
    if rows != expected:
        bed.count(
            NAME, f"pad:{rows - expected}"
        )  # INFO: an alignment-padded pass took the sharded form
    return out


def _check_pass(
    original, group, dm, p, key, hidden_states, expected, rows, w, *args, **kwargs
):
    """First pass of a class on every rank: stock gather + stock fc on the ``expected`` leading rows (the rows the stock
    consumer projects) vs the sharded form on the same rows, bit for bit; verdict agreed by minimum; returns the stock
    gather (the worker projects as stock on this pass)."""
    # Collective sequence, the same on every rank: the stock gather, the sharded form's gather, the host MIN. A library
    # error in this rank's GEMM keeps that sequence (zeros take the GEMM's place, the rank votes 0).
    gathered = original(hidden_states, *args, **kwargs)
    ref = torch.nn.functional.linear(gathered[:expected], dm.fc.weight)
    weight = dm.fc.weight
    try:
        local = _local_fc(p, hidden_states, weight)
        lib_ok = True
    except Exception as e:  # noqa: BLE001 - this rank votes 0; the collective sequence stays the same
        bed.count(NAME, f"plan error: check {type(e).__name__}")
        local = hidden_states.new_zeros((hidden_states.shape[0], weight.shape[0]))
        lib_ok = False
    got = local.new_empty((local.shape[0] * w, local.shape[1]))
    group.all_gather_into_tensor(got, local)
    got = got[:expected]
    ok = bool(
        lib_ok
        and ref.shape == got.shape
        and torch.equal(ref.view(torch.int16), got.view(torch.int16))
    )
    (agreed,) = _agree(group, [1 if ok else 0])
    _verdicts[key] = bool(agreed)
    bed.count(NAME, "check:" + ("verified" if agreed else "FAILED"))
    if rows != expected:
        bed.count(
            NAME, f"check:pad:{rows - expected}"
        )  # INFO: the class's first pass was an alignment-padded one
    if not agreed:
        logger.warning(
            "muse_vr_plugin: %s class %s FAILED its first-pass check (this rank bitwise=%s); that class "
            "stays stock",
            NAME,
            key,
            ok,
        )
    _report_classes()
    return gathered


def class_list_hash() -> str:
    """sha256 (16 hex) of the sorted (class key, verdict) list; equal on every rank by construction (agreed verdicts)."""
    items = sorted((repr(k), v) for k, v in _verdicts.items())
    return hashlib.sha256(repr(items).encode()).hexdigest()[:16]


def _report_classes() -> None:
    bed.report(
        NAME + ":classes",
        True,
        seen=len(_verdicts),
        verified=sum(1 for v in _verdicts.values() if v),
        failed=sum(1 for v in _verdicts.values() if not v),
        class_list_sha16=class_list_hash(),
        failed_keys=[repr(k) for k, v in _verdicts.items() if not v][:8],
    )


def _around_project_context(original, worker, target_hidden):
    if _state["worker"] is None or _state["worker"]() is not worker:
        _state["worker"] = weakref.ref(worker)
    pend = _pending.pop(id(worker.draft_model), None)
    if pend is None:
        return original(worker, target_hidden)
    if (
        isinstance(target_hidden, torch.Tensor)
        and target_hidden.dtype == pend.dtype
        and target_hidden.device == pend.device
        and target_hidden.ndim == 2
        and target_hidden.shape[1] == pend.shape[1]
        and target_hidden.stride() == pend.stride()
        and target_hidden.data_ptr() == pend.data_ptr()
        and target_hidden.shape[0] <= pend.shape[0]
    ):
        bed.count(NAME, "take")
        return worker.draft_model.hidden_norm(target_hidden)
    raise RuntimeError(
        f"{NAME}: the projection was called on another tensor than the one this pass handed out "
        f"({tuple(target_hidden.shape)} vs {tuple(pend.shape)})"
    )


def register() -> bool:
    """The hooks register under the flag; returns False: nothing runs before the flag's build decides."""
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def gather_hook(original, *args, **kwargs):
        if len(args) != 2 or set(kwargs) != {"num_tokens"}:
            return original(*args, **kwargs)
        return _around_gather(original, *args, **kwargs)

    def proj_hook(original, *args, **kwargs):
        if (
            kwargs
            or len(args) != 2
            or not isinstance(args[1], torch.Tensor)
            or not _on()
        ):
            return original(*args, **kwargs)
        return _around_project_context(original, *args)

    HookRegistry.register(TARGET_GATHER, gather_hook, HookType.AROUND)
    HookRegistry.register(TARGET_PROJ, proj_hook, HookType.AROUND)
    HOOK_REFUSAL = ""
    return False
