# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot ``ctx_proj_prefill_shard`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``). The hooks
register at plugin load and pass through unless ``gate.on`` says the slot runs; the slot then runs from one extend row
up.

On a sequence-parallel prefill pass (``--enable-layernorm-sp``; ``layernorm_sp.runs_sp``), every tensor-parallel rank
holds the target's DFLASH taps for its own rows only. SGLang's Muse Spark causal-LM wrapper packs them
(``[rows / tp, 5 x hidden]``) and all-gathers them to every rank (``layernorm_sp.sp_exit_gather``), so that the DFLASH
worker can run the draft's context projection (``DFlashDraftModel.project_target_hidden``: the ``fc`` GEMM, then
``hidden_norm``) on all rows on every rank.

With this component, that exit runs the ``fc`` GEMM on the rank's own rows and all-gathers its result (``[rows / tp,
hidden]``, five times fewer bytes than the taps) on the same group with the same call; the worker's
``project_target_hidden`` call on that tensor then applies only ``hidden_norm``, the stock call on the same values.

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

Engaged only for the call it is meant for: inside a DFLASH target forward with full hidden capture on an extend batch
(marked by the target worker hook), the first ``sp_exit_gather`` call whose input is 2-D, ``bf16``, contiguous, CUDA,
as wide as the draft ``fc`` input, with the pass's token count at least the batch's extend token count (rows past it
are the trailing padding of the forward's token dimension: the attention tensor-parallel alignment and the token
buckets of the prefill pass; the consumer drops them before it projects, so both forms are compared and served on the
leading extend rows), outside compilation, for an eligible draft (``DFlashDraftModel``'s own projection, an unquantized
``torch.nn.Linear`` without bias). A pass with fewer rows than the extend count runs stock. Everything else calls
the stock function. The marked forward is an eager extend: the
exit hook raises if it finds itself inside CUDA-graph capture. The projection hook takes only the tensor the exit
returned on that pass (or a leading-row view of it); any other projected-width tensor is refused loudly. Replicated
(non-SP) passes never reach the exit and run stock. A library error in the first-pass check keeps the check's
collective sequence (that rank votes 0, the class stays stock).

Stream use: the current stream only (no new streams, events or cross-stream edges); the gather is the stock group's
``all_gather_into_tensor``.
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import weakref

import torch

from . import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    # muse_gfx95_like: dflash.py imports it from speculative/dflash_candidate_topk.py (sgl-project/sglang#55936);
    # _muse_gfx95_like before that
    "srt/models/dflash.py": ("DFlashDraftModel", "muse_gfx95_like|_muse_gfx95_like"),
    "srt/runtime_context.py": ("get_parallel", "get_exec"),
    "srt/model_executor/forward_batch_info.py": ("CaptureHiddenMode",),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
}


logger = logging.getLogger(__name__)

NAME = "ctx_proj_prefill_shard"
TARGET_INIT = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.__init__"
TARGET_FWD = "sglang.srt.managers.tp_worker.TpModelWorker.forward_batch_generation"
TARGET_GATHER = "sglang.srt.layers.layernorm_sp.sp_exit_gather"
TARGET_PROJ = "sglang.srt.models.dflash.DFlashDraftModel.project_target_hidden"

# sha256 of the SGLang sources whose call order this component relies on: the worker's extend branch (target forward
# with full capture, then the projection of logits_output.hidden_states), the target worker's forward signature, the
# Muse Spark wrapper (pack, then sp_exit_gather of the taps on an SP pass, then the logits processor), the SP exit
# gather, the logits processor's full-capture store, the taps packer and the draft's projection.
# Second entries, SGLang daba845f: same order and calls (sp_exit_gather now gathers through all_gather_token_rows, the
# same all_gather_into_tensor on the TP group, trimmed to num_tokens; runs_sp also takes the pass's token count); the
# draft's projection may split fc over the TP group (fc_tp_columns), which _eligible_draft leaves to SGLang.
PINS = {
    "sglang/srt/speculative/dflash_worker_v2.py": (
        "8f82de8d666f81f3c1aa43dc651006f4182ff58593fdfe4eea28c5ee2a14bfc0",
        "b074b893d98ea786cb3d3ad3a50e67b7905ac3852094baec208df37d92fe5779",
        # SGLang 11249fb5: Domino-corrector and Gemma-4 additions only, all behind draft_model.corrector (None for a
        # DFlash2 draft); the append helpers run in draft_model_scope() (no read of this path depends on it)
        "188d567e5f709733f83b102c974b09d68ec924aa0abe2d67d95c970e239d12ee",
        # SGLang 51d9f3de: verify / projection / fused KV append unchanged; adds the DFlash2 fused selection (draft step)
        "337482adadd8af0693957f400c48e2a8b7e47d0694aa8123a39956933f347913",
    ),
    "sglang/srt/managers/tp_worker.py": (
        "3668a19cd3f6d5e923cd4620dd32e880dc9006411402b3c95c648566a8a377e3",
        "d561fa32a3d9f0d2ab3ca0c7aaf775cb3ba9e3860c188d12967480e5c35c6909",
        # SGLang 11249fb5: same signature and verify early return; _delays_sample replaced by _samples_behind_barrier
        # (sampling after the forward)
        "f61498762ac1ec44d5ed8bcd1fe701c0f8699c2d857dc11b6a3c2ebfc333e109",
    ),
    "sglang/srt/models/muse_spark.py": (
        "8bafbb8802fb0d9f81c190e87b9012fca546182be08bef6c8b3db814d27bfe19",
        "46b8e36a4df2a02d806c1b2a4de107aeb080d776c8cf3f967b708cb4db3db7fc",
        # SGLang 11249fb5 with MuseSpark1xAttention.gated_attention split out of the attention forward: wrapper
        # unchanged off Hopper (pack, then sp_exit_gather); the taps packer, prefill tail and rows_out run only with the
        # Hopper kernels
        "ac0dba7800b1ca35081a28e46aa8d9b31ccf02ceb7add0dcc9b6135201b7d05b",
        # SGLang 51d9f3de: wrapper unchanged; post_load_weights keeps layer 0's input-norm weight in FP32 off Hopper
        "fab40eb82f1722dd0dbf8c768a4a901f7fc17e6e880b5669ec0b659245d45541",
    ),
    "sglang/srt/layers/layernorm_sp.py": (
        "bc814d983b945e5bdd41db436966eb4b3fee4c410bb1dcccfc98857d4b026bda",
        "9010cd91a3ddf67e53d8a576054f4bb995936e0d5af29e84107f11ab2f258fbd",
        # SGLang 11249fb5: sp_exit_gather / runs_sp unchanged; SP turns on by default only on Hopper, the SP matmuls
        # gain Hopper-only paths
        "6225aace9a7268cde4957c76375b486deb1c3496438312a423888f1d53c188d4",
    ),
    "sglang/srt/layers/logits_processor.py": (
        "3558330bccf3ea0e46aabdaa0dee6ae7daf294c8e15b9a4e9744dab6883c4398",
        "d3ca1941caae5bba5894a05c10e2a7a9ca0d635686f7321b6fa8e9549a541ccc",
        # SGLang 11249fb5: forward and the full-capture store unchanged; deferred_argmax gains a Hopper-only row gather
        "340225e9a61aa4b3d230d65bd509854280b9d394c67556dc0a4aa7b1d49dc5d1",
        # SGLang 51d9f3de: the aiter lm_head flag reads use_aiter() (ROCm only)
        "f1a09f447ffe3917834fd41870ca6316eb692365a100a2641abee1e878e83556",
    ),
    "sglang/srt/layers/aux_hidden_states.py": (
        "1c0b2055a5bfef2b06096ffac1fdea073cf471f0c48ccd3b4ab577118facae92",
        "29d2f3c202a8e870d1ff230462c32dc17703ecd935730982fc4e4068ccab06b7",
    ),
    "sglang/srt/models/dflash.py": (
        "b7b541368cbbb072a679d08ba5bf0f952f4a43f02b6c078562b2ea7a9ddfd01b",
        "34caa778612fb687c067a3bcdd0d80c5fbef988a9057ddeb133ddd5b5d35fed6",
        # SGLang 11249fb5: project_target_hidden unchanged; adds the Domino corrector, DFlash2DominoDraftModel and a
        # replicated (Gemma-4) head in candidate_topk
        "e4c457ec5d99e068c7fdf8be828e749ca5de091c0a60cc98ec546ba12393798f",
        # SGLang 51d9f3de: replicated-fc projection unchanged (a TP-split fc steps aside); candidate top-k moved out
        "4bb8aec43b17d702116a82f981c6f90c6ee1101330dfed85d125db6c17766d6f",
    ),
}

CACHE_MAX = 8192  # row counts whose agreed decision is cached (oldest dropped first)

_tls = (
    threading.local()
)  # .ctx = (draft model, expected token count) while a marked target forward runs
_workers: weakref.WeakValueDictionary[int, object] = weakref.WeakValueDictionary()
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


def pins_match() -> tuple[bool, str]:
    for rel, want in PINS.items():
        if not bed.pinned(rel, want):
            return False, f"{rel} differs from the pinned revision"
    return True, "ok"


def _eligible_draft(dm) -> bool:
    import sglang.srt.models.dflash as dflash
    from sglang.srt.models.dflash import DFlashDraftModel

    if (
        not isinstance(dm, DFlashDraftModel)
        or type(dm).project_target_hidden is not DFlashDraftModel.project_target_hidden
        # the stock projection is the full fc GEMM only: not a TP-split fc or the sharded gfx95 projection
        or getattr(dm, "fc_tp_columns", None) is not None
        or (
            getattr(dm, "shards_context_fc", False)
            and getattr(
                dflash, "muse_gfx95_like", getattr(dflash, "_muse_gfx95_like", False)
            )
        )
    ):
        return False
    return _eligible_fc(dm)


def _eligible_fc(dm) -> bool:
    fc = getattr(dm, "fc", None)
    return (
        type(fc) is torch.nn.Linear
        and fc.bias is None
        and not getattr(dm, "quantizable", True)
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


def _around_gather(original, hidden_states, *args, **kwargs):
    ctx = getattr(_tls, "ctx", None)
    if ctx is None:
        return original(hidden_states, *args, **kwargs)
    dm, expected = ctx
    fc = dm.fc
    if not (
        isinstance(hidden_states, torch.Tensor)
        and hidden_states.ndim == 2
        and hidden_states.shape[1] == fc.in_features
    ):
        return original(
            hidden_states, *args, **kwargs
        )  # another exit (e.g. the routed-expert ids): not ours
    _tls.ctx = None  # one taps exit per marked forward
    num_tokens = kwargs.get("num_tokens", args[0] if len(args) == 1 else None)
    if len(args) + len(kwargs) != 1 or num_tokens is None:
        return _step_aside(original, "call form", hidden_states, *args, **kwargs)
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


def _around_proj(original, draft_model, target_hidden):
    pend = _pending.pop(id(draft_model), None)
    if pend is None:
        return original(draft_model, target_hidden)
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
        return draft_model.hidden_norm(target_hidden)
    raise RuntimeError(
        f"{NAME}: the projection was called on another tensor than the one this pass handed out "
        f"({tuple(getattr(target_hidden, 'shape', ()))} vs {tuple(pend.shape)})"
    )


def _after_init(result, worker, *args, **kwargs):
    tw = getattr(worker, "_target_worker", None)
    if tw is not None:
        _workers[id(tw)] = worker
    return result


def _encoder_swa_replay():
    """The server's encoder SWA bounded-replay setting (True / False), or None when it cannot be read."""
    try:
        from sglang.srt.runtime_context import get_exec

        return bool(
            getattr(get_exec().features, "enable_encoder_swa_bounded_replay", False)
        )
    except Exception:  # noqa: BLE001
        return None


def _expected_tokens(batch):
    lens = getattr(batch, "extend_lens", None)
    if not isinstance(lens, (list, tuple)) or not lens:
        return None
    return int(sum(lens))


def _around_fwd(original, target_worker, *args, **kwargs):
    if not _on():
        return original(target_worker, *args, **kwargs)
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

    worker = _workers.get(id(target_worker))
    batch = args[0] if args else kwargs.get("batch")
    if (
        worker is None
        or kwargs.get("is_verify", False)
        or kwargs.get("capture_hidden_mode") != CaptureHiddenMode.FULL
        or batch is None
        or not batch.forward_mode.is_extend()
        or batch.forward_mode.is_idle()
    ):
        return original(target_worker, *args, **kwargs)
    dm = getattr(worker, "draft_model", None)
    if _pending.pop(id(dm), None) is not None:
        bed.count(NAME, "drop:stale handout")
    expected = _expected_tokens(batch)
    if dm is None or not _eligible_draft(dm) or expected is None:
        bed.count(NAME, "stock:not eligible")
        return original(target_worker, *args, **kwargs)
    replay = _encoder_swa_replay()
    if replay is not False:
        # the replay fold drops rows of the captured taps; an unreadable setting counts as on
        bed.count(
            NAME,
            "stock:encoder swa replay" if replay else "stock:exec config unreadable",
        )
        return original(target_worker, *args, **kwargs)
    _tls.ctx = (dm, expected)
    try:
        return original(target_worker, *args, **kwargs)
    finally:
        if getattr(_tls, "ctx", None) is not None:
            bed.count(
                NAME, "stock:no sp exit"
            )  # a replicated pass (not sequence-parallel): stock projection
        _tls.ctx = None


def register() -> bool:
    """The hooks register wherever the SGLang sources match the pins; returns False: nothing runs before the flag's
    build decides."""
    global HOOK_REFUSAL
    ok, why = pins_match()
    if not ok:
        HOOK_REFUSAL = why
        return False
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def gather_hook(original, *args, **kwargs):
        if not args:
            return original(*args, **kwargs)
        return _around_gather(original, *args, **kwargs)

    def proj_hook(original, *args, **kwargs):
        if kwargs or len(args) != 2:
            return original(*args, **kwargs)
        return _around_proj(original, *args)

    HookRegistry.register(TARGET_INIT, _after_init, HookType.AFTER)
    HookRegistry.register(TARGET_FWD, _around_fwd, HookType.AROUND)
    HookRegistry.register(TARGET_GATHER, gather_hook, HookType.AROUND)
    HookRegistry.register(TARGET_PROJ, proj_hook, HookType.AROUND)
    HOOK_REFUSAL = ""
    return False
