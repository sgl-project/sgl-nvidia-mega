# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot ``ctx_proj_overlap`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``). The hooks register at
plugin load and pass through unless ``gate.on`` says the slot runs.

After each target-verify forward, SGLang's DFLASH worker first verifies and samples (gather of the vocab-parallel
logits, accept/bonus selection) and only then projects the verify hidden states into the draft's context features
(``DFlashWorkerV2.project_context``: the draft's ``project_target_hidden``, the context ``fc`` GEMM and
``hidden_norm``) to write the draft KV cache. The projection reads only the verify hidden states, so this component
issues the draft's projection on a side CUDA stream as soon as the verify forward returns
(``DFlashWorkerV2.on_verify_hidden``), and hands its result to the worker's ``project_context`` call on the same
tensor, after making the worker's stream wait for it. The sampling path and the projection then run concurrently. The
projection is computed in full, by the same code on the same input, once per step (bit-identical result:
``tests/test_ctx_proj_overlap.py``). Only a draft whose projection is its own and local
(``DFlashDraftModel.projection_is_local``) is served.

Matching is strict: the next ``project_context`` call must pass the very tensor the verify returned (same storage,
shape, strides, dtype); any other call computes as stock, after the worker's stream has waited for the side work so the
verify buffers are never rewritten while it still reads them. Nothing runs inside CUDA-graph capture, nor when the
worker appends from its aux CUDA graph (the projection then never reaches ``project_context``).

Shard mode splits the work across the tensor-parallel ranks for the verify block of one request
(``speculative_num_draft_tokens`` rows; the block measured to gain from the sharded projection): the side stream
computes only this rank's slice of output columns, and the slices are gathered with SGLang's NVLink pull all-gather and
``hidden_norm`` is applied to the full row. The shard configuration and the gather planes are set up when the draft
model finishes loading (``DFlashDraftModel.post_load_weights``), collectively on every rank; a step only reads them. The
slice is computed with the full GEMM's split of the reduction (a column slice computed for its own shape may split the
reduction differently): ``ctx_proj_lt`` takes the cuBLASLt heuristic's
configuration for the full shape and lists slice configurations that keep its split count and reduction scheme (the
heuristic's picks for the slice shape with those two values put in, then the full configuration itself); the slice runs
on the side stream with a workspace of its own. When the draft model loads, a self-check compares, for the served
row count, every listed configuration's slice on the side stream with the same columns of PyTorch's full GEMM on two
input sets and times the equal ones on the side stream; the ranks agree (bitwise: minimum over the group; time: maximum
over the group) and keep, all with the same index, the bitwise configuration whose slowest rank is fastest. A row count
without such a configuration on some rank (or rejected by the library) runs the unsharded projection. Every rank takes
the same path for a block, so the gather (a collective) is issued on all of them or none. Larger blocks run the
unsharded projection on the side stream.

The gather and ``hidden_norm`` run on the side stream too, right after the slice GEMM, so the worker's call only waits
for finished work. The gather cannot share the group's communicator there: its barrier windows live on that
communicator's semaphores, which kernels on the worker's stream use at the same time (the verify records exchange, the
all-reduces), and two streams reserving windows on one semaphore can interleave differently on different ranks. So the
side gather runs on a communicator of its own with its own pull output: SGLang leases one shared symmetric workspace per
group, so the plane leases a workspace on a gloo group of its own over the same ranks, which no other consumer shares.
Same kernels on the same values: the result is bit-identical (tests/dist_ctx_proj_side_gather.py). The ranks agree on
the plane's availability (minimum over the group); without it the call gathers on the worker's stream.

The side stream also runs the next consumer's batched K/V projection of those rows: the worker writes the context K/V
into the draft cache through ``FusedKVMaterializeHelper.materialize``, which is ``project`` (one GEMM of the normalized
rows with every draft layer's stacked K/V weight) then ``materialize_projected`` (norm + RoPE, the per-layer writes).
The side stream calls the helper's own ``project`` on the rows it hands over, and the ``project`` hook returns that
product for the very tensor this component returned. Same call on the same rows: bit-identical cache rows
(tests/dist_ctx_proj_side_gather.py).

Lifetime invariant: ``hidden`` can be the verify graph's static output buffer, which the next verify replay overwrites.
The side stream's read of it is safe because ``take`` joins the side branch before that replay; the paths that skip the
projection (``_drop``) carry no rows today. Any future path that skips the projection with rows must join (or copy the
rows) before the next verify replay.
"""

from __future__ import annotations

import functools
import hashlib
import logging
from typing import NamedTuple

import torch

from . import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/distributed/*.py": ("get_tp_group",),
    "srt/distributed/device_communicators/vocab_gather.py": (
        "NVLinkVocabGather",
        "make_vocab_gather",
        "NcclVocabGather",
        "pull_out",
        "pull_mc_ptr",
        "comm",
    ),
    "srt/distributed/device_communicators/symm_workspace.py": (
        "WorkspaceRequest",
        "request_symm_workspace",
    ),
    "srt/speculative/spec_utils.py": ("draft_tp_context",),
    "srt/kernel_plugins/nvidia/dflash_binding.py": (
        "DFlashBinding",
        "pull",
        '"fused_kv_helper"',
        '"use_aux_graph"',
    ),
    "srt/speculative/dflash_worker_v2.py": (
        "DFlashWorkerV2",
        "on_verify_hidden",
        "on_verify_hidden(hidden_states)",
        "project_context",
        "draft_model",
        "draft_parallel_layout",
    ),
    "kernels/ops/speculative/fused_kv_materialize.py": (
        "FusedKVMaterializeHelper",
        "project",
    ),
    "srt/models/dflash.py": (
        "DFlashDraftModel",
        "projection_is_local",
        "project_target_hidden",
        "post_load_weights",
        "hidden_norm",
        "fc",
        "quantizable",
    ),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
    "kernels/ops/communication/nvlink_comm.py": ("all_gather_pull",),
}


logger = logging.getLogger(__name__)

NAME = "ctx_proj_overlap"
TARGET_VERIFY = (
    "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.on_verify_hidden"
)
TARGET_PROJ = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.project_context"
TARGET_KV = "sglang.kernels.ops.speculative.fused_kv_materialize.FusedKVMaterializeHelper.project"
TARGET_LOAD = "sglang.srt.models.dflash.DFlashDraftModel.post_load_weights"

# The largest verify block shard mode takes (its gather planes are sized for it); the pin table covers the one-request
# block within it
SHARD_MAX_ROWS = 384

_pending: dict = {}  # id(draft model) -> (key, result, event); result = projection, ("shard", local slice, group) or
# ("side", normalized projection, (helper, K/V projection) or None)
_gathers: dict = {}
_side_planes: dict = {}  # (id(group), width, dtype) -> _SidePlane or None
_shard_groups: dict = {}  # id(draft model) -> the group its load-time setup ran on (shard mode serves only that one)


class _SidePlane(NamedTuple):
    """A side gather plane and what keeps it alive: the dedicated communicator (``comm``), or, where SGLang leases
    symmetric workspaces, the plane's own gloo group (``group``) and its lease (``lease``)."""

    plane: object
    comm: object = None
    group: object = None
    lease: object = None


_kv_pre: dict = {}  # id(helper) -> (normalized rows handed to the worker, their K/V projection)
_streams: dict = {}
_pin_tables: dict = {}  # id(draft model) -> {row count: pinned configuration}, agreed by every rank


# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark import gate

    return gate.on(NAME)


@functools.lru_cache(maxsize=None)
def _one_request_rows() -> int:
    """The rows of a one-request verify block (the server's draft token count)."""
    from sgl_nvidia_mega.muse_spark import runtime

    return runtime.server_facts().draft_tokens


def _pin_rows(cap: int) -> list:
    """The row counts the pin table covers: the one-request block, when it is a multiple of 8 up to ``cap``."""
    return [m for m in range(8, cap + 1, 8) if m == _one_request_rows()]


def _key(t: torch.Tensor):
    return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    s = _streams.get(device)
    if s is None:
        s = _streams[device] = torch.cuda.Stream(device=device)
    return s


def _drop(dm_id: int) -> None:
    """Discard an unconsumed projection; the current stream waits for it so its inputs stay intact meanwhile."""
    p = _pending.pop(dm_id, None)
    if p is not None:
        torch.cuda.current_stream().wait_event(p[2])
        bed.count(NAME, "dropped")


def _shard_group(draft_model, hidden: torch.Tensor):
    """(group, pinned configuration) to shard over, or (None, None) for the unsharded path. Reads only the load-time
    setup (``_prepare``), which every rank ran alike, so all ranks decide alike."""
    from sglang.srt.distributed import get_tp_group

    group = _shard_groups.get(id(draft_model))
    if group is None or group is not get_tp_group() or hidden.shape[0] > SHARD_MAX_ROWS:
        return None, None
    weight = draft_model.fc.weight
    if not (
        hidden.dtype == weight.dtype == torch.bfloat16
        and hidden.is_contiguous()
        and weight.is_contiguous()
    ):
        return None, None  # the pinned slice takes contiguous bf16 rows only
    algo = _pin_tables.get(id(draft_model), {}).get(hidden.shape[0])
    return (group, algo) if algo is not None else (None, None)


def _shard_group_any(draft_model):
    """The TP group shard mode could split the draft's ``fc`` over, or None (decided from the model and the group)."""
    fc = draft_model.fc
    if (
        type(fc) is not torch.nn.Linear
        or fc.bias is not None
        or draft_model.quantizable
    ):
        return None
    from sglang.srt.distributed import get_tp_group

    group = get_tp_group()
    w = group.world_size
    if (
        w < 2
        or fc.out_features % w
        or (fc.out_features // w * fc.weight.element_size()) % 16
    ):
        return None
    return group


MAX_PIN_CANDIDATES = 4  # slice configurations tried per row count (ctx_proj_lt.slice_candidates: 3 + the full one)
PIN_TIMING_ITERS = 5


def _pin_table(draft_model, group, device: torch.device) -> dict:
    """{row count: configuration} for the counts at which some slice configuration with the full GEMM's split of the
    reduction, computed on the side stream, equals the same columns of PyTorch's full GEMM bit for bit on two input sets
    on EVERY rank. Among those, the one whose slowest rank is fastest (side-stream GPU time, median of a few runs) is
    kept, the same index on every rank (bitwise flags agreed by a minimum, times by a maximum over the group). Runs once
    per draft model, when it finishes loading (every rank reaches it at the same call)."""
    key = id(draft_model)
    table = _pin_tables.get(key)
    if table is not None:
        return table
    from . import ctx_proj_lt

    weight = draft_model.fc.weight
    w, r = group.world_size, group.rank_in_group
    n_full, k = weight.shape
    n = n_full // w
    w_slice = weight[r * n : (r + 1) * n]
    rows = _pin_rows(SHARD_MAX_ROWS)
    gen = torch.Generator(device=device)
    gen.manual_seed(0x5EED)
    main = torch.cuda.current_stream(device)
    side = _side_stream(device)
    c = MAX_PIN_CANDIDATES
    flags = torch.zeros((max(len(rows), 1), c), dtype=torch.int32)
    times = torch.full((max(len(rows), 1), c), float("inf"), dtype=torch.float64)
    lists = torch.zeros(
        (max(len(rows), 1), 2), dtype=torch.int64
    )  # per count: hash of the candidate list, twice
    plans, why, lib = {}, {}, None
    with torch.inference_mode():
        try:
            lib = ctx_proj_lt.library_version()
            for m in rows:
                algo = ctx_proj_lt.full_shape_algo(device, m, n_full, k)
                cands = (
                    []
                    if algo is None
                    else ctx_proj_lt.slice_candidates(device, algo, m, n, k)[:c]
                )
                if cands:
                    plans[m] = cands
            if plans:
                with torch.cuda.stream(side):
                    ctx_proj_lt.reserve_workspace(
                        device, max(ws for cs in plans.values() for _, ws in cs)
                    )
                have = ctx_proj_lt.workspace_bytes(device)
                for m in list(plans):  # never more workspace than reserved
                    plans[m] = [(a, ws) for a, ws in plans[m] if ws <= have]
                    if not plans[m]:
                        del plans[m]
                        why[f"workspace_m{m}"] = (
                            "configuration needs more workspace than reserved"
                        )
        except (OSError, RuntimeError, AttributeError) as e:
            plans = {}
            why["setup"] = f"{type(e).__name__}: {e}"
        for j, m in enumerate(rows):
            if m not in plans:
                continue
            digest = hashlib.sha256(
                repr([ctx_proj_lt.config(a) for a, _ in plans[m]]).encode()
            ).digest()
            lists[j, 0] = lists[j, 1] = int.from_bytes(digest[:7], "little")
            xs = [
                (torch.randn(m, k, device=device, generator=gen) * scale).to(
                    weight.dtype
                )
                for scale in (1.0, 3.0)
            ]
            fulls = [
                torch.nn.functional.linear(x, weight)[
                    :, r * n : (r + 1) * n
                ].contiguous()
                for x in xs
            ]
            for i, (algo, _) in enumerate(plans[m]):
                try:
                    same = True
                    for x, full in zip(xs, fulls):
                        side.wait_stream(main)
                        with torch.cuda.stream(side):
                            part = ctx_proj_lt.run_slice(algo, x, w_slice)
                        main.wait_stream(side)
                        same = same and bool(
                            torch.equal(part.view(torch.int16), full.view(torch.int16))
                        )
                    if same:
                        side.wait_stream(main)
                        ev = [
                            torch.cuda.Event(enable_timing=True)
                            for _ in range(PIN_TIMING_ITERS + 1)
                        ]
                        with torch.cuda.stream(side):
                            ctx_proj_lt.run_slice(algo, xs[0], w_slice)  # warm
                            ev[0].record(side)
                            for t in range(PIN_TIMING_ITERS):
                                ctx_proj_lt.run_slice(algo, xs[0], w_slice)
                                ev[t + 1].record(side)
                        main.wait_stream(side)
                        ev[-1].synchronize()
                        dts = sorted(
                            ev[t].elapsed_time(ev[t + 1])
                            for t in range(PIN_TIMING_ITERS)
                        )
                        flags[j, i] = 1
                        times[j, i] = dts[len(dts) // 2]
                except (
                    RuntimeError
                ) as e:  # a library error: this candidate is out at this count
                    main.wait_stream(side)
                    why[f"error_m{m}_c{i}"] = str(e)
    this_rank = [m for j, m in enumerate(rows) if int(flags[j].max()) == 1]
    lists_min = lists.clone()
    torch.distributed.all_reduce(
        flags, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    torch.distributed.all_reduce(
        times, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group
    )
    torch.distributed.all_reduce(
        lists_min, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    torch.distributed.all_reduce(
        lists, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group
    )
    table, chosen = {}, {}
    for j, m in enumerate(rows):
        if m not in plans or int(lists_min[j, 0]) != int(lists[j, 0]):
            continue  # unavailable here, or another rank listed other candidates: unsharded
        ok = [i for i in range(len(plans[m])) if int(flags[j, i]) == 1]
        if ok:
            best = min(ok, key=lambda i: float(times[j, i]))
            table[m] = plans[m][best][0]
            chosen[m] = best
    agreed = sorted(table)
    _pin_tables[key] = table
    bed.report(
        NAME + ":shard_check",
        bool(table),
        mode="pin",
        world=w,
        lib_version=lib,
        rows_pinned=_spans(agreed),
        rows_pinned_sha16=hashlib.sha256(_spans(agreed).encode()).hexdigest()[:16],
        rows_unpinned=_spans([m for m in rows if m not in table]),
        this_rank_bitwise=_spans(this_rank),
        candidate=",".join(f"{m}:{i}" for m, i in sorted(chosen.items())) or "-",
        slowest_rank_us=",".join(
            f"{m}:{float(times[rows.index(m), i]) * 1e3:.1f}"
            for m, i in sorted(chosen.items())
        )
        or "-",
        library_errors=sum(1 for k_ in why if k_.startswith("error_")),
        **why,
    )
    return table


def _spans(rows: list) -> str:
    """``[8, 16, 24, 40]`` -> ``"8-24,40"`` (step 8)."""
    out, start, prev = [], None, None
    for m in rows:
        if start is None:
            start = prev = m
        elif m == prev + 8:
            prev = m
        else:
            out.append(f"{start}-{prev}" if prev != start else f"{start}")
            start = prev = m
    if start is not None:
        out.append(f"{start}-{prev}" if prev != start else f"{start}")
    return ",".join(out) or "-"


def _gather_columns(group, local: torch.Tensor):
    """``[rows, world * n]`` from every rank's ``[rows, n]`` (rank r's columns at r * n), or None. SGLang's NVLink pull
    all-gather into a symmetric stack (bit copy), then a transposing copy out of it."""
    rows, n = local.shape
    vg = _gathers.get((id(group), n, local.dtype))
    if vg is None or group.world_size * rows > vg.pull_out.shape[0]:
        return None
    return _gather_columns_on(vg, group, local)


def _gather_plane(group, n: int, dtype: torch.dtype) -> None:
    """Set up the worker-stream gather plane (a collective allocation) at load, for ``_gather_columns``."""
    from sglang.srt.distributed.device_communicators.vocab_gather import (
        NVLinkVocabGather,
        make_vocab_gather,
    )

    key = (id(group), n, dtype)
    if key in _gathers:
        return
    vg = make_vocab_gather(group, local_width=n, dtype=dtype, symm_rows=SHARD_MAX_ROWS)
    _gathers[key] = (
        vg if isinstance(vg, NVLinkVocabGather) and vg.pull_out is not None else None
    )
    bed.report(
        NAME + ":shard_plane",
        _gathers[key] is not None,
        world=group.world_size,
        width=n,
    )


def _gather_columns_on(vg, group, local: torch.Tensor) -> torch.Tensor:
    """``[rows, world * n]`` from every rank's ``[rows, n]`` through gather plane ``vg`` (capacity checked by the caller)."""
    rows, n = local.shape
    w = group.world_size
    assert w * rows <= vg.pull_out.shape[0], "gather rows beyond the symmetric stack"
    stack = vg.pull_out[: w * rows]
    import sglang.kernels.ops.communication.nvlink_comm as nvlink_comm

    nvlink_comm.all_gather_pull(vg.comm, local, stack, out_mc_ptr=vg.pull_mc_ptr)
    return stack.view(w, rows, n).permute(1, 0, 2).reshape(rows, w * n)


def _side_plane(group, n: int, dtype: torch.dtype, device: torch.device):
    """The gather plane on a communicator of its own (the side gather), or None. Collective at the first call for a
    (group, width, dtype), made at load; the ranks agree on the verdict (minimum over the group)."""
    key = (id(group), n, dtype)
    if key not in _side_planes:
        _side_plane_leased(key, group, n, dtype, device)
    p = _side_planes[key]
    return None if p is None else p.plane


def _side_plane_ready(group, n: int, dtype: torch.dtype):
    """The plane ``_side_plane`` set up at load for this (group, width, dtype), or None; never collective."""
    p = _side_planes.get((id(group), n, dtype))
    return None if p is None else p.plane


def _agree(group, ok: bool) -> bool:
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    return bool(flag.item())


def _side_plane_leased(key, group, n: int, dtype: torch.dtype, device: torch.device):
    """SGLang leases one symmetric workspace per process group to every consumer on it (the group's custom
    all-reduce, its vocab gathers): a lease on the TP group would share those semaphores, so the side plane
    leases a workspace on a gloo group of its own over the same ranks (created by the group's ranks only), which only
    this call site uses. The pull all-gather reads only the workspace's semaphores (no push slot, no pull staging); its
    output is this plane's own symmetric allocation on the TP group, as SGLang's gather allocates it. Every collective
    below is reached by every rank: the lease is agreed before the pull output is allocated, the workspace is finalized
    on every rank that leased it, and the ranks agree on the plane (minimum over the group)."""
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        WorkspaceRequest,
        request_symm_workspace,
    )
    from sglang.srt.distributed.device_communicators.vocab_gather import (
        NcclVocabGather,
        NVLinkVocabGather,
    )

    pg = torch.distributed.new_group(
        list(group.ranks), backend="gloo", use_local_synchronization=True
    )
    lease = request_symm_workspace(
        pg, device, WorkspaceRequest(owner=NAME + ":side", semaphores=1)
    )
    usable = _agree(
        group,
        lease is not None
        and lease.has_multicast
        and lease.world_size == group.world_size
        and n % (128 // torch.finfo(dtype).bits) == 0,
    )
    vg = None
    if usable:
        vg = NVLinkVocabGather(
            lease=lease,
            group=group,
            local_width=n,
            dtype=dtype,
            symm_rows=SHARD_MAX_ROWS,
            fallback=NcclVocabGather(group),
        )
        _ = vg.comm  # finalizes the workspace now (collective), not at the first gather on the side stream
        usable = _agree(group, vg.pull_out is not None)
    _side_planes[key] = _SidePlane(plane=vg, group=pg, lease=lease) if usable else None
    bed.report(
        NAME + ":side_plane",
        usable,
        world=group.world_size,
        width=n,
        workspace="own lease",
    )
    return vg if usable else None


def launch(draft_model, hidden: torch.Tensor, placement, kv_helper=None) -> bool:
    """Issue ``draft_model.project_target_hidden(hidden)`` (or, sharded, this rank's column slice of its GEMM) on the
    side stream; returns whether it was issued."""
    from sglang.srt.speculative.spec_utils import draft_tp_context

    _drop(id(draft_model))
    main = torch.cuda.current_stream(hidden.device)
    side = _side_stream(hidden.device)
    group, algo = _shard_group(draft_model, hidden)
    vg = None
    if group is not None:
        vg = _side_plane_ready(
            group,
            draft_model.fc.out_features // group.world_size,
            draft_model.fc.weight.dtype,
        )
        if vg is not None and group.world_size * hidden.shape[0] > vg.pull_out.shape[0]:
            vg = None
    side.wait_stream(main)
    hidden.record_stream(
        side
    )  # read on the side stream: its memory is not reused before that work completes
    with (
        torch.cuda.stream(side),
        torch.inference_mode(),
        draft_tp_context(placement),
    ):
        if group is None:
            result = draft_model.project_target_hidden(hidden)
        else:
            n = draft_model.fc.out_features // group.world_size
            r = group.rank_in_group
            w_slice = draft_model.fc.weight[r * n : (r + 1) * n]
            # the full GEMM's own configuration (checked bitwise at this row count, every rank)
            from . import ctx_proj_lt

            local = ctx_proj_lt.run_slice(algo, hidden, w_slice)
            if vg is None:
                result = ("shard", local, group)
            else:
                # gather + hidden_norm here, on the dedicated plane (the worker's call only waits for them)
                full = _gather_columns_on(vg, group, local)
                normed = draft_model.hidden_norm(full)
                result = ("side", normed, _side_kv_projection(kv_helper, normed))
    ev = torch.cuda.Event()
    ev.record(side)
    _pending[id(draft_model)] = (_key(hidden), result, ev)
    return True


def take(draft_model, target_hidden: torch.Tensor):
    """The side-stream projection of exactly ``target_hidden`` (current stream made to wait for it), or None."""
    p = _pending.pop(id(draft_model), None)
    if p is None:
        return None
    key, result, ev = p
    main = torch.cuda.current_stream(target_hidden.device)
    main.wait_event(ev)
    stale = key != _key(target_hidden)
    if isinstance(result, tuple) and result[0] == "side":
        # gathered and normalized on the side stream (every rank issued its gather in launch)
        if stale:
            bed.count(NAME, "stale")
            return None
        bed.count(NAME, f"side:rows={target_hidden.shape[0]}")
        result[1].record_stream(main)
        if result[2] is not None:
            helper, proj = result[2]
            proj.record_stream(main)
            _kv_pre[id(helper)] = (result[1], proj)
        return result[1]
    if isinstance(result, tuple):
        _, local, group = result
        local.record_stream(main)
        # gathered even when stale: every rank issued this slice, so every rank joins the collective
        full = _gather_columns(group, local)
        if stale or full is None:
            bed.count(NAME, "stale" if stale else "stock:no pull plane")
            return None
        bed.count(NAME, f"shard:rows={target_hidden.shape[0]}")
        return draft_model.hidden_norm(full)
    if stale:
        bed.count(NAME, "stale")
        return None
    bed.count(NAME, f"overlap:rows={target_hidden.shape[0]}")
    result.record_stream(main)
    return result


def _side_kv_projection(helper, rows: torch.Tensor):
    """(helper, ``helper.project(rows)``) issued on the current (side) stream: the K/V projection
    ``FusedKVMaterializeHelper.materialize`` would run first on these rows; None without a helper."""
    if helper is None or rows.shape[0] == 0:
        return None
    return helper, helper.project(rows)


def _around_project(original, helper, ctx_hidden):
    """``FusedKVMaterializeHelper.project``: the side stream's product, for the very tensor this component handed
    over."""
    pre = _kv_pre.pop(id(helper), None)
    if pre is None or ctx_hidden is not pre[0]:
        if pre is not None:
            bed.count(NAME, "side_kv:not this tensor")
        return original(helper, ctx_hidden)
    bed.count(NAME, f"side_kv:rows={ctx_hidden.shape[0]}")
    return pre[1]


def _around_project_context(original, worker, target_hidden):
    proj = take(worker.draft_model, target_hidden) if _pending else None
    if proj is not None:
        return proj
    return original(worker, target_hidden)


def _eligible_draft(dm) -> bool:
    from sglang.srt.models.dflash import DFlashDraftModel

    # only the draft's own, local projection: a TP-split fc or the sharded gfx95 projection is a collective, kept on
    # the worker's stream
    return isinstance(dm, DFlashDraftModel) and dm.projection_is_local()


def _around_on_verify_hidden(original, worker, *, hidden_states, can_run_cuda_graph):
    out = original(
        worker, hidden_states=hidden_states, can_run_cuda_graph=can_run_cuda_graph
    )
    if not _on():
        return out
    if (
        not isinstance(hidden_states, torch.Tensor)
        or hidden_states.ndim != 2
        or not hidden_states.is_cuda
        or torch.cuda.is_current_stream_capturing()
    ):
        bed.count(NAME, "stock:verify output not eligible")
        return out
    from sglang.srt.kernel_plugins.nvidia.dflash_binding import DFlashBinding

    binding = DFlashBinding(worker, frozenset({"fused_kv_helper", "use_aux_graph"}))
    dm = worker.draft_model
    # the draft KV append replays from a CUDA graph: its projection never reaches project_context
    if not _eligible_draft(dm) or binding.pull("use_aux_graph"):
        bed.count(NAME, "stock:draft not eligible")
        return out
    launch(
        dm,
        hidden_states,
        worker.draft_parallel_layout,
        kv_helper=binding.pull("fused_kv_helper"),
    )
    return out


def _prepare(result, draft_model, *args, **kwargs):
    """``DFlashDraftModel.post_load_weights`` AFTER: the shard configuration and the gather planes, collectively on
    every rank (the same decision on each: configuration, shapes, verdicts agreed over the group)."""
    if (
        not _on()
        or id(draft_model) in _shard_groups
        or not _eligible_draft(draft_model)
        or not draft_model.fc.weight.is_cuda
    ):
        return result
    group = _shard_group_any(draft_model)
    weight = draft_model.fc.weight
    if (
        group is None
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or not _pin_rows(SHARD_MAX_ROWS)
    ):
        return result
    _shard_groups[id(draft_model)] = group
    if _pin_table(draft_model, group, weight.device):
        n = draft_model.fc.out_features // group.world_size
        if _side_plane(group, n, weight.dtype, weight.device) is None:
            _gather_plane(group, n, weight.dtype)
    return result


def register() -> bool:
    """The hooks register under the flag; returns False: nothing runs before the flag's build decides."""
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def proj_hook(original, *args, **kwargs):
        if kwargs or len(args) != 2:
            return original(*args, **kwargs)
        return _around_project_context(original, *args)

    def verify_hook(original, *args, **kwargs):
        if len(args) != 1 or set(kwargs) != {"hidden_states", "can_run_cuda_graph"}:
            return original(*args, **kwargs)
        return _around_on_verify_hidden(original, *args, **kwargs)

    def kv_hook(original, *args, **kwargs):
        if kwargs or len(args) != 2:
            return original(*args, **kwargs)
        return _around_project(original, *args)

    HookRegistry.register(TARGET_VERIFY, verify_hook, HookType.AROUND)
    HookRegistry.register(TARGET_PROJ, proj_hook, HookType.AROUND)
    HookRegistry.register(TARGET_KV, kv_hook, HookType.AROUND)
    HookRegistry.register(TARGET_LOAD, _prepare, HookType.AFTER)
    HOOK_REFUSAL = ""
    return False
