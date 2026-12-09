# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One persistent launch for the NVFP4 experts of the 64-expert RWP window, from routed ids to FC2 rows (E1-R).

Replaces what ``fp4_block_scale_moe_runner`` launches for a pre-routed decode / verify step -- the routing-indices
kernel, FC1 and FC2 -- with one CuTe DSL kernel (``_persistent_experts/kernel.py``, vendored): a static tile queue
over (expert, 128-row tile) of FC1 and then FC2 across every SM, so the number of active experts moves the time by the
bytes it streams and nothing else, and FC2 starts per k-block as soon as the FC1 tiles that produce its intermediate
columns are published.

The build served here is the batch build (9..32 rows: 16 or 32 token columns, ``BATCH_OPTIONS``) with

* interleaved fetch (``fetch_kb``): the two fetch warps move the FC2 operand's k-blocks alternately;
* in-kernel placement (``place_rank``): the kernel places the step's global ids on the RWP two-window ring for that
  rank itself (bitwise rwp.place_);
* logit route 3 (``LOGIT_ROUTE``): the ids come from ``route_publish`` (``route_pub.py``), launched on the router's
  stream for the same rows; the kernel polls its tagged (packed id, epoch) words, bounded by a 2 ms deadline that
  counts timeouts in the per-device ``_route_errors`` counter.

Contract (the unfinalized triple the MuseSpark MoE finalize reads): ``rows`` ``[M * 8, 4096]`` BF16, ``rows[t * 8 + k]``
the FC2 output of local slot ``(t, k)`` (other rows not written); the BF16 expert weights ``w [M, 8]``; ``index``
``[M, 8]`` int32, ``t * 8 + k`` for a local slot, else ``-1`` (``expanded_idx_to_permuted_idx``).

Bitwise equal, row for row, to the routed FC2 rows of ``fp4_block_scale_moe_runner`` for the same inputs: the same
block-scaled MMA instructions in the same K order with one accumulator, and TRTLLM-gen's FC1 epilogue operation for
operation.

The CTAs of a launch spin on FC1 tiles of other CTAs of the same grid, so every CTA must be resident at once: the grid
is the SMs the current context can use and MPS is refused. The workspace is per process, device, grid size, hand-off
protocol and build width, and launches using it must be stream-ordered. ``prepare_logits`` compiles the kernel (CuTe
DSL JIT) and creates the workspaces before any graph capture; a captured call that would have to do either refuses.
"""

from __future__ import annotations

import threading
from typing import Dict, Optional, Tuple

import torch

HIDDEN = 4096
TOP_K = 8
#: Rows of the base (8-column) build; the batch builds serve more.
MAX_ROWS = 8
#: Rows the batch builds serve.
BATCH_MAX_ROWS = 32
#: The batch builds' token columns: the smallest that holds a call's rows above 8.
BATCH_NTOKS = (16, 32)
#: What a batch build changes in the device's ``OPTIONS`` (``kernel.py``'s ``overlap``): the
#: FC2 operand image reuses the activation's 16 B stages, which keeps the six weight
#: stages at 32 token columns, and the activation lands in groups of k-blocks; the image
#: moves by the tagged hand-off (``OPTIONS``' ``handoff``) on per-k-block barriers; the
#: accumulator stages fit 64 TMEM columns.
BATCH_OPTIONS: Dict[int, Dict[str, int]] = {
    16: {"overlap": 1},
    32: {"overlap": 1, "acc_stages": 2},
}
#: The kernel's id source (``kernel.py``'s ``logit_route``): ``route_publish``'s tagged ids.
LOGIT_ROUTE = 3

#: The kernel's compile-time options (``_persistent_experts/kernel.py``):
#:
#: * ``num_stages`` / ``acc_stages``: weight and accumulator pipeline depths;
#: * ``delay`` / ``delay_ns``: no injected delay, and the poll back-off;
#: * ``trace``: timeline stamps compiled out;
#: * ``balance``: each launch's tile rounds on as few CTAs as the round count allows;
#: * ``order``: early slots slot-major, then the rest row-major;
#: * ``publish``: FC1 flags published with a GPU fence and a relaxed store;
#: * ``handoff``: FC1 -> FC2 through epoch-tagged words;
#: * ``fastroute``: the weight TMA warp reads its routing through shared memory.
#:
#: The grid is the resident SM count.
OPTIONS: Dict[str, int] = {
    "num_stages": 6,
    "acc_stages": 4,
    "delay": 0,
    "delay_ns": 2000,
    "trace": 0,
    "balance": 1,
    "order": 1,
    "publish": 0,
    "handoff": 1,
    "fastroute": 0,
}

#: What each supported device compute capability changes in ``OPTIONS``.
OPTIONS_BY_SM: Dict[Tuple[int, int], Dict[str, int]] = {
    (10, 3): {},
}

_LOCK = threading.Lock()
_COMPILED: Dict[tuple, object] = {}
_WORKSPACES: Dict[tuple, _Workspace] = {}
_RESIDENT_SMS: Dict[tuple, int] = {}
_DEVICE_OPTIONS: Dict[int, Dict[str, int]] = {}
#: compiled ``route_pub.RoutePublish`` per (device, ntok, pdl, scale, logit scale).
_ROUTE_PUB: Dict[tuple, object] = {}


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _resident_sms(device: torch.device) -> int:
    """SMs one grid can hold at once on ``device`` (the kernel runs 1 CTA per SM).

    The device's SM count, or fewer when the current context is limited to an
    SM partition (a green context). Refuses MPS: an MPS client's share of the
    SMs is not visible to it, so a grid sized to the device might never be
    fully resident.
    """
    from cuda.bindings import driver

    index = _device_index(device)
    ok = driver.CUresult.CUDA_SUCCESS
    err, ctx = driver.cuCtxGetCurrent()
    key = (index, int(ctx) if err == ok and ctx is not None else 0)
    sms = _RESIDENT_SMS.get(key)
    if sms is not None:
        return sms
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    mps = getattr(driver.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_MPS_ENABLED", None)
    if mps is not None:
        err, dev = driver.cuDeviceGet(index)
        if err == ok:
            err, enabled = driver.cuDeviceGetAttribute(mps, dev)
            if err == ok and enabled:
                raise RuntimeError(
                    "persistent_experts: refusing to run under MPS; every CTA of the "
                    "grid must be resident at once and an MPS client's SM share is unknown"
                )
    get_resource = getattr(driver, "cuCtxGetDevResource", None)
    if key[1] != 0 and get_resource is not None:
        err, res = get_resource(ctx, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
        if err == ok and int(res.sm.smCount) > 0:
            sms = min(sms, int(res.sm.smCount))
    _RESIDENT_SMS[key] = sms
    return sms


def _device_options(device: torch.device) -> Dict[str, int]:
    """``OPTIONS`` with ``device``'s compute-capability changes (``OPTIONS_BY_SM``) applied.

    The capability is read once per device.

    Raises:
        ValueError: on a device of another compute capability.
    """
    index = _device_index(device)
    changes = _DEVICE_OPTIONS.get(index)
    if changes is None:
        capability = tuple(torch.cuda.get_device_capability(index))
        changes = OPTIONS_BY_SM.get(capability)
        if changes is None:
            raise ValueError(
                f"persistent_experts: no kernel options for SM {capability} "
                f"(supported: {sorted(OPTIONS_BY_SM)})"
            )
        _DEVICE_OPTIONS[index] = changes
    return {**OPTIONS, **changes}


def _config(device: torch.device) -> Tuple[int, Dict[str, int]]:
    """The grid size and the kernel's compile-time options (``OPTIONS_BY_SM``) for ``device``.

    The grid is the resident SM count: CTAs spin on tiles of other CTAs, so every
    CTA of the grid must be resident at once.
    """
    return _resident_sms(device), _device_options(device)


def _refuse_under_capture(what: str) -> None:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"persistent_experts: the {what} must exist before CUDA-graph capture "
            "(call prepare_logits(...) before capture); a captured "
            "workspace zero-fill would reset every epoch on each replay"
        )


def batch_ntok(rows: int) -> int:
    """The batch build that serves a call of ``rows`` (9..``BATCH_MAX_ROWS``) rows."""
    for ntok in BATCH_NTOKS:
        if rows <= ntok:
            return ntok
    raise ValueError(
        f"persistent_experts: the batch builds serve at most {BATCH_MAX_ROWS} rows, got {rows}"
    )


class _Workspace:
    """Graph-stable per-(device, grid) scratch shared by every launch on a stream.

    ``epoch`` holds one launch counter per CTA; ``flags`` one word per (slot,
    FC1 tile) carrying the epoch of the launch that published the tile;
    ``images`` one FC2 operand image per slot; ``trace`` the timeline-mode
    stamps (``TRACE_WORDS`` per CTA). Launches are stream-ordered
    and every access happens after the kernel's dependency wait, so one
    workspace serves every layer, and nothing is cleared between launches or
    graph replays. The grid size is fixed per workspace: each launch must
    advance every CTA's counter once. The two hand-off protocols read
    ``images`` differently, so each has its own workspace. It is created
    once, outside graph capture, and never re-initialized.
    """

    def __init__(
        self,
        device: torch.device,
        num_ctas: int,
        ntok: int = MAX_ROWS,
        batch: bool = False,
    ):
        from ._persistent_experts.kernel import (
            FC1_MT,
            MAX_CTAS,
            MAX_SLOTS,
            TRACE_WORDS,
            Geometry,
        )

        assert num_ctas <= MAX_CTAS
        self.num_ctas = num_ctas
        self.epoch = torch.zeros(MAX_CTAS, dtype=torch.int32, device=device)
        self.flags = torch.zeros(MAX_SLOTS * FC1_MT, dtype=torch.int32, device=device)
        self.images = torch.zeros(
            MAX_SLOTS * Geometry(ntok, batch).ws_slot_bytes,
            dtype=torch.uint8,
            device=device,
        )
        self.trace = torch.zeros(
            num_ctas, TRACE_WORDS, dtype=torch.int64, device=device
        )
        # one tagged (packed id, epoch) word per (token, k) of the build (tag 0 is never an epoch)
        self.tags = torch.zeros(
            BATCH_MAX_ROWS * TOP_K, dtype=torch.int64, device=device
        )


def gate_buffers(device, rows: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The tagged-id words int64 [BATCH_MAX_ROWS * 8] and CTA 0's epoch word int32 [1] of the batch
    build serving ``rows``: the gated fp4_quant holds its PDL trigger until its rows' tags carry epoch[0] + 1."""
    device = torch.device(device)
    num_ctas, options = _config(device)
    ws = _workspace(device, num_ctas, options["handoff"], batch_ntok(rows), True)
    return ws.tags, ws.epoch[:1]


def _workspace(
    device: torch.device,
    num_ctas: int,
    handoff: Optional[int] = None,
    ntok: int = MAX_ROWS,
    batch: bool = False,
) -> _Workspace:
    """The workspace of this device, grid, hand-off protocol and build width (its own epochs);
    a batch build has its own."""
    if handoff is None:
        handoff = _config(device)[1]["handoff"]
    key = (_device_index(device), num_ctas, int(handoff))
    if ntok != MAX_ROWS:
        key = key + (int(ntok),)
    if batch:
        key = key + ("batch",)
    with _LOCK:
        ws = _WORKSPACES.get(key)
        if ws is None:
            _refuse_under_capture("workspace")
            ws = _Workspace(device, num_ctas, ntok, batch)
            _WORKSPACES[key] = ws
    return ws


_ROUTE_ERR: Dict[int, torch.Tensor] = {}


def _route_errors(device: torch.device) -> torch.Tensor:
    """Per-device int32 [4] timeout counters (0 ready words, 1 tagged ids, 2 fp4 gate); never reset under capture."""
    index = _device_index(device)
    with _LOCK:
        t = _ROUTE_ERR.get(index)
        if t is None:
            _refuse_under_capture("route error counter")
            t = torch.zeros(4, dtype=torch.int32, device=device)
            _ROUTE_ERR[index] = t
    return t


def route_error_counts(device=None) -> Tuple[int, int, int]:
    """(ready-word, tagged-id, fp4 gate) timeout counts of this device (lanes / threads that hit the 2 ms deadline)."""
    d = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    t = _ROUTE_ERR.get(_device_index(d))
    return (0, 0, 0) if t is None else tuple(int(v) for v in t[:3].tolist())


def _pointers(w13, w13_sf, w2, w2_sf):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    return [
        make_ptr(
            cutlass.Float4E2M1FN,
            w13.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=32,
        ),
        make_ptr(
            cutlass.Float8E4M3FN,
            w13_sf.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        make_ptr(
            cutlass.Float4E2M1FN,
            w2.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=32,
        ),
        make_ptr(
            cutlass.Float8E4M3FN,
            w2_sf.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
    ]


_NUM_ADDRS = 18  # + bias, ctl, w out, num valid, error counter, tagged ids


def _compiled(
    device: torch.device,
    num_local: int,
    w13,
    w13_sf,
    w2,
    w2_sf,
    ntok: int,
    fetch_kb: int,
    place_rank: int,
):
    """(compiled launcher, grid size, options) of the batch build of ``ntok`` (``BATCH_NTOKS``) columns for this
    device's configuration and window: ``BATCH_OPTIONS[ntok]`` applied, interleaved fetch ``fetch_kb`` (non-zero),
    in-kernel placement for rank ``place_rank`` (0..7) and ``LOGIT_ROUTE``."""
    num_ctas, options = _config(device)
    assert place_rank >= 0 and num_local == 64, (
        "the in-kernel placement is a batch build on the 64-expert window"
    )
    options = dict(options, **BATCH_OPTIONS[ntok])
    if fetch_kb:
        options["fetch_kb"] = int(fetch_kb)
    options["place_rank"] = int(place_rank)
    options = dict(options, logit_route=LOGIT_ROUTE)
    extra = {"ntok": int(ntok)}
    key = (
        _device_index(device),
        num_local,
        num_ctas,
        tuple(sorted(options.items())),
        tuple(sorted(extra.items())),
    )
    with _LOCK:
        fn = _COMPILED.get(key)
        if fn is not None:
            return fn, num_ctas, options
        _refuse_under_capture("compiled kernel")
        import cutlass
        import cutlass.cute as cute
        from cuda.bindings import driver as cuda

        from ._persistent_experts.kernel import PersistentExpertsKernel

        kern = PersistentExpertsKernel(num_ctas, num_local, **options, **extra)
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        fn = cute.compile(
            kern.run,
            *_pointers(w13, w13_sf, w2, w2_sf),
            *([cutlass.Int64(0)] * _NUM_ADDRS),
            cutlass.Int32(1),
            stream,
        )
        _COMPILED[key] = fn
        return fn, num_ctas, options


class PersistentExperts:
    """The E1-R launches of one device: ``route_publish`` (router stream) and ``logits_call`` (main stream)."""

    def logits_call(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        num_valid: Optional[torch.Tensor],
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        rank: int,
        fetch_kb: int,
        w_out: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One launch from ``route_publish``'s tagged ids to FC2 rows on the 64-expert RWP window of ``rank``.

        ``hidden_states`` NVFP4 bytes [T, 2048] with linear E4M3 block scales ``hidden_states_scale``; ``num_valid``
        int32 [1] or None; ``w_out`` bf16 [T, 8], route_publish's weights for the same rows. Returns ``(rows [T*8,
        4096] bf16, w_out, index [T, 8] int32)``, the stock expert call's finalize inputs.
        """
        import cutlass
        from cuda.bindings import driver as cuda

        device = hidden_states.device
        rows_in = hidden_states.shape[0]
        num_local = gemm1_weights.shape[0]
        assert (
            MAX_ROWS < rows_in <= BATCH_MAX_ROWS
            and num_local == 64
            and 0 <= int(rank) < 8
        )
        assert (
            w_out is not None
            and w_out.dtype == torch.bfloat16
            and tuple(w_out.shape) == (rows_in, TOP_K)
        )
        assert num_valid is None or (
            num_valid.dtype == torch.int32 and num_valid.numel() >= 1
        )
        ntok = batch_ntok(rows_in)
        fn, num_ctas, options = _compiled(
            device,
            num_local,
            gemm1_weights,
            gemm1_weights_scale,
            gemm2_weights,
            gemm2_weights_scale,
            ntok=ntok,
            fetch_kb=int(fetch_kb),
            place_rank=int(rank),
        )
        ws = _workspace(device, num_ctas, options["handoff"], ntok, True)
        err = _route_errors(device)
        rows = torch.empty(rows_in * TOP_K, HIDDEN, dtype=torch.bfloat16, device=device)
        index = torch.empty(rows_in, TOP_K, dtype=torch.int32, device=device)
        addrs = (
            hidden_states.data_ptr(),
            hidden_states_scale.data_ptr(),
            0,  # logits: unused with LOGIT_ROUTE 3
            output1_scale_scalar.data_ptr(),
            output1_scale_gate_scalar.data_ptr(),
            output2_scale_scalar.data_ptr(),
            rows.data_ptr(),
            index.data_ptr(),
            ws.epoch.data_ptr(),
            ws.flags.data_ptr(),
            ws.images.data_ptr(),
            ws.trace.data_ptr(),
            0,  # bias: unused with LOGIT_ROUTE 3
            0,  # ctl row: unused with LOGIT_ROUTE 3
            w_out.data_ptr(),
            0 if num_valid is None else num_valid.data_ptr(),
            err.data_ptr(),
            ws.tags.data_ptr(),
        )
        fn(
            *_pointers(
                gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale
            ),
            *[cutlass.Int64(a) for a in addrs],
            cutlass.Int32(rows_in),
            cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
        )
        return rows, w_out, index

    def route_publish(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        num_valid: Optional[torch.Tensor],
        rows_in: int,
        w_out: Optional[torch.Tensor] = None,
        pdl: int = 0,
        scale: float = 2.5,
        logit_scale: float = 1.0,
    ) -> torch.Tensor:
        """Route ``logits`` fp32 [rows_in, 256] (MuseSpark top-8, route_warp bitwise) and publish
        the tagged ids that the next ``logits_call`` on these rows polls, on the current stream (the
        router's). Returns the BF16 weights ``w [rows_in, 8]`` (``w_out`` if given), the finalize's expert weights.
        """
        import cutlass
        from cuda.bindings import driver as cuda

        from .route_pub import RoutePublish

        device = logits.device
        assert MAX_ROWS < rows_in <= BATCH_MAX_ROWS
        assert (
            logits.dtype == torch.float32
            and logits.shape[0] >= rows_in
            and logits.shape[1] == 256
        )
        assert (
            logits.is_contiguous()
            and bias.dtype == torch.float32
            and bias.numel() == 256
            and bias.is_contiguous()
        )
        assert num_valid is None or (
            num_valid.dtype == torch.int32 and num_valid.numel() >= 1
        )
        ntok = batch_ntok(rows_in)
        num_ctas, options = _config(device)
        ws = _workspace(device, num_ctas, options["handoff"], ntok, True)
        if w_out is None:
            w_out = torch.empty(rows_in, TOP_K, dtype=torch.bfloat16, device=device)
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        key = (
            "route_pub",
            _device_index(device),
            ntok,
            int(pdl),
            float(scale),
            float(logit_scale),
        )
        with _LOCK:
            fn = _ROUTE_PUB.get(key)
            if fn is None:
                _refuse_under_capture("route_pub compile")
                import cutlass.cute as cute

                rp = RoutePublish(
                    max_rows=ntok, pdl=int(pdl), scale=scale, logit_scale=logit_scale
                )
                z = cutlass.Int64(0)
                fn = cute.compile(
                    rp.run, z, z, z, z, z, z, cutlass.Int32(rows_in), stream
                )
                _ROUTE_PUB[key] = fn
        fn(
            cutlass.Int64(logits.data_ptr()),
            cutlass.Int64(bias.data_ptr()),
            cutlass.Int64(0 if num_valid is None else num_valid.data_ptr()),
            cutlass.Int64(ws.epoch.data_ptr()),
            cutlass.Int64(ws.tags.data_ptr()),
            cutlass.Int64(w_out.data_ptr()),
            cutlass.Int32(rows_in),
            stream,
        )
        return w_out

    def prepare_logits(
        self,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        rank: int,
        batch_rows: int,
        fetch_kb: int,
    ) -> None:
        """Compile the E1-R builds (every batch ntok up to ``batch_rows``) and their workspaces, outside capture."""
        device = gemm1_weights.device
        for ntok in BATCH_NTOKS:
            if ntok > batch_ntok(batch_rows):
                break
            _, num_ctas, options = _compiled(
                device,
                gemm1_weights.shape[0],
                gemm1_weights,
                gemm1_weights_scale,
                gemm2_weights,
                gemm2_weights_scale,
                ntok=ntok,
                fetch_kb=int(fetch_kb),
                place_rank=int(rank),
            )
            _workspace(device, num_ctas, options["handoff"], ntok, True)
        _route_errors(device)
        torch.cuda.synchronize(device)
