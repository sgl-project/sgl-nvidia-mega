# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""hop3s1: the unpooler GEMM publishes its slice straight into the FFN boundary's all-gather (S1).

At TP8, for M = rows in ``_SET`` where the served bf16 dispatch runs the TGV GEMM for the unpooler slice
([1024, 4096] per rank), the deferred FFN boundary
  gemm_local (TGV GEMM, C store) -> all_gather_norm_residual (push the slice -> poll all -> norm)
becomes
  FlashInfer ``run_tgv_cute_ext_peer_store(layout="gather")`` (the same TGV kernel and tactic as the served
  ``mm_bf16(backend="tgv")``; its epilogue multicast-stores the tile into the all-gather's push plane at the stock
  bytes, addresses and phase; no C store; it releases its dependents right after its grid-dependency wait)
  -> ``all_gather_norm_residual_published`` (the stock row kernel and launch config without its push pass).
AROUND hooks through HookRegistry on ``gemm_local`` (the unpooler's deferred call: weight [H, KL], outside
``gemm_ag``, whose own ``gemm_local`` call stays stock; ``gemm_ag`` is hooked only to mark it) and on
``all_gather_norm_residual``.
Every variant of ``_SET`` is compiled by ``build`` (the Muse Spark build, before the KV cache is sized); an uncompiled
variant runs stock.

Slot ``hop3s1`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``): the hooks register on every
GB300 and pass through until ``build``, which runs only when the slot runs, succeeded.

Numerics: bitwise the stock boundary (the GEMM values and the gathered bytes are the same).
Safety: each published slice must be consumed by the very next ``all_gather_norm_residual`` call on the same tensor;
anything else raises (a published but unconsumed slot would poison the next collective on that phase).
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/communication/muse_spark_all_gather.py": ("MAX_TOKENS",),
    "kernels/ops/communication/muse_spark_all_gather_norm_residual.py": (
        "all_gather_norm_residual",
        "all_gather_norm_residual_launch_config",
        "all_gather_norm_residual_published",
        "prepare_all_gather_norm_residual_published",
        "publish_plane",
    ),
    "kernels/ops/gemm/cutedsl_bf16_gemm.py": ("_pick_tactic",),
    "srt/layers/communication/muse_spark_gemm_ag.py": (
        "gemm_ag",
        "gemm_local",
        "muse_workspace",
    ),
    "srt/layers/quantization/unquant.py": (
        "Bf16GemmRoute",
        "bf16_gemm_route",
    ),
    "srt/models/muse_spark.py": ("unpool_gather_boundary",),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}
# The names that land with sglang#58261, sglang#58328 (the GEMM route) and sglang#58333 (the published all-gather)
SGLANG_REQUIRES = {
    "kernels/ops/communication/muse_spark_all_gather_norm_residual.py:all_gather_norm_residual_launch_config": "sglang#58261",
    "kernels/ops/communication/muse_spark_all_gather_norm_residual.py:all_gather_norm_residual_published": "sglang#58333",
    "kernels/ops/communication/muse_spark_all_gather_norm_residual.py:prepare_all_gather_norm_residual_published": "sglang#58333",
    "kernels/ops/communication/muse_spark_all_gather_norm_residual.py:publish_plane": "sglang#58333",
    "srt/layers/quantization/unquant.py:Bf16GemmRoute": "sglang#58328",
    "srt/layers/quantization/unquant.py:bf16_gemm_route": "sglang#58328",
}


logger = logging.getLogger("hop3s1_plugin")
H, NL, KL, WORLD = 8192, 1024, 4096, 8
# M ranges (inclusive rows; M = 8 x B verify rows) that take S1, all precompiled at load
_SET = ((96, 512),)
# (lo, hi, early): the published consumer of these rows; early = the consumer polls before its wait
# (``all_gather_norm_residual_published(early=True)``). Measured on TP8.
_TAB = (
    (96, 191, True),
    (192, 512, False),
)
GEMM_LOCAL = "sglang.srt.layers.communication.muse_spark_gemm_ag.gemm_local"
GEMM_AG = "sglang.srt.layers.communication.muse_spark_gemm_ag.gemm_ag"
AG_NORM = "sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual.all_gather_norm_residual"
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("hop3s1")


def _early(m: int):
    """Whether rows ``m`` take the early published consumer; None outside ``_TAB``."""
    for lo, hi, early in _TAB:
        if lo <= m <= hi:
            return early
    return None


class _State:
    def __init__(self):
        self.ok = False
        self.lease = None
        # run_tgv_cute_ext_peer_store keyword arguments (the push plane)
        self.peer = None
        self.tactic = {}  # M -> the served TGV tactic
        self.boundary = None  # (post_norm_is_input_scale, has_post_weight, has_gate) of every FFN boundary
        self.rows = frozenset()  # the M that were precompiled
        # (data_ptr, M, early) of the last published slice not yet consumed
        self.pending = None
        self.in_gemm_ag = (
            0  # gemm_ag calls in flight (their inner gemm_local stays stock)
        )
        self.seen = set()


_S = _State()


def build(model) -> None:
    """The publish planes and every kernel variant of ``_SET`` (the Muse Spark build, every TP rank)."""
    if not _on():
        return
    try:
        _setup(model)
    except Exception:
        logger.exception("hop3s1: setup failed; S1 disabled")
        _S.ok = False


def _boundary_flags(model):
    """The one flag set of every layer's deferred FFN boundary, or None when they differ or none defers."""
    flags = set()
    for layer in model.model.language_model.layers:
        if not layer.is_moe_layer or layer.mlp.unpool_gather_boundary is None:
            continue
        kw = layer.mlp.unpool_gather_boundary.jit_kernel_kwargs()
        flags.add(
            (
                bool(kw["post_norm_is_input_scale"]),
                kw["post_weight"] is not None,
                kw["alpha"] is not None,
            )
        )
    return flags.pop() if len(flags) == 1 else None


def _setup(model):
    import torch
    from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (
        make_lamport_peer_store_config,
        split_peer_store_config,
    )
    from flashinfer.gemm.kernels.tgv_gemm_cute_ext import (
        _TGV_CUTE_EXT_CTA_K,
        _get_compiled_cute_ext_kernel,
        _resolve_tactic,
        _to_cute_swap,
    )
    from sglang.kernels.ops.communication.muse_spark_all_gather import MAX_TOKENS
    from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import (
        all_gather_norm_residual_launch_config,
        prepare_all_gather_norm_residual_published,
        publish_plane,
    )
    from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import _pick_tactic
    from sglang.srt.layers.communication.muse_spark_gemm_ag import muse_workspace

    lease = muse_workspace()
    if lease is None or lease.world_size != WORLD:
        logger.warning("hop3s1: S1 needs the TP8 muse_spark lease; disabled")
        return
    plane = publish_plane(lease)
    if plane is None:
        logger.warning("hop3s1: no multicast push plane on the lease; disabled")
        return
    flags = _boundary_flags(model)
    if flags is None:
        logger.warning("hop3s1: the FFN boundaries do not share one flag set; disabled")
        return
    peer = dict(
        multicast_ptr=plane.multicast_ptr,
        epoch_ptr=plane.phase_word_ptr,
        slot_bytes=plane.slot_bytes,
        rank=plane.rank,
        world_size=plane.world_size,
        layout="gather",
    )
    # FlashInfer has no compile-only entry; compile what run_tgv_cute_ext_peer_store launches (the compile key holds
    # no address and no M), without launching it: a launch would store into the live push plane.
    compiled = set()
    tactic = {}
    dev = torch.device("cuda", torch.cuda.current_device())
    w = torch.zeros(NL, KL, dtype=torch.bfloat16, device=dev)
    last = min(MAX_TOKENS, plane.slot_bytes // (H * 2))
    rows = []
    for lo, hi in _SET:
        for m in range(lo, min(hi, last) + 1):
            early = _early(m)
            # The published consumer is the one-CTA-per-row kernel
            if (
                early is None
                or all_gather_norm_residual_launch_config(hidden_size=H, num_tokens=m)[
                    0
                ]
                != 1
            ):
                continue
            x = torch.zeros(m, KL, dtype=torch.bfloat16, device=dev)
            out = torch.empty(m, NL, dtype=torch.bfloat16, device=dev)
            t = _pick_tactic(m, NL, KL)
            tactic[m] = t
            if t not in compiled:
                cfg = make_lamport_peer_store_config(peer_ptrs=None, m=m, n=NL, **peer)
                static, args = split_peer_store_config(cfg)
                cta_m, cta_n, stages, use_2cta = _resolve_tactic(t)
                *_, (a_lead, b_lead, c_lead) = _to_cute_swap(x, w.t(), out, None)
                _get_compiled_cute_ext_kernel(
                    dtype=torch.bfloat16,
                    c_dtype=torch.bfloat16,
                    cta_m=cta_m,
                    cta_n=cta_n,
                    cta_k=_TGV_CUTE_EXT_CTA_K,
                    num_ab_stage=stages,
                    use_2cta=use_2cta,
                    use_pdl=True,
                    has_bias=False,
                    a_leading=a_lead,
                    b_leading=b_lead,
                    c_leading=c_lead,
                    arch="sm_100",
                    peer_store=static,
                    peer_args=args,
                )
                compiled.add(t)
            prepare_all_gather_norm_residual_published(
                lease,
                m,
                H,
                early=early,
                post_norm_is_input_scale=flags[0],
                has_post_weight=flags[1],
                has_gate=flags[2],
            )
            rows.append(m)
    torch.cuda.synchronize()
    _S.lease, _S.peer, _S.tactic, _S.boundary = lease, peer, tactic, flags
    _S.rows = frozenset(rows)
    _S.ok = True
    logger.warning(
        "hop3s1: ready (FlashInfer peer store, tactics %s): rank %d/%d, slot %d B, S1 M %d-%d (%d), tab %s, flags %s",
        sorted(compiled),
        plane.rank,
        plane.world_size,
        plane.slot_bytes,
        min(rows, default=0),
        max(rows, default=0),
        len(rows),
        _TAB,
        flags,
    )


def _gemm_ag_around(orig, *args, **kwargs):
    _S.in_gemm_ag += 1
    try:
        return orig(*args, **kwargs)
    finally:
        _S.in_gemm_ag -= 1


def _gemm_local_around(orig, comm, output, weight):
    if not _S.ok or _S.in_gemm_ag:
        return orig(comm, output, weight)
    import torch
    from flashinfer.gemm.kernels.tgv_gemm_cute_ext import run_tgv_cute_ext_peer_store
    from sglang.srt.layers.quantization.unquant import Bf16GemmRoute, bf16_gemm_route

    if _S.pending is not None:
        raise RuntimeError(
            "hop3s1: the published slice (M=%d) was not consumed before the next unpooler GEMM"
            % _S.pending[1]
        )
    m = output.shape[0]
    if not (
        m in _S.rows
        and comm is _S.lease
        and output.dim() == 2
        and tuple(weight.shape) == (H, KL)
    ):
        return orig(comm, output, weight)
    w_slice = weight[comm.rank * NL : (comm.rank + 1) * NL]
    x = output.contiguous()
    # S1 replaces the served kernel only where the served dispatch runs that same kernel
    if bf16_gemm_route(x, w_slice) is not Bf16GemmRoute.CUTEDSL:
        return orig(comm, output, weight)
    early = _early(m)
    out = torch.empty(m, NL, dtype=torch.bfloat16, device=x.device)
    run_tgv_cute_ext_peer_store(x, w_slice.t(), out, _S.tactic[m], **_S.peer)
    _S.pending = (out.data_ptr(), m, early)
    capturing = torch.cuda.is_current_stream_capturing()
    if (m, capturing) not in _S.seen:
        _S.seen.add((m, capturing))
        logger.warning(
            "hop3s1: engaged M=%d (capture=%s) early %s, FlashInfer peer store tactic %d",
            m,
            capturing,
            early,
            _S.tactic[m],
        )
    return out


def _agn_around(orig, comm, local, stream, *args, **kwargs):
    from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import (
        all_gather_norm_residual_published,
    )

    pending = _S.pending
    if pending is None:
        return orig(comm, local, stream, *args, **kwargs)
    _S.pending = None
    if (
        local.data_ptr() != pending[0]
        or comm is not _S.lease
        or local.shape[0] != pending[1]
    ):
        raise RuntimeError(
            "hop3s1: all_gather_norm_residual got a tensor other than the published slice (M=%d)"
            % pending[1]
        )
    flags = (
        bool(kwargs.get("post_norm_is_input_scale", False)),
        kwargs.get("post_weight") is not None,
        kwargs.get("alpha") is not None,
    )
    if flags != _S.boundary:
        raise RuntimeError(
            "hop3s1: boundary flags %s != setup %s after a published slice"
            % (flags, _S.boundary)
        )
    return all_gather_norm_residual_published(
        comm, local, stream, *args, early=pending[2], **kwargs
    )


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(GEMM_AG, _gemm_ag_around, HookType.AROUND)
    HookRegistry.register(GEMM_LOCAL, _gemm_local_around, HookType.AROUND)
    HookRegistry.register(AG_NORM, _agn_around, HookType.AROUND)
    HOOK_REFUSAL = ""
    logger.warning(
        "hop3s1 plugin loaded: S1 unpooler GEMM -> all-gather norm publish (M %s)", _SET
    )
