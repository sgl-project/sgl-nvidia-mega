# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot ``draft_boundary`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``), with the GEMV part
below. The hooks register with the flag and pass through unless ``gate.on`` says the slot runs.

Each DFlash draft decoder layer ends both of its sublayers the same way: the row-parallel projection (attention
``o_proj``, MLP ``down_proj``) is all-reduced (custom all-reduce, one-shot push), the output side of the layer's
grouped two-tap block convolution is applied (``DFlashGroupedConv.finish``, the Triton grouped convolution), and the
residual add + RMSNorm of the next sublayer runs (SGLang's JIT fused add + RMSNorm; after the MLP of the last layer this
is the model's final norm). That is three kernels per boundary, ten boundaries per draft step.

SGLang's draft layer names these steps: ``DFlashDecoderLayer.defer_boundary_reduce`` decides whether the projections
skip their all-reduce, and ``DFlashDecoderLayer.sublayer_boundary`` finishes a sublayer (the pending all-reduce, the
output convolution and the next residual add + RMSNorm). For a draft forward this slot serves (decided once per forward
in an AROUND hook on ``DFlashDraftModel.forward``, which then runs SGLang's own forward), the layers defer the reduce
and each boundary runs as one kernel (``csrc/draft_ar_norm.cuh``, ``ops/draft_ar_norm``) that performs the same
one-shot push exchange (same plane, protocol and rank-order fp32 sum), the same convolution arithmetic and residual
rounding, and the norm.

Numerics: the all-reduced values, the convolution output and the updated residual are bit-identical to the stock
sequence. The norm reproduces SGLang's JIT fused add + RMSNorm decode schedule (H = 8192, 32-byte vectors, 512 threads
per row): it normalizes the bf16-rounded residual with the same sum-of-squares order and the same output expression,
so the normalized output is bit-identical as well. Engaged only where the stock norm takes that schedule
(``_jit_norm_schedule_ok``). The draft's dtype and work are unchanged.

The slot also replaces, for row blocks of at most ``GEMV_MAX_M`` rows (16; tests/test_draft_gemv.py --bench), each
block convolution's coefficient projection and input-side convolution (``DFlashGroupedConv.prepare``: nn.Linear +
compiled convolution) by one GEMV with the convolution fused (``ops/draft_gemv.conv_in``), and the MLP's merged gate/up
projection + SiLU-and-multiply (``DFlashMLP.gate_up_act``) by one GEMV with the activation fused
(``ops/draft_gemv.swiglu``). Rounding points are the stock ones (bf16 operands, fp32 accumulation, bf16 coefficients /
projections before the convolution / activation); the projections' fp32 summation order differs (tests/test_draft_gemv.py:
error against fp64 equal to stock's). The attention's qkv and output projections keep SGLang's dispatch.

Engaged per forward only for at most ``MAX_ROWS`` rows (64; tests/dist_draft_boundary.py --bench) and only when every
layer has both block convolutions and plain (bf16, unfused) residual RMSNorms, the row count is a whole number of
8-token request blocks, both projections all-reduce over one 2/4/8-rank group (``RowParallelLinear.reduce_group``) whose
stock all-reduce is the custom all-reduce's one-shot push (``GroupCoordinator.all_reduce_method``), the push slot holds
the rows and one cluster fits the plane's default width. Layers with the optional post-attention / post-feed-forward
norms, MLA draft attention and the ROCm fused convolution keep the stock forward. The decision depends only on facts
every rank shares, so all ranks take the same path. Kernels are built and loaded on the first eager call (warm-up before
graph capture); a capture that finds them unloaded runs the stock forward.
"""

from __future__ import annotations

import contextvars
import functools
import logging
from typing import NamedTuple

import torch

from . import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/layernorm/norm.py": ("rmsnorm_schedule",),
    "srt/layers/linear.py": ("ReplicatedLinear", "reduce_group"),
    "srt/batch_invariant_ops/__init__.py": ("is_batch_invariant_mode_enabled",),
    "srt/layers/layernorm.py": ("use_jit_rmsnorm",),
    "srt/models/dflash.py": (
        "DFlashDraftModel",
        "DFlashDecoderLayer",
        "DFlashGroupedConv",
        "DFlashMLP",
        "defer_boundary_reduce",
        "sublayer_boundary",
        "sublayer_boundary(partial)",
        "sublayer_boundary(boundary)",
        "sublayer_boundary(residual)",
        "sublayer_boundary(norm)",
        "PendingBoundary",
        "pending_reduce",
        "coefficients",
        "conv",
        "prepare",
        "gate_up_act",
        "is_plain_rmsnorm",
        "draft_config",
        "embed_tokens",
        "use_hc",
        "input_adapter",
        "output_adapter",
        "post_self_attn_layernorm",
        "post_feedforward_layernorm",
        "attention_conv",
        "mlp_conv",
        "fused",
        "taps",
        "num_groups",
        "kernel_projection",
        "base_kernel",
    ),
    "srt/speculative/dflash_utils.py": ("is_mla",),
    "srt/distributed/parallel_state.py": ("all_reduce_method", "ca_comm"),
    "srt/distributed/device_communicators/custom_all_reduce_v2.py": (
        "CustomAllReduceV2",
        "uses_one_shot_push",
    ),
    "srt/layers/quantization/unquant.py": ("UnquantizedLinearMethod",),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
}


logger = logging.getLogger(__name__)

NAME = "draft_boundary"
_DM = "sglang.srt.models.dflash."
TARGET = _DM + "DFlashDraftModel.forward"
BLOCK = 8

_state: dict = {"loaded": set()}


class _Engaged(NamedTuple):
    """One draft forward this slot serves: its layers, convolutions and MLPs (by id), the push plane's
    communicator, and whether the GEMV projections run."""

    layers: frozenset
    convs: frozenset
    mlps: frozenset
    comm: object
    use_gemv: bool


# Set for the duration of a served DFlashDraftModel.forward; the layer hooks read it.
_ENGAGED: contextvars.ContextVar = contextvars.ContextVar(
    "draft_boundary_engaged", default=None
)


# Why the hook did not register at plugin load ("" once it did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"
# The row bounds (tuned with tests/dist_draft_boundary.py and tests/test_draft_gemv.py --bench)
MAX_ROWS = 64
GEMV_MAX_M = 16


def _on() -> bool:
    from .. import gate

    return gate.on(NAME)


def _plain_residual_norm(norm) -> bool:
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.models.dflash import is_plain_rmsnorm

    # A DFlash draft norm never fuses an input quantization (RMSNorm.fuse_input_quant has no DFlash caller).
    return (
        is_plain_rmsnorm(norm)
        # the boundary kernel reproduces the JIT fused add + RMSNorm the stock norm takes when this is set
        and bool(norm.use_jit_rmsnorm)
        and norm.weight.is_contiguous()
        and not is_batch_invariant_mode_enabled()
    )


@functools.lru_cache(maxsize=None)
def _jit_norm_schedule_ok(hdim: int, rows: int) -> bool:
    """The stock fused add + RMSNorm takes the JIT decode schedule (32-byte vectors, 512 threads per row, one row per
    CTA) at this row count, with H = 8192: the reduction order the boundary kernel reproduces."""
    from sglang.kernels.ops.layernorm.norm import rmsnorm_schedule

    decode, _prefill, threshold = rmsnorm_schedule(int(hdim), 2, True)
    return (
        int(hdim) == 8192
        and int(rows) <= int(threshold)
        and (decode.vec_bytes, decode.threads_per_row, decode.rows_per_cta)
        == (32, 512, 1)
    )


def _stock_ar_is_one_shot_push(group, tensor: torch.Tensor) -> bool:
    """True when ``group.all_reduce(tensor)`` resolves to the custom all-reduce's one-shot push."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    ca = group.ca_comm
    return (
        isinstance(ca, CustomAllReduceV2)
        and group.all_reduce_method(tensor) == "ca"
        and ca.uses_one_shot_push(tensor.numel() * tensor.element_size())
    )


def _model_eligible(model, hidden: torch.Tensor):
    """(reason, context) for one draft forward."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    from .ops import draft_ar_norm as op

    m, hdim = hidden.shape
    if m == 0 or m % BLOCK:
        return "rows not whole request blocks", None
    if m > MAX_ROWS:
        return "rows above MAX_ROWS", None
    if hidden.dtype != torch.bfloat16 or not hidden.is_cuda:
        return "hidden dtype", None
    if not _jit_norm_schedule_ok(hdim, m):
        return "norm schedule", None
    if model.draft_config.is_mla:
        return "mla draft", None
    if model.use_hc:
        return "hc draft", None
    # A draft narrower than its target runs its layers at its own width, not the width of the hidden checked here
    if (
        type(model.input_adapter) is not torch.nn.Identity
        or type(model.output_adapter) is not torch.nn.Identity
    ):
        return "narrow draft", None
    layers = list(model.layers)
    for ly in layers:
        if (
            ly.post_self_attn_layernorm is not None
            or ly.post_feedforward_layernorm is not None
        ):
            return "post sublayer norm", None
    norms = (
        [ly.input_layernorm for ly in layers]
        + [ly.post_attention_layernorm for ly in layers]
        + [model.norm]
    )
    if not all(_plain_residual_norm(n) for n in norms):
        return "norm configuration", None
    group = None
    for ly in layers:
        if ly.attention_conv is None or ly.mlp_conv is None:
            return "no block convolution", None
        for conv in (ly.attention_conv, ly.mlp_conv):
            if (
                conv.taps != 2
                or conv.group_size != 16
                or conv.block_size != BLOCK
                or conv.base_kernel.dtype != torch.bfloat16
                or conv.fused
            ):
                return "convolution shape", None
        for lin in (ly.self_attn.o_proj, ly.mlp.down_proj):
            # None under sequence parallelism or with no plain group all-reduce
            g = lin.reduce_group()
            if g is None or (group is not None and g is not group):
                return "reduce configuration", None
            group = g
    comm = group.ca_comm
    if (
        group.world_size not in (2, 4, 8)
        or not isinstance(comm, CustomAllReduceV2)
        or comm.disabled
    ):
        return "no custom all-reduce", None
    probe = torch.empty((m, hdim), dtype=torch.bfloat16, device=hidden.device)
    if not _stock_ar_is_one_shot_push(group, probe):
        return "stock all-reduce not one-shot push", None
    cluster = op.cluster_for(m)
    if (
        m * hdim * 2 > op.max_push_bytes(comm)
        or int(comm.config.num_push_blocks) < cluster
    ):
        return "rows above push plane capacity", None
    key = (hdim, group.world_size, op.use_pdl(), cluster, hidden.device.index)
    if torch.cuda.is_current_stream_capturing():
        if key not in _state["loaded"]:
            return "kernel not loaded before graph capture", None
    else:
        op.module(hdim, group.world_size, op.use_pdl(), cluster)
        _state["loaded"].add(key)
    return None, comm


def _gemv_eligible(model, m: int) -> bool:
    if m > GEMV_MAX_M or m % BLOCK:
        return False
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    from .ops import draft_gemv

    # A token tile whose ring does not fit the device's per-block shared memory (227 KiB on sm_103)
    # keeps the stock projections instead of failing at the kernel's launch.
    if not all(
        draft_gemv.fits(draft_gemv.token_tile(m), epi, torch.cuda.current_device())
        for epi in (draft_gemv.EPI_CONV, draft_gemv.EPI_SWIGLU)
    ):
        bed.count(NAME, "draft_gemv: token tile exceeds the device's shared memory")
        return False
    for ly in model.layers:
        for conv in (ly.attention_conv, ly.mlp_conv):
            kp = conv.kernel_projection
            # SGLang builds it as a ReplicatedLinear (unquantized: one [out, in] bf16 weight, no bias); only the
            # weight is read
            if type(kp) is torch.nn.Linear:
                kp_ok = True
            else:
                from sglang.srt.layers.linear import ReplicatedLinear

                kp_ok = type(kp) is ReplicatedLinear and isinstance(
                    kp.quant_method, UnquantizedLinearMethod
                )
            if (
                not kp_ok
                or kp.bias is not None
                or kp.weight.dtype != torch.bfloat16
                or not kp.weight.is_contiguous()
            ):
                return False
        gu = ly.mlp.gate_up_proj
        if (
            not isinstance(gu.quant_method, UnquantizedLinearMethod)
            or gu.bias is not None
            or (gu.weight.dtype != torch.bfloat16)
            or not gu.weight.is_contiguous()
        ):
            return False
    return True


def _gemv_ready(m: int, device) -> bool:
    """Build and load the GEMV kernels outside graph capture; inside a capture only report whether they are."""
    from .ops import draft_gemv

    key = ("gemv", draft_gemv.token_tile(m), draft_gemv.use_pdl(), device.index)
    if key in _state["loaded"]:
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    t = draft_gemv.token_tile(m)
    for epi, boxes in ((draft_gemv.EPI_CONV, 4), (draft_gemv.EPI_SWIGLU, 2)):
        draft_gemv.module(
            t,
            draft_gemv.Tactic.parse(draft_gemv.DEFAULTS[epi]),
            boxes,
            epi,
            draft_gemv.use_pdl(),
        )
    _state["loaded"].add(key)
    return True


_ARGS = (
    "input_ids",
    "positions",
    "forward_batch",
    "input_embeds",
    "get_embedding",
    "pp_proxy_tensors",
)


def draft_forward(original, model, *args, **kwargs):
    """AROUND DFlashDraftModel.forward: decide once for the forward, then run SGLang's forward with the layer hooks
    engaged (or not)."""
    bound = dict(zip(_ARGS, args))
    bound.update(kwargs)
    hidden = bound.get("input_embeds")
    if (
        set(bound) - set(_ARGS)
        or hidden is None
        or bound.get("get_embedding")
        or bound.get("pp_proxy_tensors") is not None
        or model.embed_tokens is not None
        or hidden.dim() != 2
    ):
        bed.count(NAME, "stock:call form")
        return original(model, *args, **kwargs)
    reason, comm = _model_eligible(model, hidden)
    if reason is not None:
        bed.count(NAME, "stock:" + reason)
        return original(model, *args, **kwargs)
    m = hidden.shape[0]
    use_gemv = _gemv_eligible(model, m) and _gemv_ready(m, hidden.device)
    bed.count(NAME, f"fused:rows={m}:tp={comm.world_size}:gemv={int(use_gemv)}")
    layers = list(model.layers)
    token = _ENGAGED.set(
        _Engaged(
            layers=frozenset(id(ly) for ly in layers),
            convs=frozenset(
                id(c) for ly in layers for c in (ly.attention_conv, ly.mlp_conv)
            ),
            mlps=frozenset(id(ly.mlp) for ly in layers),
            comm=comm,
            use_gemv=use_gemv,
        )
    )
    try:
        return original(model, *args, **kwargs)
    finally:
        _ENGAGED.reset(token)


def _engaged_for(layer):
    e = _ENGAGED.get()
    return e if e is not None and id(layer) in e.layers else None


def defer_boundary_reduce(original, layer, hidden_states):
    """AROUND DFlashDecoderLayer.defer_boundary_reduce: a served layer leaves both all-reduces to its boundaries."""
    if _engaged_for(layer) is not None:
        return True
    return original(layer, hidden_states)


def _coef_view(kern: torch.Tensor):
    """(base tensor, element offset, row stride) of the output-side coefficient view ``prepare`` returns."""
    base = kern._base if kern._base is not None else kern
    if (
        not base.is_contiguous()
        or kern.dim() != 3
        or kern.stride(2) != 1
        or kern.stride(1) != kern.shape[2]
    ):
        return None
    return base, kern.storage_offset() - base.storage_offset(), kern.stride(0)


def sublayer_boundary(original, layer, partial, *, boundary, residual, norm):
    """AROUND DFlashDecoderLayer.sublayer_boundary: a served layer's deferred boundary in one kernel (the all-reduce,
    the output convolution, the residual add and the norm); the norm updates ``residual`` in place, as the stock fused
    add + RMSNorm does."""
    e = _engaged_for(layer)
    if e is None or boundary.pending_reduce is None:
        return original(layer, partial, boundary=boundary, residual=residual, norm=norm)
    from .ops import draft_ar_norm as op

    coef = _coef_view(boundary.coefficients)
    if coef is None:
        # Not the in-place layout the boundary kernel reads (e.g. not a view of one contiguous projection output):
        # read a contiguous copy of the same values instead.
        bed.count(NAME, "coefficients copied")
        kern = boundary.coefficients
        flat = kern.reshape(-1, kern.shape[-2], kern.shape[-1]).contiguous()
        coef = (flat, 0, flat.stride(0))
    base, off, stride = coef
    out = op.run(
        e.comm,
        partial,
        base,
        off,
        stride,
        boundary.conv.base_kernel[1],
        residual,
        norm.weight,
        norm.variance_epsilon,
    )
    return out, residual


def conv_prepare(original, conv, hidden_states):
    """AROUND DFlashGroupedConv.prepare: the coefficient projection and the input-side convolution in one GEMV; the
    output-side coefficients are returned as the same view of the projection the stock prepare returns."""
    e = _ENGAGED.get()
    if e is None or not e.use_gemv or id(conv) not in e.convs:
        return original(conv, hidden_states)
    from .ops import draft_gemv

    h_conv, coef = draft_gemv.conv_in(
        hidden_states, conv.kernel_projection.weight, conv.base_kernel[0]
    )
    m = hidden_states.shape[0]
    return h_conv, coef.view(m, 2, conv.taps, conv.num_groups)[:, 1]


def gate_up_act(original, mlp, x):
    """AROUND DFlashMLP.gate_up_act: the merged gate/up projection and SiLU-and-multiply in one GEMV."""
    e = _ENGAGED.get()
    if e is None or not e.use_gemv or id(mlp) not in e.mlps:
        return original(mlp, x)
    from .ops import draft_gemv

    return draft_gemv.swiglu(x, mlp.gate_up_proj.weight)


_HOOKS = (
    (TARGET, draft_forward),
    (_DM + "DFlashDecoderLayer.defer_boundary_reduce", defer_boundary_reduce),
    (_DM + "DFlashDecoderLayer.sublayer_boundary", sublayer_boundary),
    (_DM + "DFlashGroupedConv.prepare", conv_prepare),
    (_DM + "DFlashMLP.gate_up_act", gate_up_act),
)


def register() -> bool:
    """Register the hooks (they pass through while the slot is off); returns False: nothing runs before the flag's
    build decides."""
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for target, fn in _HOOKS:

        def hook(original, *args, _name=fn.__name__, **kwargs):
            if not args or not _on():
                return original(*args, **kwargs)
            return globals()[_name](original, *args, **kwargs)

        HookRegistry.register(target, hook, HookType.AROUND)
    HOOK_REFUSAL = ""
    return False
