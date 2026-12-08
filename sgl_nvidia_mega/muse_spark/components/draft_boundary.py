# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Component ``draft_boundary`` (env ``MUSE_VR_DRAFT_BOUNDARY=1``, default off).

Each DFlash draft decoder layer ends both of its sublayers the same way: the row-parallel projection (attention
``o_proj``, MLP ``down_proj``) is all-reduced (custom all-reduce, one-shot push), the output side of the layer's
grouped two-tap block convolution is applied (``DFlashGroupedConv.finish``, the Triton grouped convolution), and the
residual add + RMSNorm of the next sublayer runs (SGLang's JIT fused add + RMSNorm; after the MLP of the last layer this
is the model's final norm). That is three kernels per boundary, ten boundaries per draft step.

This component runs the draft model's forward (an AROUND hook on ``DFlashDraftModel.forward``) with the projections'
all-reduce deferred, and replaces each triple with one kernel (``csrc/draft_ar_norm.cuh``, ``ops/draft_ar_norm``)
that performs the same one-shot push exchange (same plane, protocol and rank-order fp32 sum), the same convolution
arithmetic and residual rounding, and the norm. Every other part of the forward (input embedding norm, the input-side
convolution, attention, MLP projections) is SGLang's own code, called in the same order.

Numerics: the all-reduced values, the convolution output and the updated residual are bit-identical to the stock
sequence. The norm reproduces SGLang's JIT fused add + RMSNorm decode schedule (H = 8192, 32-byte vectors, 512 threads
per row): it normalizes the bf16-rounded residual with the same sum-of-squares order and the same output expression,
so the normalized output is bit-identical as well. Engaged only where the stock norm takes that schedule
(``_jit_norm_schedule_ok``). The draft's dtype and work are unchanged.

``MUSE_VR_DRAFT_GEMV=1`` (default off; only with this component) also replaces, for row blocks of at most
``MUSE_VR_DRAFT_GEMV_MAX_M`` rows (default 16; tunable, tests/test_draft_gemv.py --bench), each block convolution's
coefficient projection and input-side convolution (nn.Linear + compiled convolution) by one GEMV with the convolution
fused (``ops/draft_gemv.conv_in``), and the MLP's merged gate/up projection + SiLU-and-multiply by one GEMV with the
activation fused (``ops/draft_gemv.swiglu``). Rounding points are the stock ones (bf16 operands, fp32 accumulation,
bf16 coefficients / projections before the convolution / activation); the projections' fp32 summation order differs
(tests/test_draft_gemv.py: error against fp64 equal to stock's). The attention's qkv and output projections keep
SGLang's dispatch (tests/test_draft_gemv.py also times the plain GEMV against the kernels the server selects for them).

``MUSE_VR_DRAFT_QK=1`` (default off; only with this component) runs each layer's attention (``DFlashAttention.forward``,
pinned revision, table QK-norm + RoPE path) with ``ops/draft_qk.qk_norm_rope_qout`` in place of
``table_qk_norm_rope_``: the same per-head arithmetic (bit-identical QKV, tests/test_draft_qk.py), and the rotated query
heads are also written to a contiguous tensor that is handed to the attention layer, so the backend's copy of the
strided query view into a contiguous tensor is a no-op. Engaged when every layer uses that path with bf16 projections,
no value scale and no attention sinks.

``MUSE_VR_DRAFT_QK_WIDE=1`` (default off; only with this component) uses the same query/key call where this
component steps aside (for example above ``MUSE_VR_DRAFT_BOUNDARY_MAX_ROWS`` rows): SGLang's draft forward runs
unchanged except that each layer's attention is ``DFlashAttention.forward`` (pinned revision) with
``ops/draft_qk.qk_norm_rope_qout`` in place of ``table_qk_norm_rope_`` and the contiguous query handed to the
attention layer; the output projection keeps its all-reduce. Same eligibility as ``MUSE_VR_DRAFT_QK``; outputs are
bit-identical to the stock forward (tests/test_draft_qk.py ``--config``).

Engaged per forward only for at most ``MUSE_VR_DRAFT_BOUNDARY_MAX_ROWS`` rows (default 64; tunable,
tests/dist_draft_boundary.py --bench) and only when every layer has both block convolutions and plain (bf16,
unfused) residual RMSNorms, the row count is a whole number of 8-token request blocks, the projections' stock
all-reduce would be the custom all-reduce's one-shot push on a 2/4/8-rank group, no sequence-parallel or reduce
override is active, the push slot holds the rows and one cluster fits the plane's default width (the push plane uses
SGLang's single-EpochCounter protocol). Layers with the optional post-attention / post-feed-forward norms, MLA draft
attention, the ROCm fused convolution and attention without KV-cache writes keep the stock forward. The decision depends only on facts every rank shares,
so all ranks take the same path. Kernels are built and loaded on the first eager call (warm-up before graph capture);
a capture that finds them unloaded runs the stock forward.
"""

from __future__ import annotations

import contextlib
import functools
import logging

import torch

from . import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    # muse_gfx95_like: dflash.py imports it from speculative/dflash_candidate_topk.py (sgl-project/sglang#55936);
    # _muse_gfx95_like before that
    "srt/models/dflash.py": (
        "DFlashAttention",
        "_is_npu",
        "muse_gfx95_like|_muse_gfx95_like",
    ),
    "kernels/ops/layernorm/norm.py": ("_schedule_rmsnorm",),
    "srt/layers/linear.py": ("ReplicatedLinear",),
    "srt/batch_invariant_ops/__init__.py": ("is_batch_invariant_mode_enabled",),
    "srt/layers/layernorm.py": ("RMSNorm",),
    "srt/layers/moe/utils.py": ("should_skip_mlp_all_reduce",),
    "srt/runtime_context.py": ("get_parallel", "get_forward"),
    "srt/distributed/*.py": ("get_tp_group",),
    "srt/distributed/device_communicators/custom_all_reduce_v2.py": (
        "CustomAllReduceV2",
    ),
    "srt/layers/quantization/unquant.py": ("UnquantizedLinearMethod",),
    "srt/layers/logits_processor.py": ("LogitsProcessorOutput",),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
}


logger = logging.getLogger(__name__)

NAME = "draft_boundary"  # env MUSE_VR_DRAFT_BOUNDARY
TARGET = "sglang.srt.models.dflash.DFlashDraftModel.forward"
BLOCK = 8

# sha256 of the SGLang sources (relative to the directory holding the ``sglang`` package) whose behaviour the fused
# forward reproduces: the draft model (forward, layers, convolution), the row-parallel linear and its all-reduce
# dispatch, the RMSNorm module, the custom all-reduce (plane, protocol, kernel), the convolution's compiled source and
# the draft QK-norm + RoPE kernel.
# SGLang daba845f and 11249fb5 (the files that differ between them change only ROCm gfx1250 / Gemma-4 / Domino /
# draft-MoE paths this forward does not take): the boundary kernel follows their push-plane protocol (one EpochCounter
# per plane) and JIT RMSNorm arithmetic, which older revisions do not share.
PINS = {
    "sglang/srt/models/dflash.py": (
        "34caa778612fb687c067a3bcdd0d80c5fbef988a9057ddeb133ddd5b5d35fed6",
        "e4c457ec5d99e068c7fdf8be828e749ca5de091c0a60cc98ec546ba12393798f",
        # SGLang 51d9f3de: Q roped into its own buffer (same values handed to the backend); candidate top-k moved out
        "4bb8aec43b17d702116a82f981c6f90c6ee1101330dfed85d125db6c17766d6f",
    ),
    "sglang/srt/layers/linear.py": (
        "8e8cc216c3153d05ac719f63c31ee9ddb19a82636172e1f650c6183440c5ca9e",
        # SGLang 51d9f3de: in symmetric memory a bias is added after the GEMM; the boundary runs that same forward
        "e5d12b1b59266db015f6a8db41a0caa34b3d58365f0a24412c182e424bd16268",
    ),
    "sglang/srt/distributed/parallel_state.py": (
        "621a6deea93926dfec467d35c8cd555438a68dc945ced0457b47190eb733a11e",
        "86d9a936f9e6b19defbae695a16ce55be54e9f7486d596b133c8bf265d045ff0",
        # SGLang 51d9f3de: XPU all-reduce record and a push-comm reset at teardown only
        "e1985d046a0c69bbf24a90745a4f627b350e8f1a64a2c1782d4d734083722933",
    ),
    "sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py": (
        "2a599c86cec5dd5eb0e4d443ce9192a8db980b131f5014df66590519017f5cf0",
        "1e25469a3d10d515615cf1974595d034aadc61d89f7be3fa9961af2ce3aeb678",
    ),
    "sglang/srt/distributed/device_communicators/symm_workspace.py": "96aa3a649b0539d87847aabaa541ce804925a25df70cf58c760f3dd56e0f7e58",
    "sglang/kernels/jit/csrc/distributed/custom_all_reduce.cuh": (
        "fc38106be27066e0c691ce93e3b42435fb9b23f41830dd748104442d79c4915b",
        "4a8f1b2d031ed6258b79e5d8a9d7841af9a898ce6b1d52a0cc226e74409f764b",
    ),
    "sglang/kernels/jit/include/sgl_kernel/distributed/communicator.cuh": "43315a3609675cc012be57e88622d19c2fa373126d03de018f87ef371e82f27b",
    "sglang/kernels/jit/include/sgl_kernel/vec.cuh": "d8a34fa6bdf7bce6c3d68345aa5cda97fa793187365a57767ce29a5625ecf7f1",
    "sglang/kernels/jit/include/sgl_kernel/warp.cuh": "264e64c3f386a70de938ed831f05f7a5f3c4b3ed9cfea58e1fbad433a8f860db",
    "sglang/srt/layers/layernorm.py": (
        "83a1ffb2cfbbc9bbf12e32f73358114cb031a4678394fc04957a42c5015a8d34",
        # SGLang 51d9f3de: AITER flags read through use_aiter() (ROCm only)
        "8a82b8c82696f6aee8d24db5ecc7536b6dc666b92e2d84b57f573efce0416ad9",
    ),
    "sglang/kernels/ops/layernorm/norm.py": "69f1aa9fa8cf9cd085f68953ce39949e40dd213963fc25210a1a778b507b50fa",
    "sglang/kernels/jit/csrc/elementwise/rmsnorm.cuh": "7258cf021d9a9cfb2384bdeba20e01f254fd9d0b111a24c3d5828aaec8d2e9ac",
    "sglang/kernels/ops/speculative/dflash.py": "4b1e2eeed02c1d69dc280e42b5fff92f81676931a79b944ed7a32913ddac1a64",
    "sglang/kernels/ops/attention/table_qk_norm_rope.py": (
        "73f54e915e4acb814d447a4d4cba3288aa94e8925904e1ad7e4e1aa20a1eddb2",
        # SGLang 51d9f3de: optional q_out (Q stored to its own rows); same arithmetic
        "4ddfcb4fedf04af4c15d700b68fcc1b56964df866411e553e288ad8c805551d9",
    ),
    "sglang/srt/layers/moe/utils.py": (
        "6b38a0a23acbba4df2b12a58757209b6c50bebec59b42909c908134a0263cea8",
        "8f99d433a91690a59aeab976e2727cd1d1b0e7c0a794efdf0d0f4c72aaf31442",
    ),
    "sglang/srt/speculative/dflash_utils.py": (
        "3f8f2b53947447792f44eaa8f93f73ab21638457cc44fd165bc3d10956a1bb24",
        "a60b899a620cc649fbcae6a7521c28f982e2261b8fca3a4773340fa77cddd355",
        # SGLang 51d9f3de: the verify mask policy resolves the backend with resolve() (not used here)
        "f0c8ead6c08ff3b8b9440a123ee1d1de17ae4afa1d11e651cbc19b843d8ad5e3",
    ),
    "sglang/srt/model_executor/forward_context.py": "9e4b468adb67e141496cc2e9c3c3b1649e6aabd421628dd13edfcdc0723537b3",
    "sglang/srt/layers/quantization/unquant.py": (
        "49a49b25c42438d47d9ec58dd2944b0bade0dc5e45c45912eb48897e846dd84f",
        "28fb838441bc80bdbaffe33e320ae7a5b53a382b0ff54ef0b6c6652d42a52447",
        # SGLang 51d9f3de: AITER flag read through use_aiter() (ROCm only)
        "69ceecffc0584079a8f00edccb0726e71f56c5ede11ab4939c1032e4cb1a0884",
    ),
}

_state: dict = {"loaded": set()}


def enabled() -> bool:
    return bed.enabled(NAME)


def pins_match() -> tuple[bool, str]:
    for rel, want in PINS.items():
        if not bed.pinned(rel, want):
            return False, f"{rel} differs from the pinned revision"
    return True, "ok"


@contextlib.contextmanager
def _deferred_reduce(linear):
    """Run ``linear`` (a RowParallelLinear) without its all-reduce for the duration of the block."""
    own = linear.__dict__.get("forward")
    linear.forward = functools.partial(linear.forward, skip_all_reduce=True)
    try:
        yield
    finally:
        if own is None:
            del linear.forward
        else:
            linear.forward = own


def _plain_residual_norm(norm) -> bool:
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.layernorm import RMSNorm

    return (
        type(norm) is RMSNorm
        and norm.has_weight
        and not norm.cast_x_before_out_mul
        and not getattr(norm, "fp32_residual", False)
        and norm.variance_size_override is None
        and getattr(norm, "_quant_linear", None) is None
        and getattr(norm, "override_orig_dtype", None) is None
        # the boundary kernel reproduces the JIT fused add + RMSNorm the stock norm takes when this is set
        and bool(getattr(norm, "use_jit_rmsnorm", False))
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.is_contiguous()
        and not is_batch_invariant_mode_enabled()
    )


@functools.lru_cache(maxsize=None)
def _jit_norm_schedule_ok(hdim: int, rows: int) -> bool:
    """The stock fused add + RMSNorm takes the JIT decode schedule (32-byte vectors, 512 threads per row, one row per
    CTA) at this row count, with H = 8192: the reduction order the boundary kernel reproduces."""
    from sglang.kernels.ops.layernorm.norm import _schedule_rmsnorm

    decode, _prefill, threshold = _schedule_rmsnorm(int(hdim), 2, True)
    return (
        int(hdim) == 8192
        and int(rows) <= int(threshold)
        and (decode.vec_bytes, decode.threads_per_row, decode.rows_per_cta)
        == (32, 512, 1)
    )


def _reduce_group(linear):
    """The group RowParallelLinear.forward would all-reduce ``linear``'s output over (pinned revision), or None when
    it would not use a plain group all-reduce."""
    from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
    from sglang.srt.runtime_context import get_parallel

    if (
        linear.use_decode_attn_tp
        or should_skip_mlp_all_reduce()
        or not linear.reduce_results
    ):
        return None
    if linear.use_dp_attention_reduce:
        return get_parallel().attn_tp_group
    if linear.parallel_group == "tp":
        return get_parallel().tp_group
    from sglang.srt.distributed import get_tp_group

    return get_tp_group()


def _model_eligible(model, hidden: torch.Tensor):
    """(reason, context) for one draft forward."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.runtime_context import get_forward

    from .ar_attn_boundary import _stock_ar_is_one_shot_push
    from .ops import draft_ar_norm as op

    m, hdim = hidden.shape
    if m == 0 or m % BLOCK:
        return "rows not whole request blocks", None
    if m > bed.env_int("MUSE_VR_DRAFT_BOUNDARY_MAX_ROWS", 64):
        return "rows above MUSE_VR_DRAFT_BOUNDARY_MAX_ROWS", None
    if hidden.dtype != torch.bfloat16 or not hidden.is_cuda:
        return "hidden dtype", None
    if get_forward().sp_active:
        return "sequence parallel", None
    if not _jit_norm_schedule_ok(hdim, m):
        return "norm schedule", None
    if getattr(getattr(model, "draft_config", None), "is_mla", False):
        return "mla draft", None
    layers = list(model.layers)
    for ly in layers:
        if (
            getattr(ly, "post_self_attn_layernorm", None) is not None
            or getattr(ly, "post_feedforward_layernorm", None) is not None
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
                or getattr(conv, "fused", False)
            ):
                return "convolution shape", None
        for lin in (ly.self_attn.o_proj, ly.mlp.down_proj):
            g = _reduce_group(lin)
            if g is None or (group is not None and g is not group):
                return "reduce configuration", None
            group = g
    comm = getattr(group, "ca_comm", None)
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


def _boundary(comm, partial, coef, conv, residual, norm):
    """``coef``: (base tensor, element offset of the output-side coefficients, row stride)."""
    from .ops import draft_ar_norm as op

    base, off, stride = coef
    return op.run(
        comm,
        partial,
        base,
        off,
        stride,
        conv.base_kernel[1],
        residual,
        norm.weight,
        norm.variance_epsilon,
    )


def _prepare(conv, h, use_gemv):
    """The input-side convolution of ``h`` and the output-side coefficients as (base, offset, row stride)."""
    if use_gemv:
        from .ops import draft_gemv

        h_conv, coef = draft_gemv.conv_in(
            h, conv.kernel_projection.weight, conv.base_kernel[0]
        )
        groups = coef.shape[1] // 4
        return h_conv, (coef, 2 * groups, 4 * groups)
    h_conv, kern = conv.prepare(h)
    cv = _coef_view(kern)
    if cv is None:
        # Not the in-place layout the boundary kernel reads (e.g. not a view of one contiguous projection output):
        # read a contiguous copy of the same values instead.
        bed.count(NAME, "coefficients copied")
        flat = kern.reshape(-1, kern.shape[-2], kern.shape[-1]).contiguous()
        cv = (flat, 0, flat.stride(0))
    return h_conv, cv


def _gemv_eligible(model, m: int) -> bool:
    if (
        not bed.flag("draft_gemv")
        or m > bed.env_int("MUSE_VR_DRAFT_GEMV_MAX_M", 16)
        or m % BLOCK
    ):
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
                    getattr(kp, "quant_method", None), UnquantizedLinearMethod
                )
            if (
                not kp_ok
                or getattr(kp, "bias", None) is not None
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


def _qk_eligible(model, flag_name: str = "draft_qk") -> bool:
    if not bed.flag(flag_name):
        return False
    import sglang.srt.models.dflash as d
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    # the ROCm Muse path writes K / V into rows of their own (kv_out), which this query/key call does not
    if d._is_npu or getattr(
        d, "muse_gfx95_like", getattr(d, "_muse_gfx95_like", False)
    ):
        return False
    for ly in model.layers:
        a = ly.self_attn
        if (
            type(a) is not d.DFlashAttention
            or not a.use_table_qk_norm_rope
            or a.v_scale is not None
            or (a.attention_sink_bias is not None)
            # without KV-cache writes the stock call passes save_kv_cache=False, which this path does not
            or not a.save_kv_cache
        ):
            return False
        qp = a.qkv_proj
        if (
            not isinstance(qp.quant_method, UnquantizedLinearMethod)
            or qp.weight.dtype != torch.bfloat16
        ):
            return False
        for w in (a.q_norm.weight, a.k_norm.weight):
            if (
                w.dtype != torch.bfloat16
                or not w.is_contiguous()
                or w.numel() != a.head_dim
            ):
                return False
    return True


def _qk_ready(device) -> bool:
    """The Triton kernel is compiled on its first (eager) call; inside a capture only use it once that has happened."""
    key = ("qk", device.index)
    if key in _state["loaded"]:
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    _state["loaded"].add(key)
    return True


def _attention_qk(attn, positions, hidden_states, forward_batch):
    """DFlashAttention.forward (pinned revision, table QK-norm + RoPE path, no value scale, no sinks) with the query
    heads handed to the attention layer as a contiguous tensor; o_proj without its all-reduce."""
    from .ops.draft_qk import qk_norm_rope_qout

    qkv, _ = attn.qkv_proj(hidden_states)
    q = qk_norm_rope_qout(
        qkv,
        positions,
        attn.q_norm.weight,
        attn.k_norm.weight,
        attn.rotary_emb.cos_sin_cache,
        attn.num_heads,
        attn.num_kv_heads,
        attn.head_dim,
        attn.q_norm.variance_epsilon,
    )
    _, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    out = attn.attn(q.view(q.shape[0], attn.q_size), k, v, forward_batch)
    out, _ = attn.o_proj(out, skip_all_reduce=True)
    return out


def _attention_qk_full(attn, positions, hidden_states, forward_batch):
    """DFlashAttention.forward (pinned revision, table QK-norm + RoPE path, no value scale, no sinks) with the query
    heads handed to the attention layer as a contiguous tensor; everything else as stock (o_proj with its all-reduce)."""
    from .ops.draft_qk import qk_norm_rope_qout

    qkv, _ = attn.qkv_proj(hidden_states)
    q = qk_norm_rope_qout(
        qkv,
        positions,
        attn.q_norm.weight,
        attn.k_norm.weight,
        attn.rotary_emb.cos_sin_cache,
        attn.num_heads,
        attn.num_kv_heads,
        attn.head_dim,
        attn.q_norm.variance_epsilon,
    )
    _, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    out = attn.attn(q.view(q.shape[0], attn.q_size), k, v, forward_batch)
    out = attn.apply_attention_output(out, hidden_states)
    out, _ = attn.o_proj(out)
    return out


@contextlib.contextmanager
def _qk_wide_layers(model):
    """For the duration of one stock draft forward: each layer's attention module runs ``_attention_qk_full``
    (an instance attribute shadowing the class method; removed again on exit, also on an exception)."""
    patched = []
    try:
        for ly in model.layers:
            a = ly.self_attn

            def fwd(positions, hidden_states, forward_batch, _a=a):
                return _attention_qk_full(_a, positions, hidden_states, forward_batch)

            a.forward = fwd
            patched.append(a)
        yield
    finally:
        for a in patched:
            del a.forward


def _fused_forward(
    model, positions, hidden, forward_batch, comm, use_gemv, use_qk=False
):
    """DFlashDraftModel.forward (pinned revision) with the layer boundaries fused."""
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput

    layers = list(model.layers)
    residual = hidden
    h = layers[0].input_layernorm(hidden)
    for i, layer in enumerate(layers):
        h_conv, coef = _prepare(layer.attention_conv, h, use_gemv)
        if use_qk:
            partial = _attention_qk(layer.self_attn, positions, h_conv, forward_batch)
        else:
            with _deferred_reduce(layer.self_attn.o_proj):
                partial = layer.self_attn(
                    positions=positions,
                    hidden_states=h_conv,
                    forward_batch=forward_batch,
                )
        h = _boundary(
            comm,
            partial,
            coef,
            layer.attention_conv,
            residual,
            layer.post_attention_layernorm,
        )
        h_conv, coef = _prepare(layer.mlp_conv, h, use_gemv)
        if use_gemv:
            from .ops import draft_gemv

            act = draft_gemv.swiglu(h_conv, layer.mlp.gate_up_proj.weight)
            partial, _ = layer.mlp.down_proj(act, skip_all_reduce=True)
        else:
            with _deferred_reduce(layer.mlp.down_proj):
                partial = layer.mlp(h_conv)
        nxt = layers[i + 1].input_layernorm if i + 1 < len(layers) else model.norm
        h = _boundary(comm, partial, coef, layer.mlp_conv, residual, nxt)
    return LogitsProcessorOutput(next_token_logits=None, hidden_states=h)


_ARGS = (
    "input_ids",
    "positions",
    "forward_batch",
    "input_embeds",
    "get_embedding",
    "pp_proxy_tensors",
)


def draft_forward(original, model, *args, **kwargs):
    bound = dict(zip(_ARGS, args))
    bound.update(kwargs)
    hidden = bound.get("input_embeds")
    if (
        set(bound) - set(_ARGS)
        or hidden is None
        or bound.get("get_embedding")
        or bound.get("pp_proxy_tensors") is not None
        or getattr(model, "embed_tokens", None) is not None
        or hidden.dim() != 2
    ):
        bed.count(NAME, "stock:call form")
        return original(model, *args, **kwargs)
    reason, comm = _model_eligible(model, hidden)
    if reason is not None:
        if _qk_eligible(model, "draft_qk_wide") and _qk_ready(hidden.device):
            bed.count(NAME, f"stock+qk_wide:rows={hidden.shape[0]}:" + reason)
            with _qk_wide_layers(model):
                return original(model, *args, **kwargs)
        bed.count(NAME, "stock:" + reason)
        return original(model, *args, **kwargs)
    m = hidden.shape[0]
    use_gemv = _gemv_eligible(model, m) and _gemv_ready(m, hidden.device)
    use_qk = _qk_eligible(model) and _qk_ready(hidden.device)
    bed.count(
        NAME,
        f"fused:rows={m}:tp={comm.world_size}:gemv={int(use_gemv)}:qk={int(use_qk)}",
    )
    with torch.no_grad():
        return _fused_forward(
            model,
            bound["positions"],
            hidden,
            bound["forward_batch"],
            comm,
            use_gemv,
            use_qk,
        )


def register() -> bool:
    if not enabled():
        return False
    ok, why = pins_match()
    if not ok:
        bed.report(NAME, False, reason=why)
        return False
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def hook(original, *args, **kwargs):
        if not args:
            return original(*args, **kwargs)
        return draft_forward(original, *args, **kwargs)

    HookRegistry.register(TARGET, hook, HookType.AROUND)
    bed.report(NAME, True)
    return True
