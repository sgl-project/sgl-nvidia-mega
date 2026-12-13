# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-2 SGLang plugin draft2: the w16 DFlash draft boundary in one kernel per site (d2bnd.cuh), and the draft
candidate path's shard top-16 in one kernel (topk16.cuh).

d2bnd: at TEP16 every draft layer has two boundaries: the row-parallel partial of o_proj (attention) and of down_proj
(MLP) -> SGLang's CustomAllReduceV2 Lamport two-shot push all-reduce (128 KiB) -> Triton grouped-conv output side
(DFlashGroupedConv.finish) -> JIT fused add + RMSNorm (the next sublayer's norm: post_attention_layernorm, the next
layer's input_layernorm, or the model's final norm). d2bnd does all three in one launch on that all-reduce's own
workspace and epoch counter (``CustomAllReduceV2.lamport_two_shot_view()``; no new collective state): RS push -> owner
reduce (the two-shot kernel's exact fp32 rank-order sum + bf16 round) -> AG push of the reduced row (and of
the row it is the conv's t - 1 operand for) -> per-row conv + residual add + RMSNorm with the stock kernels' float ops.
GRID CTAs per site, PDL trigger at the end, conv FMA contraction CONV_MODE (matches the Triton kernel).
Numerics: Q1 (bit-identical to the served two-shot all-reduce + Triton conv + JIT fused_add_rmsnorm). Draft-side only: target
layers never reach these hooks.

topk16: the shard top-k of dflash.candidate_topk (radix_topk, k = 16) in FlashInfer 0.7.4's deterministic single-CTA
tie order (TOPK_ORDER); every other radix_topk call passes through.

Slot ``draft2`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``): TP16. The hooks
register on GB300 and pass through unless the slot runs.

Hooks (HookRegistry AROUND):
  RowParallelLinear.forward: skip_all_reduce for the o_proj / down_proj instances of an eligible draft layer while
      that layer defers them (every other call passes through).
  DFlashDecoderLayer.forward: when eligible, the layer runs with o_proj / down_proj deferred (skip_all_reduce on those
      two instances only) and returns (mlp_partial, residual, (_Pending(mlp_conv), coefficients)); the consumer (the
      next layer, or DFlashDraftModel.forward's final norm through conv.finish_add_norm) runs the fused boundary.
      Not eligible -> the stock forward (a _Pending input still resolves: stock AR + finish + norm).
  dflash.radix_topk / dflash.candidate_topk: topk16 inside candidate_topk once installed on this rank.
  DFlashDraftModel.__init__: install topk16; JIT-build + load d2bnd, then all ranks of the TP group agree (MIN) on
      enabling it.
  DFlashWorkerV2.forward_batch_generation: the periodic stats log.
Eligible (identical on every rank): bf16 [M, 8192], M % 8 == 0, M <= 64; taps 2 / group 16 / block 8 convs (not the
  ROCm fused conv); plain RMSNorm (bf16 weight, no HF cast / fp32 residual / overrides); o_proj / down_proj reduce
  over the TP group (reduce_results, no DP-attention reduce, no SP); the TP group's CustomAllReduceV2 (world 16)
  holds the Lamport two-shot workspace and routes this all-reduce's bytes to it (``uses_lamport_two_shot``).
Logs: "draft2: hooks registered"; per rank "draft2: d2bnd ready" / "draft2: d2bnd DISABLED (...)";
  per capture and rank "draft2: d2bnd captured sites=.. (tp rank r)"; TP0 "draft2 stats ..." every LOG_S seconds.
"""

from __future__ import annotations

import logging
import os
import time

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit",),
    "kernels/ops/sampling/topk.py": ("_flashinfer_top_k",),
    "srt/distributed/device_communicators/custom_all_reduce_v2.py": (
        "lamport_two_shot_view",
        "uses_lamport_two_shot",
    ),
    "srt/distributed/device_communicators/lamport_two_shot_all_reduce.py": (
        "LamportTwoShotView",
        "peer_ptrs",
        "slot_bytes",
        "epoch_counter",
    ),
    "srt/distributed/parallel_state.py": ("get_tp_group", "ca_comm"),
    "srt/distributed/utils.py": ("get_group_rank_size",),
    "srt/layers/layernorm.py": ("RMSNorm",),
    "srt/layers/linear.py": ("RowParallelLinear",),
    "srt/layers/moe/utils.py": ("should_skip_mlp_all_reduce",),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/runtime_context.py": ("get_forward",),
}


logger = logging.getLogger("draft2")


_GRID = 16  # d2bnd CTAs per site
_EARLY = False  # d2bnd PDL trigger at the end (not right after the wait)
_CONV_MODE = 2  # d2bnd conv FMA contraction (matches the Triton dflash_grouped_conv)
_LOG_S = 60.0  # stats log period (seconds)
_TOPK_ZEROEQ = False  # topk16 template argument (see topk16.cuh)
_TOPK_ORDER = 2  # FlashInfer 0.7.4 deterministic single-CTA tie order (topk16.cuh)
_H = 8192

_st = {
    "mod": None,
    "ok": None,
    "ptrs": {},
    "logged": set(),
    "n_fused": 0,
    "n_cap": 0,
    "fb": {},
    "t_log": 0.0,
    "deferred": set(),
    "tmod": {},
    "n_topk": 0,
    "topk_fb": {},
    "topk_on": False,
    "cand_depth": 0,
}
_DEFER = [False]
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("draft2")


def _log_once(key, msg, *a):
    if key in _st["logged"]:
        return
    _st["logged"].add(key)
    logger.warning(msg, *a)


def _fb(why):
    _st["fb"][why] = _st["fb"].get(why, 0) + 1


def _capturing():
    import torch

    return torch.cuda.is_current_stream_capturing()


def _tp():
    from sglang.srt.distributed.parallel_state import get_tp_group

    return get_tp_group()


def _rank():
    try:
        return _tp().rank_in_group
    except Exception:  # noqa: BLE001
        return -1


# ------------------------------------------------------------------------------------------------ kernel module
def _module(pdl=True):
    early, conv_mode = _EARLY, _CONV_MODE
    key = (bool(pdl), bool(early), int(conv_mode))
    mods = _st["mod"] = _st["mod"] or {}
    if key not in mods:
        from sglang.kernels.jit.utils import load_jit

        here = os.path.dirname(os.path.abspath(__file__))
        b = lambda v: "true" if v else "false"  # noqa: E731
        mods[key] = load_jit(
            "draft2_d2bnd",
            b(pdl),
            b(early),
            str(int(conv_mode)),
            cuda_files=[os.path.join(here, "d2bnd.cuh")],
            cuda_wrappers=[
                ("run", f"D2Bnd<{b(pdl)}, {b(early)}, {int(conv_mode)}>::run"),
                ("occ", f"D2Bnd<{b(pdl)}, {b(early)}, {int(conv_mode)}>::occupancy"),
            ],
        )
    return mods[key]


def _launch(view, ca_rank, partial, coef, base, residual, weight, out, eps):
    import torch

    ptrs = _st["ptrs"].get(id(view))
    if ptrs is None:
        ptrs = _st["ptrs"][id(view)] = torch.tensor(
            list(view.peer_ptrs), dtype=torch.int64, device="cpu"
        )
    _module().run(
        ptrs,
        int(view.slot_bytes),
        view.epoch_counter.data_ptr(),
        partial.data_ptr(),
        coef.data_ptr(),
        coef.stride(0),
        coef.stride(1),
        base.data_ptr(),
        base.stride(0),
        residual.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        float(eps),
        int(ca_rank),
        int(partial.shape[0]),
        _GRID,
        torch.cuda.current_stream().cuda_stream,
    )


def _prebuild():
    """JIT-build, load and run the kernel once (m = 0 on a private counter: no peer traffic) outside any capture."""
    import torch

    mod = _module()
    ctr = torch.zeros(2, dtype=torch.int64, device="cuda")
    z = torch.zeros(
        2 * _H, dtype=torch.bfloat16, device="cuda"
    )  # weight / base taps are read before the m loops
    ptrs = torch.zeros(
        16, dtype=torch.int64, device="cpu"
    )  # model init may run under a cuda default device
    mod.run(
        ptrs,
        0,
        ctr.data_ptr(),
        z.data_ptr(),
        z.data_ptr(),
        0,
        0,
        z.data_ptr(),
        _H,
        z.data_ptr(),
        z.data_ptr(),
        z.data_ptr(),
        1e-6,
        0,
        0,
        1,
        torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.synchronize()
    c = int(ctr[0].item())
    if c != 1 << 32:
        raise RuntimeError(f"probe launch: counter {c:#x}, expected {1 << 32:#x}")


def _car():
    """(the Lamport two-shot workspace of the TP group's CustomAllReduceV2, that communicator); (None, None) when the
    group has no such workspace (no custom all-reduce, or one that does not serve the two-shot push)."""
    ca = _tp().ca_comm
    if ca is None:
        return None, None
    return ca.lamport_two_shot_view(), ca


# ------------------------------------------------------------------------------------------------ eligibility
def _plain_norm(norm):
    import torch
    from sglang.srt.layers.layernorm import RMSNorm

    return (
        type(norm) is RMSNorm
        and getattr(norm, "has_weight", True)
        and norm.weight.dtype == torch.bfloat16
        and not getattr(norm, "cast_x_before_out_mul", False)
        and not getattr(norm, "fp32_residual", False)
        and getattr(norm, "override_orig_dtype", None) is None
        and getattr(norm, "variance_size_override", None) is None
        and norm.weight.is_contiguous()
        and norm.weight.data_ptr() % 32 == 0
        and norm.weight.numel() == _H
    )


def _conv_ok(conv):
    if conv is None or getattr(conv, "fused", False):
        return False
    if (
        conv.taps != 2
        or conv.group_size != 16
        or conv.block_size != 8
        or conv.num_groups != _H // 16
    ):
        return False
    b = conv.base_kernel
    import torch

    return (
        b.dtype == torch.bfloat16
        and tuple(b.shape) == (2, 2, _H)
        and b.is_contiguous()
        and b.data_ptr() % 32 == 0
    )


def _lin_ok(lin):
    from sglang.srt.distributed.utils import get_group_rank_size

    if lin.parallel_group not in (None, "tp") or not lin.reduce_results:
        return False
    if getattr(lin, "use_dp_attention_reduce", False) or getattr(
        lin, "use_decode_attn_tp", False
    ):
        return False
    _, tp_size = get_group_rank_size(lin.tp_group)
    return tp_size == 16


def _static_ok(layer):
    """config-only conditions, cached per layer (identical on every rank)."""
    v = getattr(layer, "_d2_static", None)
    if v is None:
        why = ""
        # DFlashDecoderLayer's optional sandwich norms (post_self_attn_layernorm after attention,
        # post_feedforward_layernorm after the MLP, which also finishes the conv inside the layer) are not part of the
        # fused layer: such a layer keeps the stock forward.
        if (
            getattr(layer, "post_self_attn_layernorm", None) is not None
            or getattr(layer, "post_feedforward_layernorm", None) is not None
        ):
            why = "sandwich_norm"
        elif not (_conv_ok(layer.attention_conv) and _conv_ok(layer.mlp_conv)):
            why = "conv"
        elif not (
            _plain_norm(layer.post_attention_layernorm)
            and _plain_norm(layer.input_layernorm)
        ):
            why = "norm"
        elif not (_lin_ok(layer.self_attn.o_proj) and _lin_ok(layer.mlp.down_proj)):
            why = "linear"
        v = layer._d2_static = why
    return v


def _dyn_ok(m, dtype):
    import torch

    if not _st["ok"]:
        return "disabled"
    if dtype != torch.bfloat16 or m == 0 or m % 8 or m > 64:
        return "m"
    from sglang.srt.runtime_context import get_forward

    if get_forward().sp_active:
        return "sp"
    from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce

    if should_skip_mlp_all_reduce():
        return "skip_mlp_ar"
    view, ca = _car()
    if view is None:
        return "nocar"
    nb = m * _H * 2
    if (
        ca.world_size != 16
        or not ca.uses_lamport_two_shot(nb)
        or 2 * m * 1024 > view.slot_bytes
    ):
        return "car_route"
    return ""


def _defer_forward(lin):
    """o_proj / down_proj of an eligible draft layer: skip the all-reduce while _DEFER is set (this instance only;
    ``_row_forward_around`` reads the mark)."""
    _st["deferred"].add(id(lin))


def _row_forward_around(original, self, input_, skip_all_reduce=False, *a, **kw):
    """AROUND RowParallelLinear.forward: a deferred instance skips its all-reduce while its layer defers it."""
    if _DEFER[0] and id(self) in _st["deferred"]:
        skip_all_reduce = True
    return original(self, input_, skip_all_reduce, *a, **kw)


# ------------------------------------------------------------------------------------------------ the boundary
def _boundary(partial, coef, conv, residual, norm):
    import torch

    m = partial.shape[0]
    why = ""
    if not (
        partial.is_contiguous()
        and partial.dim() == 2
        and partial.shape[1] == _H
        and partial.data_ptr() % 16 == 0
    ):
        why = "partial_layout"
    elif not (
        residual.is_contiguous()
        and tuple(residual.shape) == (m, _H)
        and residual.data_ptr() % 32 == 0
        and residual.dtype == torch.bfloat16
    ):
        why = "residual_layout"
    elif not (
        coef.dim() == 3
        and tuple(coef.shape) == (m, 2, _H // 16)
        and coef.stride(2) == 1
        and coef.dtype == torch.bfloat16
    ):
        why = "coef_layout"
    elif not _plain_norm(norm):
        why = "norm"
    if why:
        # layouts are shape-determined, so every rank takes the same branch
        _fb(why)
        _log_once(
            ("bnd_fb", why),
            "draft2: boundary fallback (%s): stock AR + finish + norm (tp rank %d)",
            why,
            _rank(),
        )
        return norm(conv.finish(_tp().all_reduce(partial), coef), residual)
    view, ca = _car()
    out = torch.empty_like(partial)
    _launch(
        view,
        ca.rank,
        partial,
        coef,
        conv.base_kernel[1],
        residual,
        norm.weight,
        out,
        norm.variance_epsilon,
    )
    _st["n_fused"] += 1
    if _capturing():
        _st["n_cap"] += 1
    return out, residual


class _Pending:
    """An MLP output conv whose all-reduce is still pending: `hidden_states` travelling with it is the down_proj
    partial. Duck-types the DFlashGroupedConv methods its consumers call."""

    fused = False

    def __init__(self, conv):
        self.conv = conv

    def finish_add_norm(self, partial, coefficients, residual, norm):
        return _boundary(partial, coefficients, self.conv, residual, norm)

    def finish(self, partial, coefficients):
        return self.conv.finish(_tp().all_reduce(partial), coefficients)


def _fused_layer(
    layer, positions, hidden_states, forward_batch, residual, input_conv, attn_kwargs
):
    if residual is None:
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
    elif input_conv is not None:
        conv, coefficients = input_conv
        hidden_states, residual = conv.finish_add_norm(
            hidden_states, coefficients, residual, layer.input_layernorm
        )
    else:
        hidden_states, residual = layer.input_layernorm(hidden_states, residual)
    hidden_states, attention_kernel = layer.attention_conv.prepare(hidden_states)
    _DEFER[0] = True
    try:
        attn_partial = layer.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            **attn_kwargs,
        )
    finally:
        _DEFER[0] = False
    hidden_states, residual = _boundary(
        attn_partial,
        attention_kernel,
        layer.attention_conv,
        residual,
        layer.post_attention_layernorm,
    )
    hidden_states, mlp_kernel = layer.mlp_conv.prepare(hidden_states)
    _DEFER[0] = True
    try:
        mlp_partial = layer.mlp(hidden_states)
    finally:
        _DEFER[0] = False
    return mlp_partial, residual, (_Pending(layer.mlp_conv), mlp_kernel)


def _layer_around(
    original,
    self,
    positions,
    hidden_states,
    forward_batch,
    residual,
    input_conv=None,
    **attn_kwargs,
):
    why = "off"  # empty or not 2-D, or the slot does not run: stock
    if not _on():
        return original(
            self,
            positions,
            hidden_states,
            forward_batch,
            residual,
            input_conv,
            **attn_kwargs,
        )
    if hidden_states.numel() != 0 and hidden_states.dim() == 2:
        why = _static_ok(self) or _dyn_ok(hidden_states.shape[0], hidden_states.dtype)
    if not why:
        _defer_forward(self.self_attn.o_proj)
        _defer_forward(self.mlp.down_proj)
        return _fused_layer(
            self,
            positions,
            hidden_states,
            forward_batch,
            residual,
            input_conv,
            attn_kwargs,
        )
    _fb("layer_" + why)
    _log_once(
        ("layer_fb", why), "draft2: layer not fused (%s) (tp rank %d)", why, _rank()
    )
    return original(
        self,
        positions,
        hidden_states,
        forward_batch,
        residual,
        input_conv,
        **attn_kwargs,
    )


# ------------------------------------------------------------------------------------------------ T2: shard top-16
def _topk_module(pdl=True):
    zero_eq, order = _TOPK_ZEROEQ, _TOPK_ORDER
    key = (bool(pdl), bool(zero_eq), int(order))
    if key not in _st["tmod"]:
        from sglang.kernels.jit.utils import load_jit

        here = os.path.dirname(os.path.abspath(__file__))
        b = lambda v: "true" if v else "false"  # noqa: E731
        t = f"Topk16<{b(pdl)}, {b(zero_eq)}, {int(order)}>"
        _st["tmod"][key] = load_jit(
            "draft2_topk16",
            b(pdl),
            b(zero_eq),
            str(int(order)),
            cuda_files=[os.path.join(here, "topk16.cuh")],
            cuda_wrappers=[("run", f"{t}::run")],
        )
    return _st["tmod"][key]


def topk16(scores, mod=None):
    """[n, V] bf16 (unit column stride) -> (values bf16 [n, 16], ids int64 [n, 16]), sorted descending."""
    import torch

    n, v = scores.shape
    vals = torch.empty((n, 16), dtype=scores.dtype, device=scores.device)
    ids = torch.empty((n, 16), dtype=torch.int64, device=scores.device)
    (mod or _topk_module()).run(
        scores.data_ptr(),
        scores.stride(0),
        n,
        v,
        vals.data_ptr(),
        ids.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    return vals, ids


def _topk_why(scores, k):
    import torch

    if k != 16:
        return "k"
    if not (scores.is_cuda and scores.dtype == torch.bfloat16 and scores.dim() == 2):
        return "dtype"
    n, v = scores.shape
    if not (512 <= v <= 16384 and scores.stride(1) == 1 and scores.data_ptr() % 2 == 0):
        return "shape"
    # FlashInfer 0.7.4 TopKDispatch, bf16 + deterministic: RadixTopKMultiCTA (single CTA per row at these widths,
    # the order topk16 reproduces) only while num_rows <= max_len / 256; above it FilteredTopK (another tie order)
    if n < 1 or n > v // 256:
        return "rows"
    return ""


# The shard top-k of the draft candidate path: ``sglang.srt.models.dflash.candidate_topk`` calls the module global
# ``radix_topk`` (dflash.py imports it from sglang.kernels.ops.sampling.topk). HookRegistry propagates a hook on that
# name to every module holding the function (speculative/dflash_utils and kernels/ops/speculative/dflash_sparse_verify
# import it too), so the hook engages only inside candidate_topk (a depth counter set by the second hook) and is a
# plain pass-through (same arguments) everywhere else.
_TOPK_TARGET = "sglang.srt.models.dflash.radix_topk"
_CAND_TARGET = "sglang.srt.models.dflash.candidate_topk"


def _topk_wrapper(orig, scores, k, sorted=True):  # noqa: A002  (radix_topk's own keyword)
    if not sorted:  # topk16 only returns sorted rows
        _st["topk_fb"]["unsorted"] = _st["topk_fb"].get("unsorted", 0) + 1
        return orig(scores, k, sorted=False)
    why = _topk_why(scores, k)
    if why:
        _st["topk_fb"][why] = _st["topk_fb"].get(why, 0) + 1
        return orig(scores, k)
    _st["n_topk"] += 1
    return topk16(scores)


def _radix_topk_around(original, *args, **kwargs):
    """AROUND radix_topk: topk16 for candidate_topk's call once installed on this rank; else the stock call."""
    if _st["topk_on"] and _st["cand_depth"] > 0:
        return _topk_wrapper(original, *args, **kwargs)
    return original(*args, **kwargs)


def _candidate_topk_around(original, *args, **kwargs):
    _st["cand_depth"] += 1
    try:
        return original(*args, **kwargs)
    finally:
        _st["cand_depth"] -= 1


def _install_topk():
    """Engage topk16 for the draft candidate path's shard top-k (``dflash.candidate_topk``'s ``radix_topk`` call;
    the hooks are registered at register() and pass through until this sets ``_st["topk_on"]``). The target path
    never sees it."""
    import sys

    d = sys.modules.get("sglang.srt.models.dflash")
    if d is None or _st["topk_on"]:
        return
    # the order was pinned against FlashInfer 0.7.4's radix path: refuse anything else. v0.7.4 -> v0.7.5.post1 changes
    # include/flashinfer/topk.cuh by three added barriers only; csrc/topk.cu and flashinfer/topk.py are unchanged, so
    # the dispatch and the deterministic tie order topk16 reproduces are the same. Accept exactly these two versions.
    import flashinfer
    import sglang.kernels.ops.sampling.topk as st

    if st._flashinfer_top_k is None or flashinfer.__version__ not in (
        "0.7.4",
        "0.7.5.post1",
    ):
        raise RuntimeError(
            f"radix_topk is not FlashInfer 0.7.4 / 0.7.5.post1 (flashinfer {flashinfer.__version__}, "
            f"handle {st._flashinfer_top_k is not None})"
        )
    if os.environ.get("FLASHINFER_TOPK_ALGO", "default") not in (
        "",
        "default",
        "multi_cta",
    ):
        raise RuntimeError("FLASHINFER_TOPK_ALGO forces another top-k backend")
    import torch

    _topk_module()
    z = torch.zeros(1, 1024, dtype=torch.bfloat16, device="cuda")
    topk16(z)
    torch.cuda.synchronize()
    _st["topk_on"] = True
    logger.warning(
        "draft2: topk16 installed on dflash.radix_topk (tp rank %d)", _rank()
    )


# ------------------------------------------------------------------------------------------------ init / logging
def _draft_init_around(original, self, *args, **kwargs):
    original(self, *args, **kwargs)
    if not _on():
        return
    try:
        _install_topk()
    except Exception as e:  # noqa: BLE001  (local op, no collective: a rank that fails stays stock)
        logger.warning(
            "draft2: topk16 NOT installed (%s: %s) (tp rank %d)",
            type(e).__name__,
            str(e)[-300:],
            _rank(),
        )
    import torch
    import torch.distributed as dist

    ok, err = 1, ""
    try:
        _prebuild()
    except Exception as e:  # noqa: BLE001
        ok, err = 0, f"{type(e).__name__}: {str(e)[-600:]}"
    tp = _tp()
    if tp.world_size > 1:
        flag = torch.tensor([ok], dtype=torch.int32, device="cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp.cpu_group)
        ok_all = int(flag.item())
    else:
        ok_all = ok
    _st["ok"] = bool(ok_all)
    if ok_all:
        logger.warning("draft2: d2bnd ready (tp rank %d)", _rank())
    else:
        logger.warning(
            "draft2: d2bnd DISABLED on every rank (this rank: %s) (tp rank %d)",
            err or "peer failed",
            _rank(),
        )


def _maybe_log():
    now = time.time()
    if now - _st["t_log"] < _LOG_S:
        return
    _st["t_log"] = now
    if _st["n_cap"]:
        _log_once(
            ("cap", _st["n_cap"]),
            "draft2: d2bnd captured sites=%d (tp rank %d)",
            _st["n_cap"],
            _rank(),
        )
    if _rank() != 0:
        return
    logger.warning(
        "draft2 stats fused_calls=%d captured_sites=%d fallbacks=%s topk16_calls=%d topk16_fb=%s",
        _st["n_fused"],
        _st["n_cap"],
        dict(sorted(_st["fb"].items())),
        _st["n_topk"],
        dict(sorted(_st["topk_fb"].items())),
    )


def _fbg_around(original, *args, **kwargs):
    res = original(*args, **kwargs)
    if _st["ok"] is None:  # the draft model was built without this slot
        return res
    try:
        _maybe_log()
    except Exception as e:  # noqa: BLE001
        _log_once("logerr", "draft2: stats log failed: %r", e)
    return res


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.linear.RowParallelLinear.forward",
        _row_forward_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.dflash.DFlashDecoderLayer.forward",
        _layer_around,
        HookType.AROUND,
    )
    HookRegistry.register(_TOPK_TARGET, _radix_topk_around, HookType.AROUND)
    HookRegistry.register(_CAND_TARGET, _candidate_topk_around, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.models.dflash.DFlashDraftModel.__init__",
        _draft_init_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.forward_batch_generation",
        _fbg_around,
        HookType.AROUND,
    )
    HOOK_REFUSAL = ""
    logger.warning("draft2: hooks registered")
