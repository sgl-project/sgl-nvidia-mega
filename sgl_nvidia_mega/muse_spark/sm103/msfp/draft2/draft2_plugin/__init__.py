# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-2 SGLang plugin draft2: the w16 DFlash draft boundary in one kernel per site (d2bnd.cuh), and the draft
candidate path's shard top-16 in one kernel (topk16.cuh).

d2bnd: at TEP16 every draft layer has two boundaries: the row-parallel partial of o_proj (attention) and of down_proj
(MLP) -> SGLang's CustomAllReduceV2 Lamport two-shot push all-reduce (128 KiB) -> Triton grouped-conv output side
(DFlashGroupedConv.finish) -> JIT fused add + RMSNorm (the next sublayer's norm: post_attention_layernorm, the next
layer's input_layernorm, or the model's final norm). d2bnd does all three in one launch on that all-reduce's own
workspace and epoch counter (``MegakernelBinding.lamport_two_shot_view()``; no new collective state): RS push -> owner
reduce (the two-shot kernel's exact fp32 rank-order sum + bf16 round) -> AG push of the reduced row (and of
the row it is the conv's t - 1 operand for) -> per-row conv + residual add + RMSNorm with the stock kernels' float ops.
GRID CTAs per site, PDL trigger at the end, conv FMA contraction CONV_MODE (matches the Triton kernel).
Numerics: Q1 (bit-identical to the served two-shot all-reduce + Triton conv + JIT fused_add_rmsnorm). Draft-side only: target
layers never reach these hooks.

topk16: the shard top-k of the draft candidate path (``candidate_shard_topk`` without the partition, k = 16) in the
deterministic tie order of SGLang's ``radix_topk`` at these widths (TOPK_ORDER); used only once a self-check on
tie-heavy rows finds it identical to ``radix_topk`` at the call's width.

Slot ``draft2`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``): TP16. The hooks
register on GB300 and pass through unless the slot runs.

Hooks (HookRegistry AROUND, on SGLang's named DFlash steps):
  DFlashDecoderLayer.defer_boundary_reduce: True for an eligible draft layer (o_proj / down_proj skip their all-reduce).
  DFlashDecoderLayer.sublayer_boundary: a boundary whose pending reduce this plugin deferred runs as one d2bnd launch;
      any other boundary (or a layout d2bnd does not take) runs SGLang's own boundary.
  dflash_candidate_topk.candidate_shard_topk: topk16 for the shard top-k without the partition.
  DFlashDraftModel.__init__: JIT-build + load d2bnd, then all ranks of the TP group agree (MIN) on enabling it.
Eligible (identical on every rank): bf16 [M, 8192], M % 8 == 0, M <= 64; taps 2 / group 16 / block 8 convs (not the
  ROCm fused conv); plain RMSNorm (``is_plain_rmsnorm``, contiguous 32-byte aligned weight); o_proj / down_proj reduce
  over the 16-rank TP group (``RowParallelLinear.reduce_group``: none under sequence parallelism, DP-attention reduce
  or quantized communication); the TP group's CustomAllReduceV2 (world 16) holds the Lamport two-shot workspace and
  routes this all-reduce's bytes to it (``MegakernelBinding.uses_lamport_two_shot``).
Logs: "draft2: hooks registered"; per rank "draft2: d2bnd ready" / "draft2: d2bnd DISABLED (...)"; per rank and
  width "draft2: topk16 on/off (width ..)"; once per reason "draft2: layer not fused (..)" / "boundary fallback (..)".
"""

from __future__ import annotations

import logging
import os
import weakref

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit",),
    "kernels/ops/sampling/topk.py": ("radix_topk",),
    "srt/kernel_plugins/nvidia/binding.py": (
        "MegakernelBinding",
        "lamport_two_shot_view",
        "uses_lamport_two_shot",
    ),
    "srt/kernel_plugins/nvidia/collective_binding.py": (
        "LamportTwoShotView",
        "rank",
        "peer_ptrs",
        "slot_bytes",
        "epoch_counter",
    ),
    "srt/runtime_context.py": ("get_parallel",),
    "srt/layers/linear.py": ("reduce_group",),
    "srt/models/dflash.py": (
        "DFlashDraftModel",
        "DFlashDecoderLayer",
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
        "is_plain_rmsnorm",
        "post_self_attn_layernorm",
        "post_feedforward_layernorm",
        "attention_conv",
        "mlp_conv",
        "fused",
        "base_kernel",
    ),
    "srt/speculative/dflash_candidate_topk.py": (
        "candidate_shard_topk",
        "candidate_shard_topk(with_partition)",
        "CandidateShard",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}
# The megakernel binding's custom all-reduce views land with sglang PR <K02b>; until then the contract test reports
# them as pending
SGLANG_REQUIRES = {
    "srt/kernel_plugins/nvidia/binding.py:lamport_two_shot_view": "sglang PR <K02b>",
    "srt/kernel_plugins/nvidia/binding.py:uses_lamport_two_shot": "sglang PR <K02b>",
    "srt/kernel_plugins/nvidia/collective_binding.py:LamportTwoShotView": "sglang PR <K02b>",
    "srt/kernel_plugins/nvidia/collective_binding.py:rank": "sglang PR <K02b>",
    "srt/kernel_plugins/nvidia/collective_binding.py:peer_ptrs": "sglang PR <K02b>",
    "srt/kernel_plugins/nvidia/collective_binding.py:slot_bytes": "sglang PR <K02b>",
    "srt/kernel_plugins/nvidia/collective_binding.py:epoch_counter": "sglang PR <K02b>",
}


logger = logging.getLogger("draft2")


_GRID = 16  # d2bnd CTAs per site
_EARLY = False  # d2bnd PDL trigger at the end (not right after the wait)
_CONV_MODE = 2  # d2bnd conv FMA contraction (matches the Triton dflash_grouped_conv)
_TOPK_ZEROEQ = False  # topk16 template argument (see topk16.cuh)
_TOPK_ORDER = 2  # the deterministic single-CTA radix tie order (topk16.cuh)
_H = 8192

_st = {
    "mod": None,
    "ok": None,
    "ptrs": {},
    "logged": set(),
    "fb": {},
    "tmod": {},
    # width -> whether topk16 equals radix_topk there (decided on the first eager call at that width)
    "topk_w": {},
}
# the o_proj / down_proj this plugin made skip their all-reduce: their boundaries are the d2bnd sites
_DEFERRED: "weakref.WeakSet" = weakref.WeakSet()
# config-only eligibility of a draft layer ("" or the reason), identical on every rank
_STATIC: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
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
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_group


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
    """The Lamport two-shot workspace of the TP group's custom all-reduce, through SGLang's megakernel binding; None
    when the group has no such workspace (no CustomAllReduceV2, or one that does not serve the two-shot push)."""
    from sglang.srt.kernel_plugins.nvidia.binding import MegakernelBinding

    return MegakernelBinding.lamport_two_shot_view()


# ------------------------------------------------------------------------------------------------ eligibility
def _plain_norm(norm):
    from sglang.srt.models.dflash import is_plain_rmsnorm

    return (
        is_plain_rmsnorm(norm)
        and norm.weight.is_contiguous()
        and norm.weight.data_ptr() % 32 == 0
        and norm.weight.numel() == _H
    )


def _conv_ok(conv):
    if conv is None or conv.fused:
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
    """The projection all-reduces over the 16-rank TP group (None under sequence parallelism, a DP-attention reduce or
    quantized communication)."""
    g = lin.reduce_group()
    return g is not None and g is _tp() and g.world_size == 16


def _static_ok(layer):
    """config-only conditions, cached per layer (identical on every rank)."""
    v = _STATIC.get(layer)
    if v is None:
        why = ""
        # SGLang asks defer_boundary_reduce only of a layer without the sandwich norms; checked here as well so the
        # reason is logged
        if (
            layer.post_self_attn_layernorm is not None
            or layer.post_feedforward_layernorm is not None
        ):
            why = "sandwich_norm"
        elif not (_conv_ok(layer.attention_conv) and _conv_ok(layer.mlp_conv)):
            why = "conv"
        elif not (
            _plain_norm(layer.post_attention_layernorm)
            and _plain_norm(layer.input_layernorm)
        ):
            why = "norm"
        v = _STATIC[layer] = why
    return v


def _dyn_ok(m, dtype):
    import torch

    if not _st["ok"]:
        return "disabled"
    if dtype != torch.bfloat16 or m == 0 or m % 8 or m > 64:
        return "m"
    from sglang.srt.kernel_plugins.nvidia.binding import MegakernelBinding

    view = _car()
    if view is None:
        return "nocar"
    nb = m * _H * 2
    if (
        len(view.peer_ptrs) != 16
        or not MegakernelBinding.uses_lamport_two_shot(nb)
        or 2 * m * 1024 > view.slot_bytes
    ):
        return "car_route"
    return ""


def _layer_why(layer, hidden_states):
    if hidden_states.numel() == 0 or hidden_states.dim() != 2:
        return "shape"
    why = _static_ok(layer) or _dyn_ok(hidden_states.shape[0], hidden_states.dtype)
    if why:
        return why
    if not (_lin_ok(layer.self_attn.o_proj) and _lin_ok(layer.mlp.down_proj)):
        return "linear"
    return ""


def _defer_around(original, layer, hidden_states):
    """AROUND DFlashDecoderLayer.defer_boundary_reduce: an eligible layer leaves both all-reduces to its boundaries."""
    if not _on():
        return original(layer, hidden_states)
    why = _layer_why(layer, hidden_states)
    if why:
        _fb("layer_" + why)
        _log_once(
            ("layer_fb", why),
            "draft2: layer not fused (%s) (tp rank %d)",
            why,
            _rank(),
        )
        return original(layer, hidden_states)
    _DEFERRED.add(layer.self_attn.o_proj)
    _DEFERRED.add(layer.mlp.down_proj)
    return True


# ------------------------------------------------------------------------------------------------ the boundary
def _boundary(partial, coef, conv, residual, norm):
    """(hidden, residual) from one d2bnd launch; the layout reason when d2bnd does not take these tensors."""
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
        return None, why
    view = _car()
    out = torch.empty_like(partial)
    _launch(
        view,
        view.rank,
        partial,
        coef,
        conv.base_kernel[1],
        residual,
        norm.weight,
        out,
        norm.variance_epsilon,
    )
    return (out, residual), ""


def _boundary_around(original, layer, partial, *, boundary, residual, norm):
    """AROUND DFlashDecoderLayer.sublayer_boundary: a boundary this plugin deferred runs as one d2bnd launch."""
    if (
        not _on()
        or boundary.pending_reduce is None
        or boundary.pending_reduce not in _DEFERRED
    ):
        return original(layer, partial, boundary=boundary, residual=residual, norm=norm)
    res, why = _boundary(partial, boundary.coefficients, boundary.conv, residual, norm)
    if res is not None:
        return res
    # layouts are shape-determined, so every rank takes the same branch
    _fb(why)
    _log_once(
        ("bnd_fb", why),
        "draft2: boundary fallback (%s): SGLang's boundary (tp rank %d)",
        why,
        _rank(),
    )
    return original(layer, partial, boundary=boundary, residual=residual, norm=norm)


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
    # radix_topk's deterministic order is the single-CTA radix order topk16 reproduces only while
    # num_rows <= width / 256 (above it the filtered top-k, another tie order, serves)
    if n < 1 or n > v // 256:
        return "rows"
    return ""


def _tie_rows(n, v, device):
    """[n, v] bf16, deterministic, mostly ties: values from eight levels with a few large runs of the top level."""
    import torch

    i = torch.arange(n * v, device=device, dtype=torch.int64).view(n, v)
    lv = (i * 2654435761 + (i >> 7) * 40503) % 8
    rows = lv.to(torch.float32) - 4.0
    rows[:, :: max(v // 24, 1)] = 3.0  # more than 16 entries tie at the top level
    return rows.to(torch.bfloat16)


def _topk_check(v, device):
    """None when topk16 equals radix_topk (values and ids) at width v on tie-heavy rows at 1 and v // 256 rows and on
    one row of distinct values; otherwise the first mismatch. Deterministic: every rank reaches the same answer."""
    import torch
    from sglang.kernels.ops.sampling.topk import radix_topk

    cases = [_tie_rows(n, v, device) for n in sorted({1, v // 256})]
    cases.append((torch.arange(v, device=device) % 997).view(1, v).to(torch.bfloat16))
    for s in cases:
        rv, ri = radix_topk(s, 16)
        tv, ti = topk16(s)
        if not (torch.equal(rv, tv) and torch.equal(ri.long(), ti)):
            return f"rows={s.shape[0]} width={v}"
    return None


def _topk_ready(v, device):
    """Whether topk16 serves width v: decided once per width on the first eager call (graph capture keeps stock)."""
    ok = _st["topk_w"].get(v)
    if ok is not None:
        return ok
    if _capturing():
        return False
    import torch

    try:
        bad = _topk_check(v, device)
    except Exception as e:  # noqa: BLE001  (local op, no collective: a rank that fails stays stock)
        bad = f"{type(e).__name__}: {str(e)[-300:]}"
    torch.cuda.current_stream(device).synchronize()
    ok = _st["topk_w"][v] = bad is None
    logger.warning(
        "draft2: topk16 %s (width %d%s) (tp rank %d)",
        "on" if ok else "off",
        v,
        "" if ok else f": {bad}",
        _rank(),
    )
    return ok


def _shard_topk_around(original, logits, k, *, with_partition=False):
    """AROUND candidate_shard_topk: topk16 for the shard top-k without the partition, where it equals radix_topk."""
    if with_partition or not _on() or _topk_why(logits, k):
        return original(logits, k, with_partition=with_partition)
    if not _topk_ready(logits.shape[1], logits.device):
        return original(logits, k, with_partition=with_partition)
    from sglang.srt.speculative.dflash_candidate_topk import CandidateShard

    vals, ids = topk16(logits)
    return CandidateShard(vals, ids, None)


# ------------------------------------------------------------------------------------------------ init
def _draft_init_around(original, self, *args, **kwargs):
    original(self, *args, **kwargs)
    if not _on():
        return
    import torch
    import torch.distributed as dist

    try:
        _topk_module()  # built at load; whether it serves a width is decided by _topk_ready
    except Exception as e:  # noqa: BLE001  (local op: _topk_ready's self-check then keeps the stock top-k)
        logger.warning(
            "draft2: topk16 build failed (%s: %s) (tp rank %d)",
            type(e).__name__,
            str(e)[-300:],
            _rank(),
        )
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


_DM = "sglang.srt.models.dflash."


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for target, hook in (
        (_DM + "DFlashDecoderLayer.defer_boundary_reduce", _defer_around),
        (_DM + "DFlashDecoderLayer.sublayer_boundary", _boundary_around),
        (
            "sglang.srt.speculative.dflash_candidate_topk.candidate_shard_topk",
            _shard_topk_around,
        ),
        (_DM + "DFlashDraftModel.__init__", _draft_init_around),
    ):
        HookRegistry.register(target, hook, HookType.AROUND)
    HOOK_REFUSAL = ""
    logger.warning("draft2: hooks registered")
