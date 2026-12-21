# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot ``draft_candidates`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``). The hook registers
with the flag and passes through unless ``gate.on`` says the slot runs.

The DFlash2 draft proposes its block through a candidate selector that needs, for every drafted position, the global
top-k (k = 16) tokens of the target head. SGLang's ``DFlash2DraftModel.compute_candidates`` projects each tensor-parallel
rank's hidden states onto its vocabulary shard and takes the shard's top-k (``candidate_shard_topk``), then
``DFlash2DraftModel.merge_and_transform`` merges them: two NCCL all-gathers collect every rank's values and global ids,
``torch.topk`` picks the global top-k from the gathered ``tp * k`` entries and ``torch.gather`` maps them to ids;
``_transform_unary_logits`` then applies the output multiplier and the soft cap in four elementwise launches. All of it
runs inside the draft CUDA graph.

This component wraps ``merge_and_transform`` and replaces it with one kernel (``csrc/draft_candidates.cuh``): it pushes
each rank's shard records through the tensor-parallel group's custom all-reduce push plane (the same plane and phase
protocol as SGLang's one-shot push all-reduce), and every rank merges the gathered entries into the global top-k with the
selection and ordering of ``torch.topk`` (ties included), maps them to global ids and applies the same transform. Outputs
are bit-identical to the stock path (``tests/test_draft_candidates.py`` on one GPU for the merge and transform;
``tests/dist_draft_candidates.py`` across ranks for the whole call).

Engaged only for: tensor-parallel size 2, 4 or 8 (also 16 on GB300) with a custom all-reduce push plane, a shard top-k
of bf16 values and int64 positions, k = 16 and row blocks that fit one push slot; the CUDA kernels are built and loaded on
the first eager call (the warm-up before graph capture), and a capture that finds them unloaded keeps the stock path.
Every rank decides the same way for a call, so the exchange is issued on all ranks or none. The tie order of
``torch.topk`` on the gathered entries depends on the PyTorch build: the kernel orders the selected entries either as
the sorting network does at every row count (``"network"``) or, for more than 32 gathered entries at or above the
device's multiprocessor count, stably (value descending, entry ascending: ``"rows"``). Before the first use, the
component compares the kernel under each rule with ``torch.topk`` on tie-heavy rows at the row counts where the rule
switches, and serves the rule that matches; if neither does, it keeps the stock path (``stock:tie order self-check``).
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from . import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/models/dflash.py": (
        "DFlash2DraftModel",
        "merge_and_transform",
        "merge_and_transform(shard)",
        "candidate_selector",
        "draft_config",
        "lm_head",
    ),
    "srt/speculative/dflash_candidate_topk.py": (
        "CandidateShard",
        "vals",
        "ids",
        "lse",
    ),
    "srt/layers/vocab_parallel_embedding.py": (
        "tp_size",
        "tp_group",
        "shard_indices",
        "org_vocab_start_index",
    ),
    "srt/distributed/parallel_state.py": ("world_size", "ca_comm"),
    "kernels/jit/utils/__init__.py": (
        "is_arch_support_pdl",
        "load_jit",
        "make_cpp_args",
    ),
    "srt/distributed/device_communicators/custom_all_reduce_v2.py": (
        "CustomAllReduceV2",
        "disabled",
        "obj",
    ),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
}


logger = logging.getLogger(__name__)

NAME = "draft_candidates"
TARGET = "sglang.srt.models.dflash.DFlash2DraftModel.merge_and_transform"
TOP_K = 16
# The merge kernel per architecture: GB300 (sm_103) builds sm103/'s (the k-th key found by a bitwise threshold search,
# then the selected entries placed by ballots: the same slots as the shared kernel's rank / position loops); every
# other device builds the shared one. Key: whether the device is sm_103.
_CUH = {
    False: Path(__file__).resolve().parent / "csrc" / "draft_candidates.cuh",
    True: Path(__file__).resolve().parents[1]
    / "sm103"
    / "csrc"
    / "draft_candidates.cuh",
}
_JIT_NAME = {False: "muse_vr_draft_candidates", True: "muse_vr_draft_candidates_d1"}
# Tensor-parallel sizes served; the sm103 kernel also serves 16.
_TP_SIZES = {False: (2, 4, 8), True: (2, 4, 8, 16)}

# The tie-order rules the kernel can follow (see the module docstring); the one this PyTorch build follows is found
# by ``self_check`` before the first use.
TIE_RULES = ("network", "rows")

# "rule": (world, pdl, device) -> the matching tie rule, or None when neither matches
_state: dict = {"loaded": set(), "rule": {}, "sms": {}, "sm103": {}}


def _sm_count(device) -> int:
    idx = (
        device.index
        if device is not None and device.index is not None
        else torch.cuda.current_device()
    )
    n = _state["sms"].get(idx)
    if n is None:
        n = _state["sms"][idx] = int(
            torch.cuda.get_device_properties(idx).multi_processor_count
        )
    return n


def _is_sm103(device) -> bool:
    idx = (
        device.index
        if device is not None and device.index is not None
        else torch.cuda.current_device()
    )
    v = _state["sm103"].get(idx)
    if v is None:
        v = _state["sm103"][idx] = tuple(torch.cuda.get_device_capability(idx)) == (
            10,
            3,
        )
    return v


def stable_ties(rule: str, world: int, rows: int, device=None) -> bool:
    """True when the tie ``rule`` orders the ``world * k`` gathered entries of ``rows`` rows stably."""
    if rule != "rows":
        return False
    return world * TOP_K > 32 and rows >= _sm_count(device)


# Why the hook did not register at plugin load ("" once it did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from .. import gate

    return gate.on(NAME)


def _use_pdl() -> bool:
    from sglang.kernels.jit.utils import is_arch_support_pdl

    return bool(is_arch_support_pdl())


def module(world: int, pdl: bool, device=None):
    return _module(int(world), bool(pdl), _is_sm103(device))


def _cache(fn):
    from functools import lru_cache

    return lru_cache(maxsize=None)(fn)


@_cache
def _module(world: int, pdl: bool, sm103: bool):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(world, pdl)
    return load_jit(
        _JIT_NAME[sm103],
        *args,
        cuda_files=[str(_CUH[sm103])],
        cuda_wrappers=[
            ("run", f"MuseVrDraftCandidates<{args}>::run"),
            ("merge_only", f"MuseVrDraftCandidates<{args}>::merge_only"),
        ],
    )


def transform_params(model) -> tuple[float, float, bool, bool]:
    """(multiplier, soft cap, has multiplier, has soft cap) as ``_transform_unary_logits`` applies them."""
    cfg = model.draft_config
    mult = float(cfg.output_multiplier)
    cap = cfg.final_logit_softcapping
    return mult, float(cap) if cap is not None else 1.0, mult != 1.0, cap is not None


def merge_gathered(
    gathered_words: torch.Tensor,
    world: int,
    mult: float,
    cap: float,
    has_mult: bool,
    has_cap: bool,
    stable: bool,
):
    """Test entry: merge ``[N, world * k, 2]`` int32 records (as pushed) on one GPU. Returns (ids int64, vals fp32).
    ``stable``: the order mode."""
    n = gathered_words.shape[0]
    dev = gathered_words.device
    out_ids = torch.empty((n, TOP_K), dtype=torch.int64, device=dev)
    out_vals = torch.empty((n, TOP_K), dtype=torch.float32, device=dev)
    vals_like = torch.empty((n, TOP_K), dtype=torch.bfloat16, device=dev)
    ids_like = torch.empty((n, TOP_K), dtype=torch.int64, device=dev)
    module(world, False, dev).merge_only(
        gathered_words,
        out_ids,
        out_vals,
        vals_like,
        ids_like,
        mult,
        cap,
        has_mult,
        has_cap,
        bool(stable),
    )
    return out_ids, out_vals


def _tie_rows(world: int, rows: int, device):
    """Deterministic tie-heavy gathered entries (bf16 values from a few levels, signed zeros included; distinct ids)."""
    e = world * TOP_K
    levels = torch.tensor([3.0, 2.5, 2.5, 2.0, 1.0, -0.0, 0.0, 7.0], device=device)
    r = torch.arange(rows, device=device).unsqueeze(1)
    c = torch.arange(e, device=device).unsqueeze(0)
    vals = (
        levels[(r * 5 + c * 3 + (r * c) % 7) % levels.numel()]
        .to(torch.bfloat16)
        .contiguous()
    )
    gids = (c * 977 + 13).expand(rows, e).contiguous()
    return vals, gids


def _words(vals_bf16: torch.Tensor, gids: torch.Tensor) -> torch.Tensor:
    bits = vals_bf16.view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.stack(
        [(bits << 16) | 1, (gids + 1).to(torch.int32)], dim=-1
    ).contiguous()


def self_check(world: int, device, rule: str) -> str | None:
    """None when the merge kernel, in the mode ``rule`` predicts, equals torch.topk + gather on tie-heavy rows at the
    row counts around the rule's switch (1, T - 1, T, 2T); otherwise the first mismatch. At T and 2T two torch.topk
    calls must also agree (a stock order that varies from call to call keeps the stock path). Inputs are deterministic
    and the shapes deterministic, so every rank reaches the same answer."""
    t = _sm_count(device)
    for rows in sorted({1, max(1, t - 1), t, 2 * t}):
        lab = (
            "T"
            if rows == t
            else ("2T" if rows == 2 * t else ("T-1" if rows == t - 1 else str(rows)))
        )
        vals, gids = _tie_rows(world, rows, device)
        ref_vals, sel = torch.topk(vals.float(), TOP_K, dim=-1)
        if rows >= t:
            again_vals, again_sel = torch.topk(vals.float(), TOP_K, dim=-1)
            if not (
                torch.equal(sel, again_sel)
                and torch.equal(
                    again_vals.view(torch.int32), ref_vals.view(torch.int32)
                )
            ):
                return f"world {world} rows {lab}: two torch.topk calls differ"
        ref_ids = torch.gather(gids, -1, sel).long()
        ids, out = merge_gathered(
            _words(vals, gids),
            world,
            1.0,
            1.0,
            False,
            False,
            stable_ties(rule, world, rows, device),
        )
        if not (
            torch.equal(ids, ref_ids)
            and torch.equal(out.view(torch.int32), ref_vals.view(torch.int32))
        ):
            return f"world {world} rows {lab}"
    return None


def _preload(world: int, device) -> None:
    """Build and load the module and launch its merge kernel once (on zeros, local only) outside graph capture."""
    key = (world, _use_pdl(), device.index)
    if key in _state["loaded"]:
        return
    words = torch.zeros((1, world * TOP_K, 2), dtype=torch.int32, device=device)
    merge_gathered(words, world, 1.0, 1.0, False, False, False)
    misses = {rule: self_check(world, device, rule) for rule in TIE_RULES}
    rule = next((r for r in TIE_RULES if misses[r] is None), None)
    _state["rule"][key] = rule
    if rule is None:
        logger.warning(
            "%s: tie order self-check failed (%s); the stock path is kept",
            NAME,
            "; ".join(f"{r}: {m}" for r, m in misses.items()),
        )
    _module(world, _use_pdl(), _is_sm103(device))  # same build for the plane path
    torch.cuda.current_stream(device).synchronize()
    _state["loaded"].add(key)


def _eligible(model, shard):
    """(reason, context): reason is None when the fused merge applies; context carries what it needs."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    vals, ids = shard.vals, shard.ids
    if shard.lse is not None:
        return "partition", None
    if int(model.candidate_selector.top_k) != TOP_K:
        return "head/selector", None
    if not (vals.is_cuda and vals.dim() == 2 and vals.shape[1] == TOP_K):
        return "shard layout", None
    lm_head = model.lm_head
    # the lookups the stock merge makes: a head tied to an nn.Embedding holds the whole vocabulary (no exchange),
    # otherwise the tensor-parallel size and group of the vocabulary-sharded head
    if isinstance(lm_head, torch.nn.Embedding):
        return "tensor-parallel size", None
    tp = int(lm_head.tp_size)
    group = lm_head.tp_group
    if (
        tp not in _TP_SIZES[_is_sm103(vals.device)]
        or group is None
        or int(group.world_size) != tp
    ):
        return "tensor-parallel size", None
    comm = group.ca_comm
    if not isinstance(comm, CustomAllReduceV2) or comm.disabled or comm.obj is None:
        return "no custom all-reduce", None
    n = vals.shape[0]
    if n == 0:
        return "no rows", None
    from .ops.draft_ar_norm import max_push_bytes

    if n * TOP_K * 8 > max_push_bytes(comm):
        return "rows above push slot", None
    if (
        vals.dtype != torch.bfloat16
        or ids.dtype != torch.int64
        or not (vals.is_contiguous() and ids.is_contiguous())
    ):
        # nothing collective has happened yet on any rank: every rank sees the same dtypes and takes this branch
        return "shard top-k dtype", None
    key = (tp, _use_pdl(), vals.device.index)
    if torch.cuda.is_current_stream_capturing():
        if key not in _state["loaded"]:
            return "kernel not loaded before graph capture", None
    else:
        _preload(tp, vals.device)
    rule = _state["rule"].get(key)
    if rule is None:
        return "tie order self-check", None
    return None, (lm_head, comm, tp, rule)


def merge_and_transform(original, model, shard):
    """``DFlash2DraftModel.merge_and_transform`` with the gather, global top-k and transform fused."""
    reason, ctx = _eligible(model, shard)
    if reason is not None:
        bed.count(NAME, "stock:" + reason)
        return original(model, shard)
    lm_head, comm, tp, rule = ctx
    vals, ids = shard.vals, shard.ids
    n = vals.shape[0]
    out_ids = torch.empty((n, TOP_K), dtype=torch.int64, device=vals.device)
    out_vals = torch.empty((n, TOP_K), dtype=torch.float32, device=vals.device)
    mult, cap, has_mult, has_cap = transform_params(model)
    stable = stable_ties(rule, tp, n, vals.device)
    _module(tp, _use_pdl(), _is_sm103(vals.device)).run(
        comm.obj,
        vals,
        ids,
        out_ids,
        out_vals,
        int(lm_head.shard_indices.org_vocab_start_index),
        mult,
        cap,
        has_mult,
        has_cap,
        stable,
    )
    bed.count(NAME, f"fused:rows={n}:tp={tp}:{'stable' if stable else 'network'}")
    return out_ids, out_vals


def register() -> bool:
    """Register the hook (it passes through while the slot is off); returns False: nothing runs before the flag's
    build decides."""
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def hook(original, *args, **kwargs):
        if kwargs or len(args) != 2 or not _on():
            return original(*args, **kwargs)
        return merge_and_transform(original, *args)

    HookRegistry.register(TARGET, hook, HookType.AROUND)
    HOOK_REFUSAL = ""
    return False
