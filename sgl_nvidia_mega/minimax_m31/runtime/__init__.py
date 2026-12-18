# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The megakernel runtime: the kernel slots, the per-rank checks of the loaded model
(``model_disable_reasons``) and the build (``build``): the widths the megakernel
serves, each slot's build result and the slot plan per width. The executor of a
covered step is ``executor``, over its per-step state (``state``); slot mega's step is
``mega``; ``agree`` holds the TP ranks' build-time agreement and ``parity`` the
composition check's log lines.

The kernel slots: which of the megakernel's kernels replace SGLang's in a covered step.
With every slot off the step functions run SGLang's own modules, so the covered step
is bit for bit SGLang's forward. A slot is requested by name (``SLOTS_ENV``) and built
per width; the plan (``plan.Slots``) records which slots serve each width. A slot
runs only at the TP sizes its kernels are built for (``SLOT_TP_SIZES``): the build
takes the requested slots that run at the server's (``slots_at``) and names the others
in its summary; a slot ``SLOTS_ENV`` lists for a TP size it does not run at refuses the
server (``tp_reasons``). The DSpark
draft's slots (``DRAFT_SLOTS``) are requested in the same list and built by the draft
spec (``draft``, ``draft_step``); the target's build names them in its summary and
checks, from its executor, that the draft engaged them. This module stays light
(``build`` imports the rest at build): the spec, which SGLang's launcher imports, reads
the slots here.
"""

from __future__ import annotations

import os
from typing import Any

from sgl_nvidia_mega.minimax_m31 import TP, kernels
from sgl_nvidia_mega.minimax_m31.kernels import SM103, SM107

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/plugin_kernels/nvidia/spec.py": ("widths",),
    "srt/models/minimax_m3.py": (
        "MiniMaxM3DecoderLayer",
        "MiniMaxM3Model",
        "pp_group",
        "start_layer",
        "end_layer",
        "layers",
        "_norm_quant",
    ),
    "srt/models/minimax_m3_vl.py": ("model", "is_mrope_enabled", "logits_processor"),
    "srt/distributed/parallel_state.py": ("is_first_rank", "is_last_rank"),
    # the build's TP size (slots_at)
    "srt/runtime_context.py": ("get_parallel", "tp_size"),
}

# The slots this package ships; unset SLOTS_ENV runs all of them:
# - mega: one request's verify step (8 rows) on MegaAttention and the token-parallel
#   MoE (runtime/mega.py, sm103/), every MoE layer two persistent launches, with a
#   copy of the routed experts in the kernels' layout (about 1 GiB a layer, built only
#   with this slot). Not bitwise: spec.NUMERICS states its tolerances
# - mega16: two requests' verify step (16 rows) on MegaAttention's sixteen-row build and
#   the expert-grouped MoE at sixteen rows (runtime/mega.py), sharing slot mega's
#   weights; every row's result is exactly that of the request's own eight-row kernels.
#   Not bitwise against SGLang (spec.NUMERICS). Only a kernel directory with the
#   sixteen-row builds (sm107/) serves it, on a GPU with the SMs its grids take, and only
#   where the widths have two requests' rows; elsewhere width 16 keeps moe_lowbatch or
#   moe_nofill
# - moe_lowbatch: at 2-4 requests (16-32 rows; at 8 rows too where mega is off) every
#   MoE layer's routed experts on three CuTe DSL launches (moe/moe_lowbatch.py,
#   sm103/low_batch_ffn/): after SGLang's router GEMM, one front launch (the top-4, the
#   routed input's per-token NVFP4, the routing record), then FC1 and FC2 as persistent
#   NVFP4 GEMMs chained by PDL, into SGLang's deferred-finalize handoff. SGLang's
#   shared expert is unchanged. Not bitwise (BF16 routing weights, per-tile
#   quantization of FC1's rows): spec.LOWBATCH_TOLERANCES
# - moe_nofill: at 2-16 requests (16-128 rows; at 8 rows too where mega is off; not
#   where mega16 or moe_lowbatch serves) the
#   routed experts' per-token NVFP4 input quantized into buffers built once, without
#   the chain's fill launch (its global scale's torch.full) and allocations per MoE
#   layer (moe/moe_nofill.py). Bitwise: SGLang's kernels with SGLang's arguments, the
#   quantize checked against FlashInfer's own call at build
# - moe_swap: moe_nofill's MoE with the routed chain on the main stream, where its
#   router GEMM is the FFN-input boundary kernel's PDL successor, and the shared expert
#   on the alternate stream, swapping SGLang's two streams (moe/moe_swap.py). The same
#   kernels on the same inputs: bitwise
# - markov: a slot of the DSpark draft (DRAFT_SLOTS below)
SHIPPED_SLOTS: tuple[str, ...] = (
    "mega",
    "mega16",
    "moe_lowbatch",
    "moe_nofill",
    "moe_swap",
    "markov",
)
# The DSpark draft's slots: the draft spec builds them (draft.SPEC, draft_step), not
# the target's plan, and they replace SGLang's folded proposal, the tail of the draft's
# CUDA graph, at 1-16 requests. Not bitwise (DRAFT_TOLERANCES, in draft.NUMERICS):
# - markov: the proposal's Markov chain (7 steps of bias, sample and cross-rank
#   exchange) in one vocab-sharded kernel per rank (sampler, sm103/draft/markov.py),
#   through SGLang's draft_sampler hook. Its MMA sums each step's bias in another order
#   than SGLang's bias GEMM, so a kept step logit can differ. Under SGLang's sampling
#   draft (SGLANG_DSPARK_USE_GREEDY_DRAFT unset) the kept logits are the draft
#   probabilities the accept reads: the chain samples from the logits it keeps, so the
#   target's distribution is kept, but a seeded sampled request can accept other tokens
#   than with SGLang's proposal. Greedy requests return the target's argmax tokens,
#   identical while the draft tokens are; a batch's verify numerics depend on its
#   draft tokens
DRAFT_SLOTS: tuple[str, ...] = ("markov",)
# slot -> the slots it needs
NEEDS: dict[str, tuple[str, ...]] = {
    # it swaps the streams of moe_nofill's MoE
    "moe_swap": ("moe_nofill",),
    # slot mega's step builds both widths and shares their weights
    "mega16": ("mega",),
}
# The slots whose kernels agree with SGLang's bit for bit; slots mega and moe_lowbatch
# make the spec's numerics TOLERANCE (spec.NUMERICS)
BITWISE_SLOTS: frozenset[str] = frozenset({"moe_nofill", "moe_swap"})
# draft slot -> {quantity: its largest difference against SGLang's proposal}
DRAFT_TOLERANCES: dict[str, dict[str, float]] = {
    "markov": {
        # a kept step logit, per element: at most two BF16 ulps of |kept logit| + |base
        # logit| past one BF16 ulp of the step's largest |bias| (sampler.bound_ulps).
        # The step's 256 bias products are exact in FP32; the MMA sums them in another
        # order than SGLang's bias GEMM, so the BF16 biases agree or are one ulp apart.
        # That moves the FP32 sum base + bias by one ulp of |bias|, which is at most
        # |kept| + |base| plus half a kept ulp, so one binade above it at most; rounding
        # the sum adds at most one ulp of the kept logit. A dot product that cancels far
        # below its terms can differ by more ulps of its own small value, but by its
        # FP32 summation error only, far below one ulp of the step's largest |bias|.
        # The parity probe (SGLANG_NVIDIA_MEGAKERNEL_MARKOV_PARITY) measures it on
        # each rank's shard in a server, against SGLang's proposal on the same inputs
        "draft_markov.step_logits.bf16_ulps": 2.0,
        # draft tokens may differ only where two candidates are that close; bitwise
        # when the bias products sum exactly
        "draft_markov.tokens.exact_sum_mismatches": 0.0,
    },
}

# slot -> the TP sizes its kernels are built for; a slot not named here runs at every
# size the spec admits (__init__.TP_SIZES). Slot mega's MegaAttention and
# token-parallel MoE (four ranks' mailbox and arenas, 16 Q heads and 768 intermediate
# columns a rank) and slot markov (built by the draft step beside the four-rank draft
# backbone) are TP4's
SLOT_TP_SIZES: dict[str, frozenset[int]] = {
    "mega": frozenset({TP}),
    "mega16": frozenset({TP}),
    "markov": frozenset({TP}),
}

# slot -> the compute capabilities its kernels are built for; a slot not named here runs
# on every device target the spec admits (including SM100 / GB200). Slots mega, mega16
# and markov are built for SM103 (GB300) and SM107 (Rubin) only
SLOT_SMS: dict[str, frozenset[tuple[int, int]]] = {
    "mega": frozenset({SM103, SM107}),
    "mega16": frozenset({SM103, SM107}),
    "markov": frozenset({SM103, SM107}),
}

# slot -> the kernel directories (kernels.DIRECTORIES) that hold its kernels; a slot
# not named here has them in every directory, or launches SGLang's and FlashInfer's.
# Slot moe_lowbatch's kernels live in sm103/ (used by both SM100 and SM103), not sm107/
SLOT_DIRECTORIES: dict[str, frozenset[str]] = {
    "moe_lowbatch": frozenset({"sm103"}),
}

SLOTS_ENV = "SGLANG_NVIDIA_MEGAKERNEL_SLOTS"


def requested_slots(environ=None) -> frozenset[str]:
    """``SLOTS_ENV`` (comma separated; "" turns every slot off: SGLang's step code at
    every width and SGLang's draft proposal, for tests and bisecting), else every
    shipped slot (the opt-in slots run only when listed)."""
    raw = (os.environ if environ is None else environ).get(SLOTS_ENV)
    if raw is None:
        return frozenset(SHIPPED_SLOTS)
    return frozenset(name.strip() for name in raw.split(",")) - {""}


SLOTS = requested_slots()
# Whether SLOTS_ENV listed the slots (a listed slot is refused at a TP size or on a
# GPU it does not run on; the shipped list ships each slot where it runs)
LISTED = SLOTS_ENV in os.environ


def _directory() -> str:
    """This process's kernel directory (``kernels.directory``)."""
    return kernels.directory()


def _sm(sm: tuple[int, int] | None) -> tuple[int, int]:
    return kernels.capability() if sm is None else (int(sm[0]), int(sm[1]))


def _sm_tag(sm: tuple[int, int]) -> str:
    return f"sm_{sm[0]}{sm[1]}"


def slots_at(
    tp_size: int,
    slots: frozenset[str] | None = None,
    directory: str | None = None,
    sm: tuple[int, int] | None = None,
) -> frozenset[str]:
    """The requested slots whose kernels run at this TP size (``SLOT_TP_SIZES``),
    compute capability (``SLOT_SMS``) and kernel directory (``SLOT_DIRECTORIES``)."""
    slots = SLOTS if slots is None else slots
    cap = _sm(sm)
    directory = _directory() if directory is None else directory
    return frozenset(
        name
        for name in slots
        if tp_size in SLOT_TP_SIZES.get(name, (tp_size,))
        and cap in SLOT_SMS.get(name, (cap,))
        and directory in SLOT_DIRECTORIES.get(name, (directory,))
    )


def tp_reasons(
    tp_size: int,
    slots: frozenset[str] | None = None,
    listed: bool | None = None,
    directory: str | None = None,
    sm: tuple[int, int] | None = None,
) -> list[str]:
    """Why ``SLOTS_ENV``'s list cannot be served at this TP size on this GPU ([] when
    it can, and with the shipped list, of which ``slots_at`` keeps the slots that run
    here)."""
    slots = SLOTS if slots is None else slots
    if not (LISTED if listed is None else listed):
        return []
    cap = _sm(sm)
    directory = _directory() if directory is None else directory
    runs = ", ".join(_shipped_at(tp_size, directory, cap)) or "none"
    reasons = [
        f"{SLOTS_ENV}: slot {name!r} runs at TP"
        f"{'/'.join(map(str, sorted(SLOT_TP_SIZES[name])))} only, and tp_size is "
        f"{tp_size} (the slots that run there: {runs})"
        for name in sorted(slots)
        if name in SLOT_TP_SIZES and tp_size not in SLOT_TP_SIZES[name]
    ]
    reasons += [
        f"{SLOTS_ENV}: slot {name!r} has kernels in "
        f"{'/, '.join(sorted(SLOT_DIRECTORIES[name]))}/ only, and this GPU runs "
        f"{directory}/ (the slots that run there: {runs})"
        for name in sorted(slots)
        if directory not in SLOT_DIRECTORIES.get(name, (directory,))
    ]
    return reasons


def sm_reasons(
    sm: tuple[int, int] | None = None,
    tp_size: int = TP,
    slots: frozenset[str] | None = None,
    listed: bool | None = None,
    directory: str | None = None,
) -> list[str]:
    """Why ``SLOTS_ENV``'s list cannot be served on this compute capability ([] when it
    can, and with the shipped list, of which ``slots_at`` keeps the slots that run here)."""
    slots = SLOTS if slots is None else slots
    if not (LISTED if listed is None else listed):
        return []
    cap = _sm(sm)
    directory = _directory() if directory is None else directory
    runs = ", ".join(_shipped_at(tp_size, directory, cap)) or "none"
    return [
        f"{SLOTS_ENV}: slot {name!r} runs on "
        f"{'/'.join(_sm_tag(s) for s in sorted(SLOT_SMS[name]))} only, and the GPU is "
        f"{_sm_tag(cap)} (the slots that run there: {runs})"
        for name in sorted(slots)
        if name in SLOT_SMS and cap not in SLOT_SMS[name]
    ]


def _shipped_at(
    tp_size: int,
    directory: str | None = None,
    sm: tuple[int, int] | None = None,
) -> tuple[str, ...]:
    """The shipped slots that run at this TP size on this GPU, in ``SHIPPED_SLOTS``'
    order."""
    at = slots_at(tp_size, frozenset(SHIPPED_SLOTS), directory, sm)
    return tuple(name for name in SHIPPED_SLOTS if name in at)


def off_at(
    tp_size: int,
    slots: frozenset[str] | None = None,
    directory: str | None = None,
    sm: tuple[int, int] | None = None,
) -> str:
    """For the startup line: the requested slots that do not run at this TP size,
    compute capability or kernel directory, or ""."""
    slots = SLOTS if slots is None else slots
    cap = _sm(sm)
    directory = _directory() if directory is None else directory
    by_tp = sorted(
        name for name in slots if tp_size not in SLOT_TP_SIZES.get(name, (tp_size,))
    )
    by_sm = sorted(
        name for name in slots if cap not in SLOT_SMS.get(name, (cap,))
    )
    by_directory = sorted(
        name
        for name in slots
        if directory not in SLOT_DIRECTORIES.get(name, (directory,))
    )
    parts = []
    if by_tp:
        parts.append(f"slots {by_tp} off at TP{tp_size} (built for TP{TP})")
    if by_sm:
        parts.append(f"slots {by_sm} off at {_sm_tag(cap)} (built for sm_103/sm_107)")
    if by_directory:
        parts.append(f"slots {by_directory} off on {directory}/ (no kernels there)")
    return "; ".join(parts)


def _tp_size() -> int:
    """This process's TP size, after SGLang set up its parallel state."""
    from sglang.srt.runtime_context import get_parallel

    return int(get_parallel().tp_size)


def target_slots(slots: frozenset[str]) -> frozenset[str]:
    """The requested slots of the target's covered steps (the draft spec builds the
    others)."""
    return frozenset(slots) - frozenset(DRAFT_SLOTS)


def draft_slots(slots: frozenset[str]) -> frozenset[str]:
    """The requested slots of the DSpark draft's proposal (draft.SPEC builds them)."""
    return frozenset(slots) & frozenset(DRAFT_SLOTS)


def draft_tolerances(slots: frozenset[str] = SLOTS) -> dict[str, float]:
    """The tolerances of the requested draft slots."""
    out: dict[str, float] = {}
    for slot in sorted(draft_slots(slots)):
        out.update(DRAFT_TOLERANCES[slot])
    return out


def slot_reasons(slots: frozenset[str] = SLOTS) -> list[str]:
    """Why the requested slots cannot be served ([] when they can)."""
    reasons = [
        f"{SLOTS_ENV}: unknown slot {name!r} (known: {', '.join(SHIPPED_SLOTS)})"
        for name in sorted(slots - set(SHIPPED_SLOTS))
    ]
    reasons += [
        f"{SLOTS_ENV}: slot {slot!r} needs slot {need!r}"
        for slot in sorted(slots)
        for need in NEEDS.get(slot, ())
        if need not in slots
    ]
    return reasons


def model_disable_reasons(model: Any, hf_config: Any, slots=None) -> list[str]:
    """What the server arguments do not show: the loaded classes the executor
    follows, per rank, and with slot mega its layer loop and operands."""
    from sglang.srt.models.minimax_m3 import MiniMaxM3DecoderLayer, MiniMaxM3Model

    m = getattr(model, "model", None)
    if not isinstance(m, MiniMaxM3Model):
        return [f"the language model is {type(m).__name__}, not MiniMaxM3Model"]
    reasons = []
    if getattr(model, "is_mrope_enabled", False):
        reasons.append("the text model uses mrope positions")
    if not (m.pp_group.is_first_rank and m.pp_group.is_last_rank):
        reasons.append("the model is split across pipeline ranks")
    if getattr(model, "logits_processor", None) is None:
        reasons.append("the model has no logits processor (encoder only)")
    other = [
        i
        for i in range(m.start_layer, m.end_layer)
        if not isinstance(m.layers[i], MiniMaxM3DecoderLayer)
    ]
    if other:
        reasons.append(f"layers {other} are not MiniMaxM3DecoderLayer")
    # gfx950's norms quantize for the GEMMs that read them (kwargs the executor omits)
    quantizing = [
        i
        for i in range(m.start_layer, m.end_layer)
        if getattr(m.layers[i], "_norm_quant", None) is not None
    ]
    if quantizing:
        reasons.append(f"layers {quantizing} quantize in their input norms")
    if reasons:
        return reasons
    # the requested slots that run at this rank's TP size
    if "mega" in (slots_at(_tp_size()) if slots is None else slots):
        from sgl_nvidia_mega.minimax_m31.runtime import mega

        reasons += mega.model_disable_reasons(model, hf_config)
    return reasons


def build(model: Any, hf_config: Any, ctx: Any):
    """The executor of the covered steps; ``ctx`` is SGLang's BuildContext."""
    from sgl_nvidia_mega.minimax_m31 import MAX_REQUESTS, ROWS, moe
    from sgl_nvidia_mega.minimax_m31 import plan as slot_plan
    from sgl_nvidia_mega.minimax_m31.plan import Facts, served_widths
    from sgl_nvidia_mega.minimax_m31.runtime.agree import agree_tp
    from sgl_nvidia_mega.minimax_m31.runtime.executor import MegakernelDecode

    # the requested slots that run at this TP size: every rank reads the same list and
    # the same size
    tp_size = _tp_size()
    slots = slots_at(tp_size)
    widths = served_widths(tuple(ctx.widths))
    if not widths:
        raise RuntimeError(
            f"NVIDIA megakernel: no width of {list(ctx.widths)} is a verify step of "
            f"1-{MAX_REQUESTS} requests ({ROWS} rows a request)"
        )
    mega = None
    sixteen, sixteen_off = False, None
    if "mega" in slots:
        if ROWS not in widths:
            raise RuntimeError(
                f"NVIDIA megakernel: slot mega serves one request's {ROWS} verify "
                f"rows, which the widths {list(widths)} miss"
            )
        from sgl_nvidia_mega.minimax_m31.runtime.mega import (
            MegaStep,
            sixteen_row_reason,
        )

        # slot mega16 serves two requests' rows where the GPU's kernels and the widths
        # allow; elsewhere (SM103, or no 16-row width) it is off, not failed
        if "mega16" in slots:
            sixteen_off = (
                f"the widths miss {2 * ROWS} rows"
                if 2 * ROWS not in widths
                else sixteen_row_reason()
            )
        sixteen = "mega16" in slots and sixteen_off is None
        if sixteen:
            mega = MegaStep(model, hf_config, ctx, sixteen=True)
        else:
            mega = MegaStep(model, hf_config, ctx)
    # each slot's build result (None with its slot off) and the widths it serves
    bound: dict[str, Any] = {
        "moe_lowbatch": moe.build_lowbatch(model, widths, slots),
        "moe": moe.build(model, widths, slots),
    }
    bound["moe_swap"] = moe.build_swap(model, widths, slots, bound["moe"])
    facts = Facts(
        mega=frozenset({ROWS}) if mega is not None else frozenset(),
        mega16=(
            frozenset({2 * ROWS})
            if mega is not None and sixteen and mega.serves(2 * ROWS)
            else frozenset()
        ),
        moe_lowbatch=frozenset(
            w for w in widths if moe.serves(bound["moe_lowbatch"], w)
        ),
        moe_nofill=frozenset(w for w in widths if moe.serves(bound["moe"], w)),
        moe_swap=frozenset(w for w in widths if moe.serves(bound["moe_swap"], w)),
    )
    # every rank must launch the same kernels at each width
    agree_tp(facts, what="slot plans (widths per slot)")
    plan = slot_plan.plan(widths, facts)
    # a requested slot whose build serves no width refuses the server (one whose
    # widths slot mega takes over is built, not failed; slot mega16 is off where the GPU
    # or the widths cannot take it, which the summary names); the draft's slots build
    # with the draft spec (draft.SPEC), which refuses on its own
    draft = sorted(draft_slots(slots))
    missing = sorted(
        name for name in target_slots(slots) - {"mega16"} if not getattr(facts, name)
    )
    if missing:
        why = {
            "mega": "built" if mega is not None else "not requested",
            "moe_lowbatch": _reason(bound["moe_lowbatch"]),
            "moe_nofill": _reason(bound["moe"]),
            "moe_swap": _reason(bound["moe_swap"]),
        }
        raise RuntimeError(
            f"NVIDIA megakernel: requested slots {missing} serve no width of "
            f"{list(widths)} ("
            + "; ".join(f"{name}: {why[name]}" for name in why)
            + ")"
        )
    summary = (
        f"verify steps of {widths[0]}-{widths[-1]} rows ({ROWS} a request), slots by "
        f"width {slot_plan.describe(plan)}"
    )
    if mega is not None:
        summary += f"; mega: {mega.summary()}"
        if sixteen_off:
            summary += f"; mega16 off: {sixteen_off}"
    if off := off_at(tp_size):
        summary += f"; {off}"
    engagement = None
    if draft:
        from sgl_nvidia_mega.minimax_m31.draft import (
            EngagementCheck,
            proposal_off_reason,
        )

        off = proposal_off_reason()
        if off:
            summary += f"; draft slots {draft} not engaged: {off}"
        else:
            summary += f"; draft slots {draft}, built by the DSpark draft's spec"
            # stops the server if the draft's folded proposal never asks for them
            engagement = EngagementCheck(draft)
    return MegakernelDecode(
        model,
        widths=widths,
        plan=plan,
        bound=bound,
        mega=mega,
        summary=summary,
        draft_check=engagement,
    )


def _reason(bound) -> str:
    """Why a slot's build serves no width: "not requested", its reason, or "built"."""
    if bound is None:
        return "not requested"
    return getattr(bound, "reason", "") or "built"
