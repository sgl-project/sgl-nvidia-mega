# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The built Muse Spark megakernel: the slots it ships, which of them serve this
server and each covered width, and the step it runs.

A slot is one kernel (or one fused group) in place of the stock code at one
place of the step. ``SLOT_RULES`` states what each slot is built for (the setup
and the widths); the spec refuses a setup that no requested slot serves, and
the build logs once, on TP rank 0, each requested slot that is off and why.

``BuiltMuseSpark.forward`` runs a covered target-verify step as SGLang's own
forward with that width's ``plan.Slots`` set in ``STEP_PLAN``: hooks inside the
forward read it (a captured graph keeps the decision made at capture), and with
no plan set (an eager step, a prefill) they run the stock code. A slot that runs
in the draft or the round is decided once per setup; the build hands the slots it
runs to ``gate``, which every slot hook asks (``slots`` holds the rules).
"""

from __future__ import annotations

import contextvars
import logging
import os
from typing import Any, Callable, Optional

from sgl_nvidia_mega._sglang_spec import Step
from sgl_nvidia_mega.muse_spark import gate
from sgl_nvidia_mega.muse_spark.plan import IN_STEP, SetupFacts, SlotRule, Slots, plan
from sgl_nvidia_mega.muse_spark.runtime import slots as _slots

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py": (
        "Step",
        "widths",
    ),
    "srt/runtime_context.py": ("get_parallel", "get_server_args", '"tp_rank"'),
    "srt/arg_groups/model_override_base.py": ("resolved_view", "model_config_of"),
    "srt/kernel_plugins/nvidia/binding.py": ("megakernel_enabled",),
    "srt/environ.py": (
        "envs",
        "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION",
        "SGLANG_USE_HND_KVCACHE",
        "SGLANG_OPT_DFLASH_SPARSE_VERIFY",
    ),
    "srt/model_executor/runner/__init__.py": ("get_is_capture_mode",),
}

# The slots this package ships; with the megakernel on, each runs where its rule
# takes the setup and the width (runtime/slots.py).
SHIPPED_SLOTS: tuple[str, ...] = (
    "verify_mk",
    "draft_candidates",
    "draft_boundary",
    "draft2",
    "host2",
    "mintail3",
    "selector_proj_overlap",
    "input_norm",
    "prefill_qkn",
    "ctx_proj_prefill_shard",
    "ctx_proj_overlap",
    "full_attn_wide",
    "rwp",
    "skew2",
    "m9",
    "fxt1",
    "pt19",
    "dmoe6",
    "mka",
    "dmoe8",
    "mkb",
    "m11",
    "hop3s1",
    "hop2aro",
    "dswa",
    "draft3",
    "draft6",
    "dtail1",
    "swa_t",
    "draft5",
    "draft_kv_append",
    "mintail4",
)
# The shipped slots that are not bitwise with the stock code they replace: verify_mk
# computes layers 1-60 with TensorRT-LLM's kernels (another reduction order);
# draft_boundary's GEMV projections sum in another fp32 order;
# mintail3's bonus token sums the residual mass in another order; full_attn_wide
# splits the key range and merges in another fp32 order. The others are bitwise:
# draft_candidates (torch.topk's selection and tie order), draft2 (bitwise with
# SGLang's 16-rank two-shot all-reduce, convolution and RMSNorm as SGLang runs them),
# host2 (the same work captured), selector_proj_overlap and
# ctx_proj_overlap (the same projection on a side stream; its column slices are
# checked bitwise against the full GEMM before they serve), input_norm and prefill_qkn
# (the same roundings and orders), ctx_proj_prefill_shard (checked bitwise on the
# first pass of each class).
# The PD group: rwp, skew2 and dmoe8 quantize the window call's activations at one global input scale and regroup the
# finalize all-reduce's per-rank sums; m9's and fxt1's router GEMMs accumulate in another order (split-K, TF32 / FP32);
# dmoe6 and mka sum in their own fixed order; m11 and draft3 run split-K GEMM tactics; hop2aro's NVLS all-reduce
# changes the fp32 sum order; dswa's attention runs its own kernel. Bitwise: pt19 and mkb (L2 prefetch only), hop3s1,
# draft6, dtail1 (the same tail on other streams and launches).
# The last group: swa_t splits the key range per cluster and merges in another fp32 order; draft5 reduces
# the draft softmax and output in another order; mintail4's split-K LM head changes the accumulation order.
# Bitwise: draft_kv_append (the same bf16 rows to the same slots).
NUMERICS_CHANGE_SLOTS: frozenset[str] = frozenset(
    {
        "verify_mk",
        "draft_boundary",
        "mintail3",
        "full_attn_wide",
        "rwp",
        "skew2",
        "dmoe8",
        "m9",
        "fxt1",
        "dmoe6",
        "mka",
        "m11",
        "draft3",
        "hop2aro",
        "dswa",
        "swa_t",
        "draft5",
        "mintail4",
    }
)
# slot -> what it is built for (plan.SlotRule); one entry for each shipped slot
SLOT_RULES: dict[str, SlotRule] = dict(_slots.RULES)
# (slot, the slot it needs): a slot listed without the one it needs is refused; with the shipped slots, a slot whose
# needed slot does not serve the server is off
SLOT_NEEDS: tuple[tuple[str, str], ...] = _slots.NEEDS
# (slot, slots of which it needs one)
SLOT_NEEDS_ANY: tuple[tuple[str, tuple[str, ...]], ...] = _slots.NEEDS_ANY
# (slot, the slot that turns it off where both serve a server)
SLOT_YIELDS: tuple[tuple[str, str], ...] = _slots.YIELDS

# Replaces SHIPPED_SLOTS, for tests and bisecting: comma-separated slot names; an
# empty value runs every step's stock code (the stock-parity diagnostic).
SLOTS_ENV = "SGLANG_NVIDIA_MEGAKERNEL_SLOTS"

# The width's slots while BuiltMuseSpark.forward runs a covered step; None otherwise
STEP_PLAN: contextvars.ContextVar[Optional[Slots]] = gate.STEP_PLAN


def default_start() -> bool:
    """No ``SLOTS_ENV``: the shipped slots."""
    return os.environ.get(SLOTS_ENV) is None


def requested_slots() -> frozenset:
    """``SLOTS_ENV`` (comma-separated; "" runs every step's stock code), else
    every shipped slot."""
    raw = os.environ.get(SLOTS_ENV)
    if raw is None:
        return frozenset(SHIPPED_SLOTS)
    return frozenset(name.strip() for name in raw.split(",")) - {""}


def slot_reasons() -> list[str]:
    """Why the requested slots cannot be served whatever the setup ([] when they
    can): unknown names, and a slot listed without one it needs."""
    slots = requested_slots()
    reasons = [
        f"{SLOTS_ENV}: unknown slot {name!r} (shipped: {list(SHIPPED_SLOTS)})"
        for name in sorted(slots - set(SHIPPED_SLOTS))
    ]
    reasons += [
        f"{SLOTS_ENV}: slot {slot!r} needs slot {needs!r}"
        for slot, needs in SLOT_NEEDS
        if slot in slots and needs not in slots
    ]
    reasons += [
        f"{SLOTS_ENV}: slot {slot!r} needs one of the slots {list(anyof)}"
        for slot, anyof in SLOT_NEEDS_ANY
        if slot in slots and not slots & set(anyof)
    ]
    return reasons


def reachable_widths(facts: SetupFacts, widths=None) -> Optional[tuple[int, ...]]:
    """The target-verify widths a covered step can have: ``widths`` (the build's), else
    those the decode graphs capture; None when not known."""
    if widths is not None:
        return tuple(widths)
    if not facts.runs_target_verify:
        return ()
    return facts.verify_widths


def off_reasons(facts: SetupFacts, slots: frozenset, widths=None) -> dict[str, str]:
    """Each slot of ``slots`` that cannot serve this setup -> why. A slot inside the
    target-verify step must also take one of its widths (``widths``: the build's; by
    default those the decode graphs capture, every width when they are not known)."""
    out = {}
    reach = reachable_widths(facts, widths)
    for slot in sorted(slots & SLOT_RULES.keys()):
        rule = SLOT_RULES[slot]
        why = rule.setup(facts)
        if not why and rule.where == IN_STEP and reach is not None:
            if not any(rule.rows(facts, w) for w in reach):
                why = f"it takes none of the target-verify widths {list(reach)}"
        if why:
            out[slot] = why
    return out


def takes(slot: str, facts: SetupFacts, rows: int) -> bool:
    """Whether ``slot`` serves a covered step of ``rows`` rows on this setup."""
    rule = SLOT_RULES.get(slot)
    return rule is not None and not rule.setup(facts) and rule.rows(facts, rows)


def coverage_reasons(facts: SetupFacts) -> list[str]:
    """Why the requested slots leave this setup unserved ([] when they do not).

    A default start needs one shipped slot that serves the setup: the flag is never
    a silent no-op. Slots listed in SLOTS_ENV must each serve it; an empty list is
    the stock-parity diagnostic and is admitted."""
    slots = requested_slots() & set(SHIPPED_SLOTS)
    off = off_reasons(facts, slots)
    if not default_start():
        return [
            f"{SLOTS_ENV}: slot {s!r} does not serve this setup: {why}"
            for s, why in off.items()
        ]
    if len(off) == len(slots):
        return ["no Muse Spark slot serves this setup:"] + [
            f"slot {s!r}: {why}" for s, why in off.items()
        ]
    return []


def server_facts() -> SetupFacts:
    """SetupFacts of this model process's server (the same on every rank)."""
    from sglang.srt.arg_groups.model_override_base import resolved_view
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_server_args

    from sgl_nvidia_mega.muse_spark.plan import setup_facts

    return setup_facts(
        resolved_view(get_server_args()),
        envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.get(),
        envs.SGLANG_USE_HND_KVCACHE.get(),
        envs.SGLANG_OPT_DFLASH_SPARSE_VERIFY.get(),
    )


def model_disable_reasons(model: Any) -> list[str]:
    """Why this loaded model cannot be served; empty when it can."""
    return []


def build_widths(widths: tuple[int, ...], facts: SetupFacts) -> tuple[int, ...]:
    """The widths the build serves. A server that runs target verify: those a decode
    CUDA graph captures (every width when that is not known). A PD prefill server
    runs no target verify: it reports the requested widths, which SGLang needs to
    install the forward, and never plans one."""
    if not facts.runs_target_verify or facts.max_verify_rows is None:
        return tuple(widths)
    return tuple(w for w in widths if w <= facts.max_verify_rows)


def decision_lines(facts: SetupFacts, slots: frozenset, off: dict) -> list[str]:
    """What the build logs once on TP rank 0: the slots that run and each that is off."""
    if not default_start() and not slots and not off:
        return [
            f"Muse Spark: {SLOTS_ENV} is empty: every step runs SGLang's stock code "
            "(stock-parity diagnostic)"
        ]
    lines = [f"Muse Spark: slots on {sorted(slots) or 'none'}"]
    lines += [f"Muse Spark: slot {s} off: {why}" for s, why in sorted(off.items())]
    if not facts.runs_target_verify:
        lines.append(
            "Muse Spark: PD prefill server: no target-verify step is planned; the "
            "widths are reported only so SGLang installs the forward"
        )
    return lines


class BuiltMuseSpark:
    """What SGLang calls for a covered step."""

    speculative_runtime_hooks = None
    draft_sampler: Optional[Callable] = None
    draft_loop: Optional[Callable] = None
    draft_extend: Optional[Callable] = None
    begin_draft_round: Optional[Callable] = None
    graph_variants = None

    def __init__(self, *, widths: tuple[int, ...], facts: SetupFacts, slots: frozenset):
        self.widths = tuple(sorted(widths))
        self.facts = facts
        self.slots = frozenset(slots)
        # a prefill server plans no target-verify step: no width is planned
        self.plan_by_width = (
            plan(self.widths, facts, self.slots, SLOT_RULES)
            if facts.runs_target_verify
            else {}
        )
        # the verify_mk kernel once installed (SgMegakernel), for the capture check
        self.verify_mk = None

    def step_slots(self) -> frozenset:
        """The slots some planned width runs."""
        return frozenset().union(*(s.on for s in self.plan_by_width.values()))

    def summary(self) -> str:
        """What was built, for SGLang's startup line."""
        if not self.facts.runs_target_verify:
            on = sorted(self.slots)
            return "PD prefill: no target-verify step planned" + (
                f"; slots {on}" if on else ""
            )
        in_step = {w: sorted(s.on) for w, s in self.plan_by_width.items() if s.on}
        rest = sorted(self.slots - self.step_slots())
        if not in_step and not rest:
            return "no slot (every step runs SGLang's stock code)"
        widths = sorted({tuple(v) for v in in_step.values()})
        text = "; ".join(
            f"{list(v)} at widths {[w for w, s in in_step.items() if tuple(s) == v]}"
            for v in widths
        )
        return "slots " + "; ".join(
            part for part in (text, f"{rest} in the draft" if rest else "") if part
        )

    def plan(
        self, input_ids, forward_batch, input_embeds=None, pp_proxy_tensors=None
    ) -> Optional[Step]:
        """The step if this forward is covered, else None (SGLang's forward runs).

        Target verify only, and only as SGLang captures it (or eagerly under the
        spec's test switch)."""
        from sgl_nvidia_mega.muse_spark.spec import serves_this_step

        if (
            not self.plan_by_width
            or input_ids is None
            or pp_proxy_tensors is not None
            or not forward_batch.forward_mode.is_target_verify()
            or not serves_this_step()
        ):
            return None
        rows = int(input_ids.shape[0])
        return (
            Step(mode="target_verify", rows=rows)
            if rows in self.plan_by_width
            else None
        )

    def forward(self, step: Step, original: Callable, *args: Any, **kwargs: Any) -> Any:
        """The covered step: SGLang's forward, with this width's slots set for the
        hooks inside it. A width planned for verify_mk must run the kernel: a refusal
        raises on every rank (it decides from host state alike), so the captured
        graph never holds those layers stock."""
        slots = self.plan_by_width[step.rows]
        token = STEP_PLAN.set(slots)
        try:
            out = original(*args, **kwargs)
        finally:
            STEP_PLAN.reset(token)
        if "verify_mk" in slots:
            mk = self.verify_mk
            refusal = "not installed" if mk is None else mk.last_refusal
            if refusal:
                raise RuntimeError(
                    f"[verify_mk] the planned {step.rows}-row verify step would run "
                    f"layers 1-60 stock: {refusal}"
                )
            from sgl_nvidia_mega.muse_spark.sm103 import verify_mk

            verify_mk.planned_step_ran(mk)
        return out


def _hook_reasons(slots: frozenset) -> dict[str, str]:
    """Each setup-wide slot of ``slots`` whose hook did not register at plugin load -> why."""
    import importlib

    out = {}
    for slot in sorted(slots):
        if SLOT_RULES[slot].where == IN_STEP:
            continue
        mod = importlib.import_module(_slots.MODULES[slot])
        why = getattr(mod, "HOOK_REFUSAL", "the hook did not register at plugin load")
        if why:
            out[slot] = why
    return out


def _decide(facts: SetupFacts, widths=None) -> tuple[frozenset, dict]:
    """(the requested slots that serve this server, each that does not -> why)."""
    requested = requested_slots() & set(SHIPPED_SLOTS)
    off = off_reasons(facts, requested, widths)
    off.update(_hook_reasons(requested - off.keys()))
    on = requested - off.keys()
    for slot, other in SLOT_YIELDS:
        if slot in on and other in on:
            off[slot] = f"{other} runs on this server and replaces what it serves"
    # a setup-wide slot whose needed slot is off is off (to a fixed point: the needs chain); a slot in the step
    # finds what it needs per width in the step's plan
    changed = True
    while changed:
        changed = False
        on = requested - off.keys()
        for slot, needs in SLOT_NEEDS:
            if slot in on and SLOT_RULES[slot].where != IN_STEP and needs not in on:
                off[slot] = f"it needs slot {needs!r}, which does not serve this server"
                changed = True
        for slot, anyof in SLOT_NEEDS_ANY:
            if slot in on and SLOT_RULES[slot].where != IN_STEP and not on & set(anyof):
                off[slot] = (
                    f"it needs one of the slots {list(anyof)}, none of which serves this server"
                )
                changed = True
    return requested - off.keys(), off


def early_slots() -> Optional[frozenset]:
    """The flag's decision for a hook that runs before the build (a communicator's setup, the draft's
    construction), read from the published server arguments: the slots the build will run, or None when this
    server does not run ``--enable-nvidia-megakernel`` on Muse Spark. The build checks it reaches the same set."""
    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.kernel_plugins.nvidia.binding import megakernel_enabled
    from sglang.srt.runtime_context import get_server_args

    from sgl_nvidia_mega.muse_spark import ARCHITECTURE

    if not megakernel_enabled():
        return None
    archs = model_config_of(get_server_args()).hf_config.architectures or ()
    if ARCHITECTURE not in archs:
        return None
    return _decide(server_facts())[0]


def build(model: Any, ctx: Any) -> BuiltMuseSpark:
    """The slots that serve this server, per covered width; logged once on TP rank 0.
    verify_mk, when a width plans it, is installed here (collective over TP)."""
    from sglang.srt.runtime_context import get_parallel

    facts = server_facts()
    widths = build_widths(ctx.widths, facts)
    slots, off = _decide(facts, widths if facts.runs_target_verify else None)
    early = gate.early()
    setup_wide = {s for s in SHIPPED_SLOTS if SLOT_RULES[s].where != IN_STEP}
    if early is not None and (early ^ slots) & setup_wide:
        # a hook that ran before the build decided otherwise: its state would not match the build's
        raise RuntimeError(
            f"Muse Spark: the build runs {sorted(slots & setup_wide)} but hooks before it "
            f"decided {sorted(early & setup_wide)}"
        )
    if default_start() and not slots:
        # resolution refuses such a setup; this is what the build itself found
        raise ValueError(
            "--enable-nvidia-megakernel: no Muse Spark slot serves this server: "
            + "; ".join(f"slot {s!r}: {why}" for s, why in sorted(off.items()))
        )
    built = BuiltMuseSpark(widths=widths, facts=facts, slots=slots)
    rank0 = get_parallel().tp_rank == 0
    if rank0:
        for line in decision_lines(facts, slots, off):
            logger.info(line)
    gate.activate(slots)
    from sgl_nvidia_mega.muse_spark.components import bed

    for slot in sorted(slots):
        bed.report(slot, True, via="--enable-nvidia-megakernel slot")
    import importlib

    for module in sorted({_slots.MODULES[s] for s in slots & _slots.BUILT_AT_LOAD}):
        importlib.import_module(module).build(model)
    if _slots.FULL_ATTN_WIDE in slots:
        from sgl_nvidia_mega.muse_spark.sm103.msfp import overlays

        overlays.build(model)
    if "verify_mk" in built.step_slots():
        from sgl_nvidia_mega.muse_spark.sm103 import verify_mk

        built.verify_mk = verify_mk.install_slot(model)
    if "skew2" in slots:
        from sgl_nvidia_mega.muse_spark.sm103.msfp.skew2 import skew2_plugin

        skew2_plugin.install(model)
    return built
