# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The default-on slots: shipped, not opt-in, their dependencies shipped too, the
numerics-changing ones labelled, where a default start takes the attention-TP8 and
layout-dependent ones, the default start at the submitted Rubin layouts, and the
measurement-only and not-bitwise-without-gain slots still opt-in."""

import pytest

from sgl_nvidia_mega.deepseek_v41 import plan, runtime

# the Rubin MoE slots a default start takes wherever they build
MOE_FOUR = frozenset({"moe_persistent", "moe_seam", "moe_front", "draft_moe_front"})

NUMERICS_DEFAULT_ON = {
    "engram_split_wkv",
    "swapab_h8",
    "wo_a_g1",
    "target_lm_head",
    "target_lm_head_mxfp8",
    "target_lm_head_ll",
    "attn_q_cluster",
    "draft_shared_ll",
    "wo_b_publish_split",
    "moe_balanced",
    "attn_core_lean",
    "attn_core_lean_window_split",
    "hop_final_collapse",
    "attn_compressor_fast",
    "engram_gate_fuse",
    "draft_lm_head_bf16",
    "attn_qnorm_defer",
    "attn_wo_b_wide",
    "attn_e",
}


def test_the_default_on_slots_are_shipped_and_not_opt_in():
    on = set(runtime.DEFAULT_ON_SLOTS)
    assert on <= set(runtime.SHIPPED_SLOTS)
    assert not on & set(runtime.OPT_IN_SLOTS)
    assert len(runtime.DEFAULT_ON_SLOTS) == len(on) == 59
    assert len(runtime.SHIPPED_SLOTS) == len(set(runtime.SHIPPED_SLOTS)) == 99
    assert runtime.TP8_DEFAULT_SLOTS <= on
    assert runtime.RUBIN_ATTN_TP8_SLOTS <= on & runtime.SM107_ONLY_SLOTS
    assert MOE_FOUR <= on & runtime.SM107_ONLY_SLOTS


def test_the_shipped_list_needs_no_opt_in_slot(monkeypatch):
    monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    assert runtime.slot_reasons() == []


def test_the_numerics_changing_default_slots_are_labelled():
    on = set(runtime.DEFAULT_ON_SLOTS)
    assert on & runtime.NUMERICS_CHANGE_SLOTS == NUMERICS_DEFAULT_ON
    # the bitwise default slots are not labelled
    for slot in (
        "gate_route_early",
        "router_2stage_quant",
        "markov_tail",
        "draft_stage0_table",
        "engram_publish",
        "engram_wkv_ll",
        "engram_tail",
        "gemm2_pipe",
        "attn_indexer_logits_q6",
        "gemm2_reg_pool",
        "hop_b_quad_trigger",
        "gemm2_k128_3cta",
        "markov_shard_logits",
        "target_lm_head_xload",
        "shared_down_ll",
        "draft_moe_front",
        "moe_front",
        "moe_persistent",
        "moe_seam",
    ):
        assert slot in on and slot not in runtime.NUMERICS_CHANGE_SLOTS
    assert runtime.NUMERICS_CHANGE_SLOTS <= set(
        (*runtime.SHIPPED_SLOTS, *runtime.OPT_IN_SLOTS)
    )


@pytest.mark.parametrize(
    "slot",
    [
        # untuned tactics; measurement only
        "lm_head_pinned_tactic",
        "draft_lm_head_mxfp8",
        # no served gain shown
        "hop_b_cap16",
    ],
)
def test_the_remaining_slots_stay_opt_in(slot):
    assert slot in runtime.OPT_IN_SLOTS and slot not in runtime.SHIPPED_SLOTS


def test_no_measurement_only_slot_runs_by_default():
    assert not plan.MEASUREMENT_ONLY_SLOTS & set(runtime.SHIPPED_SLOTS)


def test_the_dropped_slots_are_unknown():
    for slot in (
        "attn_core_staged",
        "draft_mx_boundary",
        "hop_tp8_cluster",
        "gemm1_2cta",
    ):
        assert slot not in (*runtime.SHIPPED_SLOTS, *runtime.OPT_IN_SLOTS)


@pytest.mark.parametrize(
    "slot", sorted(NUMERICS_DEFAULT_ON | {"gate_route_early", "router_2stage_quant"})
)
def test_a_default_slot_can_be_turned_off(monkeypatch, slot):
    """Listing the shipped slots without one is a valid request (how a user turns a
    default slot off), unless another listed slot needs it."""
    needed_by = {
        "gate_route_early": {"router_2stage_quant"},
        "target_lm_head": {
            "target_lm_head_mxfp8",
            "target_lm_head_xload",
            "target_lm_head_ll",
        },
        "target_lm_head_mxfp8": {"target_lm_head_xload", "target_lm_head_ll"},
        "swapab_h8": {"attn_core_lean", "attn_core_lean_window_split"},
        "wo_a_g1": {"attn_core_lean", "attn_core_lean_window_split"},
        "attn_core_lean": {"attn_core_lean_window_split"},
        "gate_route_early": {"draft_moe_front", "moe_front"},
    }
    rest = set(runtime.SHIPPED_SLOTS) - {slot} - needed_by.get(slot, set())
    monkeypatch.setattr(runtime, "SLOTS", frozenset(rest))
    assert runtime.slot_reasons() == []


def test_window_split_requires_core_lean(monkeypatch):
    monkeypatch.setattr(
        runtime, "SLOTS", frozenset({"attn", "attn_core_lean_window_split"})
    )
    assert any(
        "'attn_core_lean_window_split' needs slot 'attn_core_lean'" in r
        for r in runtime.slot_reasons()
    )


@pytest.mark.parametrize(
    "listed, slot, heads, layout, takes",
    [
        (False, "attn_wo_a_fp8", 8, "v4", True),
        (False, "attn_wo_a_fp8", 16, "v4", False),
        (True, "attn_wo_a_fp8", 16, "v4", True),
        (False, "draft_embed", 16, "v4", False),
        (False, "attn_core_lean", 8, "v41_new", True),
        (False, "attn_core_lean", 8, "v4", False),
        (True, "attn_core_lean", 8, "v4", True),
        (False, "gate_route", 16, "v4", True),
        (False, "hop_a_start_trigger", 8, "v4", True),
        (False, "hop_a_start_trigger", 16, "v4", False),
        (True, "hop_a_start_trigger", 16, "v4", True),
    ],
    ids=[
        "tp8_default",
        "tp4_default_left_off",
        "tp4_listed",
        "draft_tp4_default_left_off",
        "core_lean_v41_new",
        "core_lean_v4_left_off",
        "core_lean_listed",
        "other_default_at_tp4",
        "hop_a_start_trigger_tp8_default",
        "hop_a_start_trigger_tp4_default_left_off",
        "hop_a_start_trigger_tp4_listed",
    ],
)
def test_where_a_default_start_takes_a_slot(
    monkeypatch, listed, slot, heads, layout, takes
):
    """A default start takes the TP8_DEFAULT_SLOTS at 8 local heads only and
    attn_core_lean on the v41_new KV layout only; a listed slot runs where it builds
    (on GB300: SM107_DEFAULT_OFF_SLOTS below)."""
    from sgl_nvidia_mega.deepseek_v41 import arch

    # GB300 (attn_wo_a_fp8 is left off on Rubin), the sm107-only slots on Rubin
    rubin_only = slot in runtime.SM107_ONLY_SLOTS
    monkeypatch.setattr(arch, "directory", lambda: "sm107" if rubin_only else "sm103")
    if listed:
        monkeypatch.setenv(runtime.SLOTS_ENV, slot)
        monkeypatch.setattr(runtime, "SLOTS", frozenset({slot}))
    else:
        monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
        monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    monkeypatch.setattr(runtime, "kv_layout", lambda: layout)
    assert runtime.default_takes(slot, heads) is takes
    assert (slot in runtime.slots_here(heads)) is takes


@pytest.mark.parametrize("slot", sorted(MOE_FOUR | runtime.RUBIN_ATTN_TP8_SLOTS))
@pytest.mark.parametrize("heads", [16, 8])
@pytest.mark.parametrize("directory", ["sm107", "sm103"])
def test_a_default_start_takes_the_rubin_slots_where_they_build(
    monkeypatch, slot, heads, directory
):
    """On Rubin a default start takes the four MoE slots at any attention width (their
    builds decide where they serve) and the RUBIN_ATTN_TP8_SLOTS at attention TP8 only;
    off Rubin it takes none of these sm107-only slots."""
    from sgl_nvidia_mega.deepseek_v41 import arch

    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())
    monkeypatch.setattr(arch, "directory", lambda: directory)
    want = directory == "sm107" and (
        slot in MOE_FOUR or heads == runtime.TP8_LOCAL_HEADS
    )
    assert runtime.default_takes(slot, heads) is want
    assert (slot in runtime.slots_here(heads)) is want


# The slot lists the submitted Rubin layouts were measured with, listed in full: the TP4
# PD decode (attention TP4, MoE TP4: 1-8 requests of 6 rows) and TP8 EP1 at one request
MEASURED_TP4_DECODE = frozenset(
    """
    attn attn_compressor_priority attn_indexer attn_indexer_fused attn_indexer_logits_q6
    attn_indexer_narrow attn_q_norm_gemm attn_qkv_a attn_qkv_a_bf16 aux_mean_stats
    early_trigger embed engram gate gate_route gate_route_early gate_route_quant
    gate_wide gemm2_pipe gemm2_reg_pool hc_coeff_fused hc_prenorm hop_a hop_a_batch2
    hop_b hop_b_start_trigger hop_b_wide hop_mbar index_q_mxfp8_in kv_before_wait moe
    prologue_fork req_pos_once sched_ahead shared_fold shared_fold_early_release
    shared_fold_quant shared_ll target_lm_head target_lm_head_mxfp8
    target_lm_head_xload two_shot draft_lm_head markov markov_lowlat
    markov_shard_logits markov_tail draft draft_attn draft_gate draft_moe draft_post
    draft_prenorm draft_qfront draft_qkv_a draft_qkv_a_ll draft_seam draft_shared_ll
    draft_stage0_table draft_swapab draft_tail draft_wo_a draft_wo_b_ll moe_persistent
    moe_seam attn_qnorm_defer moe_front draft_moe_front
    attn_q_cluster wo_b_publish_split swapab_h8 wo_a_g1 draft_hop moe_balanced
    engram_publish
    """.split()
) | {"attn_wo_b_wide", "attn_e"}  # taken before they were slots (B5, attnE)
MEASURED_TP8_C1 = frozenset(
    """
    attn attn_cluster_merge attn_compressor_priority attn_index_q_first
    attn_index_weights_bf16 attn_indexer attn_indexer_fused attn_indexer_logits_q6
    attn_indexer_narrow attn_q_cluster attn_q_norm_gemm attn_qkv_a attn_qkv_a_bf16
    attn_qnorm_defer aux_mean_stats draft draft_attn draft_embed draft_final_collapse
    draft_gate draft_hop draft_lm_head draft_moe draft_moe_front draft_post
    draft_prenorm draft_qfront draft_qkv_a draft_qkv_a_ll draft_seam draft_shared_ll
    draft_stage0_first draft_stage0_table draft_swapab draft_tail draft_wo_a
    draft_wo_b_ll early_trigger embed engram engram_publish engram_split_wkv
    engram_tail gate gate_route gate_route_early gate_route_quant gate_wide gemm2_pipe
    gemm2_reg_pool hc_coeff_fused hc_prenorm hop_a hop_a_batch2 hop_a_start_trigger
    hop_b hop_b_start_trigger hop_b_wide hop_mbar index_q_mxfp8_in kv_before_wait
    markov markov_lowlat markov_shard_logits markov_tail moe moe_balanced moe_front
    moe_persistent moe_seam prologue_fork req_pos_once sched_ahead shared_fold
    shared_fold_early_release shared_fold_quant shared_ll swapab_h8 target_lm_head
    target_lm_head_ll target_lm_head_mxfp8 target_lm_head_xload two_shot wo_a_g1
    wo_b_publish_split
    """.split()
) | {"attn_wo_b_wide"}  # the wide wo_b the chain took before it was a slot (B5)
# DeepSeek-V4.1-Flash: vocabulary, hidden width and attention heads
VOCAB, HIDDEN, HEADS = 129280, 5120, 64


def _default_list(monkeypatch, directory, heads):
    from sgl_nvidia_mega.deepseek_v41 import arch

    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())
    monkeypatch.setattr(runtime, "kv_layout", lambda: "v4")
    monkeypatch.setattr(arch, "directory", lambda: directory)
    return runtime.slots_here(heads)


def _served_on_rubin(monkeypatch, heads):
    """A default start's slots on Rubin at ``heads`` local heads, less what declines at
    build there: target_lm_head_ll without pinned tactics for DeepSeek-V4.1-Flash's
    LM-head shard, attn_e off attnE's 16 heads."""
    from sgl_nvidia_mega.deepseek_v41.attention import chain
    from sgl_nvidia_mega.deepseek_v41.sm107 import mxfp8_ll

    here = _default_list(monkeypatch, "sm107", heads)
    if not mxfp8_ll.lm_head_tuned(VOCAB // (HEADS // heads), HIDDEN):
        here -= {"target_lm_head_ll"}
    if heads != chain.ATTNE_HEADS:
        here -= {"attn_e"}
    return here


def test_the_submitted_rubin_layouts_serve_the_measured_slot_lists(monkeypatch):
    """The slot-list dump at the layouts submitted on Rubin: a default start serves
    exactly the measured lists at attention TP4 (the TP4 PD decode) and attention TP8
    (TP8 EP1); the GB300 lists take no sm107-only slot."""
    assert _served_on_rubin(monkeypatch, 16) == MEASURED_TP4_DECODE
    assert _served_on_rubin(monkeypatch, 8) == MEASURED_TP8_C1
    for heads in (16, 8):
        assert not _default_list(monkeypatch, "sm103", heads) & runtime.SM107_ONLY_SLOTS


def test_the_target_lm_head_ll_builds_for_the_tp8_shard_only():
    """target_lm_head_ll's build condition: pinned tactics for the rank's LM-head
    shard at every row bucket, which the table has for attention TP8's shard only."""
    from sgl_nvidia_mega.deepseek_v41.sm107 import mxfp8_ll

    assert mxfp8_ll.lm_head_tuned(VOCAB // 8, HIDDEN)
    assert not mxfp8_ll.lm_head_tuned(VOCAB // 4, HIDDEN)


def test_engram_tail_needs_engram_split_wkv_on_a_default_start(monkeypatch):
    from sgl_nvidia_mega.deepseek_v41 import arch

    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())
    monkeypatch.setattr(arch, "directory", lambda: "sm107")
    monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    assert runtime.default_takes("engram_tail", 8)
    assert not runtime.default_takes("engram_tail", 16)
    shipped = frozenset(runtime.SHIPPED_SLOTS) - {"engram_split_wkv"}
    monkeypatch.setattr(runtime, "SLOTS", shipped)
    assert not runtime.default_takes("engram_tail", 8)


@pytest.mark.parametrize("slot", sorted(runtime.SM107_DEFAULT_OFF_SLOTS))
@pytest.mark.parametrize(
    "listed, directory, takes",
    [(False, "sm103", True), (False, "sm107", False), (True, "sm107", True)],
    ids=["gb300_default", "rubin_default_left_off", "rubin_listed"],
)
def test_a_default_start_leaves_the_sm107_default_off_slots_off_on_rubin(
    monkeypatch, slot, listed, directory, takes
):
    """On Rubin a default start leaves attn_wo_a_fp8 (the BF16 wo_a is faster there),
    hop_b_quad_trigger and hop_final_collapse off at attention TP8; listed, they run;
    GB300 keeps them."""
    from sgl_nvidia_mega.deepseek_v41 import arch

    assert runtime.SM107_DEFAULT_OFF_SLOTS == {
        "attn_wo_a_fp8",
        "hop_b_quad_trigger",
        "hop_final_collapse",
    }
    assert runtime.SM107_DEFAULT_OFF_SLOTS <= set(runtime.DEFAULT_ON_SLOTS)
    if listed:
        monkeypatch.setenv(runtime.SLOTS_ENV, slot)
        monkeypatch.setattr(runtime, "SLOTS", frozenset({slot}))
    else:
        monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
        monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    monkeypatch.setattr(arch, "directory", lambda: directory)
    assert runtime.default_takes(slot, 8) is takes
    assert (slot in runtime.slots_here(8)) is takes
    # the other attention-TP8 defaults are unchanged on Rubin
    if not listed:
        assert runtime.default_takes("attn_index_weights_bf16", 8)


def test_the_sm107_only_slots_are_slots():
    """Every SM107_ONLY_SLOTS entry is a default-on or opt-in slot (no stale name)."""
    assert runtime.SM107_ONLY_SLOTS <= set(runtime.DEFAULT_ON_SLOTS) | set(
        runtime.OPT_IN_SLOTS
    )


def _arch_reasons(slot):
    return [r for r in runtime.slot_reasons() if f"slot {slot} is sm107-only" in r]


@pytest.mark.parametrize("slot", sorted(runtime.SM107_ONLY_SLOTS))
@pytest.mark.parametrize("form", ["default", "listed"])
def test_an_sm107_only_slot_off_rubin_is_declined_on_a_default_start_else_refused(
    monkeypatch, caplog, slot, form
):
    """Off Rubin a SM107_ONLY_SLOTS slot is declined on a default start, at attention TP8
    and TP4 shapes, with one log and no start failure; listed, it
    fails the start (a listed slot must build) with a reason that names the slot and the
    GPU's kernel directory, and is declined if asked anyway. On Rubin it is taken as the
    start asks, with no reason (a GB300 start must never reach sm107-only code)."""
    import logging

    from sgl_nvidia_mega.deepseek_v41 import arch

    raw = {"default": None, "listed": slot}[form]
    if raw is None:
        monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    else:
        monkeypatch.setenv(runtime.SLOTS_ENV, raw)
    requested = runtime._requested_slots() | ({slot} if form == "default" else set())
    monkeypatch.setattr(runtime, "SLOTS", frozenset(requested))
    monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())
    monkeypatch.setattr(arch, "directory", lambda: "sm103")
    if form == "default":
        assert _arch_reasons(slot) == []
    else:
        assert _arch_reasons(slot) == [
            f"{runtime.SLOTS_ENV}: slot {slot} is sm107-only; this GPU is sm103"
        ]
    with caplog.at_level(logging.INFO):
        for heads in (8, 16):
            assert not runtime.default_takes(slot, heads)
            assert slot not in runtime.slots_here(heads)
        assert not runtime.takes(slot)
    assert sum(f"slot {slot} declined" in r.getMessage() for r in caplog.records) == 1
    monkeypatch.setattr(arch, "directory", lambda: "sm107")
    assert _arch_reasons(slot) == []
    assert runtime.takes(slot)
    if form != "default":
        assert runtime.default_takes(slot, 16)


def test_a_gb300_start_names_every_listed_sm107_only_slot(monkeypatch):
    """One reason per named sm107-only slot, and none for the others listed with it."""
    from sgl_nvidia_mega.deepseek_v41 import arch

    monkeypatch.setenv(runtime.SLOTS_ENV, "moe_persistent,moe_seam,attn_wo_a_fp8")
    monkeypatch.setattr(runtime, "SLOTS", runtime._requested_slots())
    monkeypatch.setattr(arch, "directory", lambda: "sm103")
    assert [r for r in runtime.slot_reasons() if "sm107-only" in r] == [
        f"{runtime.SLOTS_ENV}: slot moe_persistent is sm107-only; this GPU is sm103",
        f"{runtime.SLOTS_ENV}: slot moe_seam is sm107-only; this GPU is sm103",
    ]


def test_a_gb300_default_start_at_tp8_takes_no_sm107_only_slot(monkeypatch):
    """The crash this guards: a GB300 default start at attention TP8 took
    hop_a_start_trigger and splat it into sm103's build_hop."""
    from sgl_nvidia_mega.deepseek_v41 import arch

    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    monkeypatch.setattr(arch, "directory", lambda: "sm103")
    assert not runtime.slots_here(8) & runtime.SM107_ONLY_SLOTS
    assert not runtime.slots_here(16) & runtime.SM107_ONLY_SLOTS


@pytest.mark.parametrize("slot", sorted(runtime.SM107_ONLY_SLOTS))
@pytest.mark.parametrize("form", ["default", "listed"])
def test_an_sm107_only_slot_is_declined_off_rubin_in_every_form(
    monkeypatch, caplog, slot, form
):
    """Off Rubin a SM107_ONLY_SLOTS slot is declined on a default start or listed, with
    one log; on Rubin it is taken as the start asks (a GB300 start must never reach
    sm107-only code)."""
    import logging

    from sgl_nvidia_mega.deepseek_v41 import arch

    if form == "default":
        monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    else:
        monkeypatch.setenv(runtime.SLOTS_ENV, slot)
    requested = runtime._requested_slots() | {slot}
    monkeypatch.setattr(runtime, "SLOTS", frozenset(requested))
    monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())
    monkeypatch.setattr(arch, "directory", lambda: "sm103")
    with caplog.at_level(logging.INFO):
        assert not runtime.takes(slot)
        assert not runtime.takes(slot)
    assert sum(f"slot {slot} declined" in r.getMessage() for r in caplog.records) == 1
    monkeypatch.setattr(arch, "directory", lambda: "sm107")
    assert runtime.takes(slot)


def test_a_gb300_default_start_takes_no_sm107_only_slot(monkeypatch):
    from sgl_nvidia_mega.deepseek_v41 import arch

    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())
    monkeypatch.setattr(arch, "directory", lambda: "sm103")
    assert not [s for s in runtime.SM107_ONLY_SLOTS if runtime.takes(s)]


def test_a_listed_sm107_only_slot_says_why_the_start_refuses_off_rubin(monkeypatch):
    """A listed slot must build; one whose code is sm107-only names itself and the GPU's
    kernel directory off Rubin, not as a failed build. Real build failures keep the
    builds' reasons, and on Rubin the slot is an ordinary failed build."""
    from sgl_nvidia_mega.deepseek_v41 import arch

    monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())
    monkeypatch.setattr(arch, "directory", lambda: "sm103")
    why = runtime.requested_unbuilt_error(["moe_seam"], "hop A: built")
    assert "slot moe_seam is sm107-only; this GPU is sm103" in why
    assert "built at no width" not in why
    why = runtime.requested_unbuilt_error(
        ["hop_b_wide", "moe_persistent", "moe_seam"], "r"
    )
    assert "slot moe_persistent is sm107-only; this GPU is sm103" in why
    assert "slot moe_seam is sm107-only; this GPU is sm103" in why
    assert "requested slots ['hop_b_wide'] built at no width (r)" in why
    monkeypatch.setattr(arch, "directory", lambda: "sm107")
    why = runtime.requested_unbuilt_error(["moe_seam"], "r")
    assert (
        why == "NVIDIA megakernel: requested slots ['moe_seam'] built at no width (r)"
    )


def test_the_sm103_only_slots_are_slots_and_no_slot_has_two_directories():
    """Every SM103_ONLY_SLOTS entry is a default-on or opt-in slot, and each arch-only
    slot serves one kernel directory (slot_arches)."""
    assert runtime.SM103_ONLY_SLOTS <= set(runtime.DEFAULT_ON_SLOTS) | set(
        runtime.OPT_IN_SLOTS
    )
    assert not runtime.SM103_ONLY_SLOTS & runtime.SM107_ONLY_SLOTS
    for slot in runtime.SM107_ONLY_SLOTS:
        assert runtime.slot_arches(slot) == {"sm107"}
    for slot in runtime.SM103_ONLY_SLOTS:
        assert runtime.slot_arches(slot) == {"sm103"}


@pytest.mark.parametrize("slot", sorted(runtime.SM103_ONLY_SLOTS))
@pytest.mark.parametrize("form", ["default", "listed"])
def test_an_sm103_only_slot_on_rubin_is_declined_on_a_default_start_else_refused(
    monkeypatch, caplog, slot, form
):
    """On Rubin a SM103_ONLY_SLOTS slot is declined on a default start at every shape,
    with one log and no start failure; listed, it fails the start with a reason that
    names the slot and the GPU's kernel directory. On sm103 it is taken as the start
    asks, with no reason (a Rubin start must never reach sm103-only code)."""
    import logging

    from sgl_nvidia_mega.deepseek_v41 import arch

    if form == "default":
        monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    else:
        monkeypatch.setenv(runtime.SLOTS_ENV, slot)
    requested = runtime._requested_slots() | {slot}
    monkeypatch.setattr(runtime, "SLOTS", frozenset(requested))
    monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())
    monkeypatch.setattr(arch, "directory", lambda: "sm107")
    reasons = [r for r in runtime.slot_reasons() if f"slot {slot} is sm103-only" in r]
    if form == "default":
        assert reasons == []
    else:
        assert reasons == [
            f"{runtime.SLOTS_ENV}: slot {slot} is sm103-only; this GPU is sm107"
        ]
    with caplog.at_level(logging.INFO):
        for heads in (8, 16):
            assert not runtime.default_takes(slot, heads)
            assert slot not in runtime.slots_here(heads)
        assert not runtime.takes(slot)
    assert sum(f"slot {slot} declined" in r.getMessage() for r in caplog.records) == 1
    why = runtime.requested_unbuilt_error([slot], "r")
    assert f"slot {slot} is sm103-only; this GPU is sm107" in why
    monkeypatch.setattr(arch, "directory", lambda: "sm103")
    assert not [r for r in runtime.slot_reasons() if "sm103-only" in r]
    assert runtime.takes(slot)


def test_a_gb300_default_start_refuses_for_no_sm107_only_slot():
    """A default start's sm107-only slots are default-on ones, which it leaves off where
    they build nothing (runtime.build's "default slots left off"), so off Rubin it
    starts without them instead of refusing."""
    shipped = set(runtime.SHIPPED_SLOTS) & runtime.SM107_ONLY_SLOTS
    assert shipped <= set(runtime.DEFAULT_ON_SLOTS)


@pytest.mark.parametrize("directory", ["sm107", "sm103"])
def test_the_engram_tail_is_a_rubin_tp8_default(monkeypatch, directory):
    """A default start takes the Engram tail on Rubin with engram_split_wkv, at
    attention TP8 only; listed, it runs at TP4 too; off Rubin it declines
    (SM107_ONLY_SLOTS). engram_publish stays a default at both head counts, on either
    directory."""
    from sgl_nvidia_mega.deepseek_v41 import arch

    slot = "engram_tail"
    rubin = directory == "sm107"
    assert slot in runtime.SM107_ONLY_SLOTS
    assert (
        "engram_publish" not in runtime.TP8_DEFAULT_SLOTS | runtime.RUBIN_ATTN_TP8_SLOTS
    )
    monkeypatch.setattr(arch, "directory", lambda: directory)
    monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())
    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    assert runtime.default_takes(slot, 8) is rubin
    assert not runtime.default_takes(slot, 16)
    assert runtime.default_takes("engram_publish", 16)
    assert runtime.default_takes("engram_publish", 8)
    monkeypatch.setenv(runtime.SLOTS_ENV, f"engram,engram_publish,{slot}")
    monkeypatch.setattr(runtime, "SLOTS", runtime._requested_slots())
    assert runtime.default_takes(slot, 16) is rubin


def test_engram_split_wkv_is_a_rubin_tp8_default():
    """The split WKV is a default slot at attention TP8 only (labelled numerics)."""
    assert "engram_split_wkv" in runtime.DEFAULT_ON_SLOTS
    assert "engram_split_wkv" not in runtime.OPT_IN_SLOTS
    assert "engram_split_wkv" in runtime.RUBIN_ATTN_TP8_SLOTS
    assert "engram_split_wkv" in runtime.NUMERICS_CHANGE_SLOTS


def _requested(monkeypatch, raw):
    monkeypatch.setenv(runtime.SLOTS_ENV, raw)
    return runtime._requested_slots()


def test_a_bare_list_is_not_a_default_start(monkeypatch):
    assert _requested(monkeypatch, "moe_front,hop_b") == {"moe_front", "hop_b"}
    assert not runtime.default_start()
    assert _requested(monkeypatch, "") == set()
    assert not runtime.default_start()
