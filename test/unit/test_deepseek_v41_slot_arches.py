# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The architectures each slot serves (runtime.slot_arches): GB300 serves the slots and
default lists it served before Rubin had any, and no slot whose kernels are Rubin's
alone is reachable on sm103, on a default start or listed."""

import pytest

from sgl_nvidia_mega.deepseek_v41 import arch, runtime

# GB300's slot lists as on the main branch (9a9e6a16, with #165), which has no Rubin
# slots (each slot served on sm103): a slot added for Rubin alone must leave them as
# they are.
GB300_SHIPPED = (
    "hop_a",
    "moe",
    "gate",
    "attn",
    "embed",
    "two_shot",
    "markov",
    "draft_lm_head",
    "aux_mean_stats",
    "gate_wide",
    "shared_ll",
    "hop_a_batch2",
    "engram",
    "attn_qkv_a",
    "attn_qkv_a_bf16",
    "index_q_mxfp8_in",
    "attn_indexer",
    "hc_prenorm",
    "hop_b",
    "hop_b_wide",
    "early_trigger",
    "hop_b_start_trigger",
    "draft",
    "draft_moe",
    "draft_gate",
    "draft_tail",
    "draft_post",
    "draft_hop",
    "draft_seam",
    "draft_attn",
    "draft_qfront",
    "draft_wo_a",
    "draft_swapab",
    "draft_qkv_a",
    "draft_prenorm",
    "draft_qkv_a_ll",
    "draft_wo_b_ll",
    "sched_ahead",
    "req_pos_once",
    "kv_before_wait",
    "gate_route",
    "gate_route_quant",
    "gemm2_pipe",
    "hop_mbar",
    "attn_indexer_narrow",
    "attn_indexer_fused",
    "shared_fold",
    "shared_fold_quant",
    "shared_fold_early_release",
    "shared_down_ll",
    "prologue_fork",
    "hc_coeff_fused",
    "markov_lowlat",
    "attn_q_norm_gemm",
    "attn_compressor_priority",
    "gate_route_early",
    "router_2stage_quant",
    "markov_tail",
    "draft_stage0_table",
    "engram_publish",
    "engram_wkv_ll",
    "attn_indexer_logits_q6",
    "gemm2_k128_3cta",
    "gemm2_reg_pool",
    "hop_b_quad_trigger",
    "markov_shard_logits",
    "target_lm_head_xload",
    "attn_wo_a_fp8",
    "attn_index_weights_bf16",
    "attn_index_q_first",
    "attn_cluster_merge",
    "draft_stage0_first",
    "draft_embed",
    "draft_final_collapse",
    "swapab_h8",
    "wo_a_g1",
    "target_lm_head",
    "target_lm_head_mxfp8",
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
)
GB300_DEFAULT_ON = (
    "gate_route",
    "gate_route_quant",
    "gemm2_pipe",
    "hop_mbar",
    "attn_indexer_narrow",
    "attn_indexer_fused",
    "shared_fold",
    "shared_fold_quant",
    "shared_fold_early_release",
    "shared_down_ll",
    "prologue_fork",
    "hc_coeff_fused",
    "markov_lowlat",
    "attn_q_norm_gemm",
    "attn_compressor_priority",
    "gate_route_early",
    "router_2stage_quant",
    "markov_tail",
    "draft_stage0_table",
    "engram_publish",
    "engram_wkv_ll",
    "attn_indexer_logits_q6",
    "gemm2_k128_3cta",
    "gemm2_reg_pool",
    "hop_b_quad_trigger",
    "markov_shard_logits",
    "target_lm_head_xload",
    "attn_wo_a_fp8",
    "attn_index_weights_bf16",
    "attn_index_q_first",
    "attn_cluster_merge",
    "draft_stage0_first",
    "draft_embed",
    "draft_final_collapse",
    "swapab_h8",
    "wo_a_g1",
    "target_lm_head",
    "target_lm_head_mxfp8",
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
)
GB300_OPT_IN = (
    "hop_b_cap16",
    "lm_head_pinned_tactic",
    "draft_lm_head_mxfp8",
)
GB300_TP8_DEFAULT = (
    "attn_cluster_merge",
    "attn_index_q_first",
    "attn_index_weights_bf16",
    "attn_wo_a_fp8",
    "draft_embed",
    "draft_final_collapse",
    "draft_stage0_first",
)
GB300_NUMERICS_CHANGE = (
    "attn_compressor_fast",
    "attn_core_lean",
    "attn_core_lean_window_split",
    "attn_q_cluster",
    "draft_lm_head_bf16",
    "draft_lm_head_mxfp8",
    "draft_shared_ll",
    "engram_gate_fuse",
    "hc_prenorm",
    "hop_b_wide",
    "hop_final_collapse",
    "moe_balanced",
    "shared_ll",
    "swapab_h8",
    "target_lm_head",
    "target_lm_head_mxfp8",
    "wo_a_g1",
    "wo_b_publish_split",
)


def _on(monkeypatch, directory, raw=None, layout="v4"):
    """``runtime`` as a start on ``directory`` sees it: a default start, or ``raw`` as
    the slot list."""
    if raw is None:
        monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
        monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    else:
        monkeypatch.setenv(runtime.SLOTS_ENV, raw)
        monkeypatch.setattr(runtime, "SLOTS", runtime._requested_slots())
    monkeypatch.setattr(runtime, "_ARCH_DECLINED", set())
    monkeypatch.setattr(runtime, "kv_layout", lambda: layout)
    monkeypatch.setattr(arch, "directory", lambda: directory)


def _gb300(slots):
    return [s for s in slots if "sm103" in runtime.slot_arches(s)]


def test_gb300_serves_the_slot_lists_it_served_before_rubin(monkeypatch):
    _on(monkeypatch, "sm103")
    assert _gb300(runtime.SHIPPED_SLOTS) == list(GB300_SHIPPED)
    assert _gb300(runtime.DEFAULT_ON_SLOTS) == list(GB300_DEFAULT_ON)
    assert _gb300(runtime.OPT_IN_SLOTS) == list(GB300_OPT_IN)
    assert sorted(runtime.TP8_DEFAULT_SLOTS) == list(GB300_TP8_DEFAULT)
    assert sorted(_gb300(runtime.NUMERICS_CHANGE_SLOTS)) == list(GB300_NUMERICS_CHANGE)
    assert [s for s in runtime.SHIPPED_SLOTS if runtime.arch_takes(s)] == list(
        GB300_SHIPPED
    )


@pytest.mark.parametrize("layout", ["v4", runtime.CORE_LEAN_KV_LAYOUT])
@pytest.mark.parametrize("heads", [16, runtime.TP8_LOCAL_HEADS])
def test_a_gb300_default_start_takes_the_slots_it_took_before_rubin(
    monkeypatch, heads, layout
):
    """GB300's default start: every shipped slot of its list, the TP8 ones at attention
    TP8 only and attn_core_lean on its KV layout only, as before Rubin had slots."""
    _on(monkeypatch, "sm103", layout=layout)
    want = {
        s
        for s in GB300_SHIPPED
        if not (s in GB300_TP8_DEFAULT and heads != runtime.TP8_LOCAL_HEADS)
        if not (s == "attn_core_lean" and layout != runtime.CORE_LEAN_KV_LAYOUT)
    }
    assert runtime.slots_here(heads) == want


def _rubin_alone():
    return sorted(
        s
        for s in (*runtime.SHIPPED_SLOTS, *runtime.OPT_IN_SLOTS)
        if "sm103" not in runtime.slot_arches(s)
    )


def test_the_rubin_alone_slots_are_the_sm107_only_slots():
    assert _rubin_alone() == sorted(runtime.SM107_ONLY_SLOTS)
    assert not set(_rubin_alone()) & set(GB300_SHIPPED + GB300_OPT_IN)


@pytest.mark.parametrize("slot", _rubin_alone() or ["(none)"])
@pytest.mark.parametrize("heads", [16, runtime.TP8_LOCAL_HEADS])
def test_no_rubin_alone_slot_is_reachable_on_sm103(monkeypatch, slot, heads):
    """On sm103 a Rubin-alone slot is declined on a default start (default_takes,
    takes) and refuses a start that lists it (slot_reasons)."""
    if slot == "(none)":
        pytest.skip("no slot serves Rubin alone")
    _on(monkeypatch, "sm103")
    assert slot not in runtime.slots_here(heads)
    assert not runtime.default_takes(slot, heads)
    assert not runtime.takes(slot)
    _on(monkeypatch, "sm103", raw=slot)
    assert not runtime.default_takes(slot, heads)
    assert any(f"slot {slot} is sm107-only" in r for r in runtime.slot_reasons())


def test_an_unlisted_slot_serves_gb300_alone(monkeypatch):
    """A slot in no SLOT_ARCHES list serves sm103 only: Rubin serving is opt-in."""
    assert runtime.slot_arches("a_slot_not_listed") == runtime.GB300_ONLY
    for slot in runtime.SM103_ONLY_SLOTS:
        assert runtime.slot_arches(slot) == runtime.GB300_ONLY
    _on(monkeypatch, "sm107")
    assert not runtime.arch_takes("a_slot_not_listed")


def test_every_slot_of_gb300s_list_lists_its_architectures():
    """Each shipped or opt-in slot is listed for the architectures that serve it, except
    the GB300-alone ones, which an empty list means."""
    for slot in (*runtime.SHIPPED_SLOTS, *runtime.OPT_IN_SLOTS):
        if slot in runtime.SM103_ONLY_SLOTS:
            assert slot not in runtime.SLOT_ARCHES
        else:
            assert slot in runtime.SLOT_ARCHES, slot
