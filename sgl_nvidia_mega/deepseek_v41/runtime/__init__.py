# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The megakernel runtime: the executor of a covered decode step (``executor``), its
per-step state (``state``), the embedding (``embedding``), and ``build``, which SGLang
runs through the spec once the model is prepared and before the KV cache is sized."""

from __future__ import annotations

import os
from typing import Any

import msgspec

from sgl_nvidia_mega.deepseek_v41 import arch

# Slots described with the opt-in slots below that run by default: each measured faster
# served at batch 1 (a 95 % interval below zero; the TP8_DEFAULT_SLOTS and attn_core_lean
# as a group, in the full stack at attention TP8) and passed the accuracy checks, and each
# is bitwise with the path it replaces except those in NUMERICS_CHANGE_SLOTS. On a default
# start (no SLOTS_ENV) one that has nothing to serve stays off instead of refusing the
# start (see default_takes for where a default start takes the TP8_DEFAULT_SLOTS, the
# RUBIN_ATTN_TP8_SLOTS and attn_core_lean); listed in SLOTS_ENV it must build like any
# other slot.
# markov_shard_logits and moe_balanced act only when SGLang asks for them
# (step_logits_shard_only; balanced or redundant expert storage), and otherwise leave the
# step as it was.
DEFAULT_ON_SLOTS = (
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
    "engram_tail",
    "engram_wkv_ll",
    "attn_indexer_logits_q6",
    "gemm2_k128_3cta",
    "gemm2_reg_pool",
    "hop_b_quad_trigger",
    "markov_shard_logits",
    "target_lm_head_xload",
    # measured in the full batch-1 stack at attention TP8 (TP8_DEFAULT_SLOTS)
    "attn_wo_a_fp8",
    "attn_index_weights_bf16",
    "attn_index_q_first",
    "attn_cluster_merge",
    "draft_stage0_first",
    "draft_embed",
    "draft_final_collapse",
    # hop_a_start_trigger: hop A's Lamport consumer releases its dependents (the router,
    # the shared expert's quant, the next mix's coefficients) at its start, not after its
    # poll, so their prologues and weight loads overlap the poll (bitwise; attention TP8,
    # RUBIN_ATTN_TP8_SLOTS)
    "hop_a_start_trigger",
    # draft_moe_front (dsv41_moe_front): the DSpark draft stages' router GEMM,
    # top-k, route record and routed-input quant in one launch (bitwise; Rubin)
    "draft_moe_front",
    # moe_front (dsv41_moe_front): the target MoE layers' router GEMM, top-k,
    # route record and routed-input quant in one launch (bitwise; Rubin)
    "moe_front",
    # moe_persistent: the routed pair's GEMM1 + GEMM2 of 1-48-row calls on vLLM's
    # persistent CuTe DSL GEMMs (sm107/moe/persistent_pair.py), target and draft, bitwise
    # with the NVRTC pair
    "moe_persistent",
    # moe_seam: with moe_persistent and hop_b, a
    # target layer's GEMM2 of hop B's widths writes into a sentinel-armed buffer and
    # triggers at its start, so hop B's finalize polls the rows as they land and publishes
    # before GEMM2's grid completes; at the MoE TP4 shape past 8 rows with GEMM1
    # on the ready handoff and an SM reserve (sm107/moe/persistent_pair.py; bitwise)
    "moe_seam",
    # numerics changes (NUMERICS_CHANGE_SLOTS)
    # engram_split_wkv: with the Engram prefetch, each rank multiplies only its WKV column
    # quarter even where FlashInfer's low-M GEMM sums that N's K in another order than
    # SGLang's whole GEMM (split-K at TP8, where the prefetch otherwise runs every column
    # on every rank and the Engram publish and tail do not build); not
    # bitwise there (the quarters checked by value); attention TP8
    "engram_split_wkv",
    # target_lm_head_ll (target LM head): with target_lm_head_mxfp8, the 1-8 rows
    # on FlashInfer's low-latency MXFP8 GEMM (W8A8: the head's input as MXFP8 too), its
    # input from one combine + RMSNorm + MXFP8 launch (SGLang's hc_combine_norm_mxfp8) in
    # place of the combine, the norm and the weight stream (attention TP8: its tactics
    # are tuned for the TP8 vocabulary shard)
    "target_lm_head_ll",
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
    "attn_qnorm_defer",
    # attn_wo_b_wide: with attn, wo_b's TP-partial past 8 rows on the low-latency GEMM's
    # wide tile where the shape has a wide tactic, in place of SGLang's MXFP8 GEMM (the
    # low-latency kernel's K order: a numerics change)
    "attn_wo_b_wide",
    # attn_e (attnE): with attn, on swap-AB's layers at attention TP4 (16 local heads)
    # with a ratio-1/2 compressed cache, 13-48 rows: vLLM's SparseMlaDecodeCute on a
    # uniform-E4M3 copy of the V4 KV rows the build keeps beside SGLang's pool
    # (attention/attnE.py; FP8 query and P: a numerics change)
    "attn_e",
    "attn_compressor_fast",
    "engram_gate_fuse",
    "draft_lm_head_bf16",
)
# Default-on slots a default start takes at attention TP8 (8 local heads) only: at
# attention TP4 (16 local heads) the group measured about 70 us per step slower served at
# batch 1, and seeded T=1 outputs changed (attn_cluster_merge and draft_final_collapse do
# not build there: 8 local heads only, no draft hop); listed, they run at TP4 too
TP8_DEFAULT_SLOTS = frozenset(
    {
        "attn_wo_a_fp8",
        "attn_index_weights_bf16",
        "attn_index_q_first",
        "attn_cluster_merge",
        "draft_stage0_first",
        "draft_embed",
        "draft_final_collapse",
    }
)
TP8_LOCAL_HEADS = 8
# Default-on slots a default start takes on Rubin at attention TP8 (8 local heads) only:
# Rubin attention-TP8 paths, slower at 16 local heads (cause not located); and
# engram_split_wkv, a numerics change whose accuracy is checked at attention TP8 only.
# Listed, they run at TP4 too
RUBIN_ATTN_TP8_SLOTS = frozenset({"hop_a_start_trigger", "engram_split_wkv"})
# Default-on slots a default start leaves off on Rubin (the sm107 kernel directory):
# attn_wo_a_fp8's E4M3 wo_a is slower there served at attention TP8 than the BF16 wo_a
# it recovers exactly (bitwise either way: the fused wo_a widens it in shared memory
# before the same MMAs); hop_b_quad_trigger and
# hop_final_collapse, not measured on Rubin (hop_final_collapse changes numerics);
# listed, they run there too
SM107_DEFAULT_OFF_SLOTS = frozenset(
    {"attn_wo_a_fp8", "hop_b_quad_trigger", "hop_final_collapse"}
)
# Slots served on Rubin (the sm107 kernel directory) alone: their implementation is a
# build argument, function or module sm103's lacks, or a Rubin path of the shared
# modules that GB300's serving leaves as it was. Off Rubin a default start declines them
# (default_takes / takes, one log each), and a listed one fails the start
# (slot_reasons: a listed slot must build), so a GB300 start never reaches them. A new
# slot that needs sm107-only code goes here.
SM107_ONLY_SLOTS = frozenset(
    {
        # the Rubin attention TP8 paths of the shared modules: the target LM head on
        # FlashInfer's low-latency MXFP8 GEMM, and the Engram prefetch's column quarters
        # and one-launch tail
        "target_lm_head_ll",
        "engram_split_wkv",
        "engram_tail",
        # sm107 mxfp8_ll.linear_wide (chain.wide_tactic)
        "attn_wo_b_wide",
        # sm107 attention.vllm_sparse_mla and attention.attnE_shadow
        "attn_e",
        # sm107 runner.build_hop(hop_a_start_trigger=)
        "hop_a_start_trigger",
        # sm107 moe/router_mma front + routed_expert_gemm.bind_front
        "moe_front",
        "draft_moe_front",
        # sm107 moe/persistent_pair (routed_expert_gemm.bind_persistent / enable_seam);
        # moe_seam also sm107 build_hop(seam=) and
        # all_reduce_mhc.compile_finalize_publish(seam=)
        "moe_persistent",
        "moe_seam",
        # sm107 attention/qnorm_defer
        "attn_qnorm_defer",
    }
)
# Slots whose implementation is in the sm103 kernel directory alone, declined on Rubin
# as SM107_ONLY_SLOTS are off it. A new slot that needs sm103-only code goes here.
SM103_ONLY_SLOTS = frozenset(
    {
        # sm103 moe.routed_expert_gemm: RoutedExpertGemm(gemm2_k128=), gemm2_k128_applies
        "gemm2_k128_3cta",
        # sm103 mxfp8_ll.pad_weight_k_128, swiglu_mxfp8_buffers(q_stride=)
        "shared_down_ll",
        # sm103 attention.core_lean's window split
        "attn_core_lean_window_split",
        # sm103 moe.router_mma's 2-stage router + quant + route (load_router_2stage_quant,
        # EarlyRouter(weight_evict_first=)), RoutedExpertGemm.bind_router_2stage
        "router_2stage_quant",
        # sm103 mxfp8_ll on the Engram WKV quarters (engram/prefetch.py)
        "engram_wkv_ll",
        # sm103 attention.fused_index_k / fused_compress_index_k (attention/compressor.py)
        "attn_compressor_fast",
        # the fused collect + gate + combine-norm-MXFP8 kernels in engram/exchange.cu,
        # measured and checked on sm103 only
        "engram_gate_fuse",
        # sm103 lm_head_bf16 (DraftLmHead.bf16_fused)
        "draft_lm_head_bf16",
    }
)
# The slots of GB300's kernels that Rubin serves too: the sm107 kernel directory holds
# their Rubin kernels, or their code is the same on both, and a default start on Rubin
# takes them wherever they build. Each slot lists the kernel directories that serve it
# (SLOT_ARCHES): these serve both, SM107_ONLY_SLOTS Rubin alone, and a slot listed in
# neither serves GB300 (sm103) alone, as SM103_ONLY_SLOTS do. A new slot therefore
# reaches Rubin only once it is listed here or in SM107_ONLY_SLOTS.
SM107_TOO_SLOTS = frozenset(
    {
        "attn",
        "attn_cluster_merge",
        "attn_compressor_priority",
        "attn_core_lean",
        "attn_index_q_first",
        "attn_index_weights_bf16",
        "attn_indexer",
        "attn_indexer_fused",
        "attn_indexer_logits_q6",
        "attn_indexer_narrow",
        "attn_q_cluster",
        "attn_q_norm_gemm",
        "attn_qkv_a",
        "attn_qkv_a_bf16",
        "attn_wo_a_fp8",
        "aux_mean_stats",
        "draft",
        "draft_attn",
        "draft_embed",
        "draft_final_collapse",
        "draft_gate",
        "draft_hop",
        "draft_lm_head",
        "draft_lm_head_mxfp8",
        "draft_moe",
        "draft_post",
        "draft_prenorm",
        "draft_qfront",
        "draft_qkv_a",
        "draft_qkv_a_ll",
        "draft_seam",
        "draft_shared_ll",
        "draft_stage0_first",
        "draft_stage0_table",
        "draft_swapab",
        "draft_tail",
        "draft_wo_a",
        "draft_wo_b_ll",
        "early_trigger",
        "embed",
        "engram",
        "engram_publish",
        "gate",
        "gate_route",
        "gate_route_early",
        "gate_route_quant",
        "gate_wide",
        "gemm2_pipe",
        "gemm2_reg_pool",
        "hc_coeff_fused",
        "hc_prenorm",
        "hop_a",
        "hop_a_batch2",
        "hop_b",
        "hop_b_cap16",
        "hop_b_quad_trigger",
        "hop_b_start_trigger",
        "hop_b_wide",
        "hop_final_collapse",
        "hop_mbar",
        "index_q_mxfp8_in",
        "kv_before_wait",
        "lm_head_pinned_tactic",
        "markov",
        "markov_lowlat",
        "markov_shard_logits",
        "markov_tail",
        "moe",
        "moe_balanced",
        "prologue_fork",
        "req_pos_once",
        "sched_ahead",
        "shared_fold",
        "shared_fold_early_release",
        "shared_fold_quant",
        "shared_ll",
        "swapab_h8",
        "target_lm_head",
        "target_lm_head_mxfp8",
        "target_lm_head_xload",
        "two_shot",
        "wo_a_g1",
        "wo_b_publish_split",
    }
)
GB300_ONLY = frozenset({"sm103"})
# The kernel directories that serve each listed slot (an unlisted slot: GB300_ONLY)
SLOT_ARCHES = {
    **{slot: frozenset({"sm103", "sm107"}) for slot in SM107_TOO_SLOTS},
    **{slot: frozenset({"sm107"}) for slot in SM107_ONLY_SLOTS},
}


def slot_arches(slot: str) -> frozenset:
    """The kernel directories whose kernels serve slot ``slot`` (SLOT_ARCHES; a slot not
    listed there serves GB300's sm103 alone)."""
    return SLOT_ARCHES.get(slot, GB300_ONLY)


def _arch_only(slot: str) -> str:
    """``slot_arches`` as the refusals name it ("sm107", or "sm103/sm107")."""
    return "/".join(sorted(slot_arches(slot)))


_ARCH_DECLINED: set = set()
# The SGLang KV layout slot attn_core_lean reads; a default start takes the slot only on it
CORE_LEAN_KV_LAYOUT = "v41_new"
# The slots that are not bitwise with the path they replace (a different summation order
# or encoding; the step's accuracy is checked with evals, not bit for bit)
NUMERICS_CHANGE_SLOTS = frozenset(
    {
        "shared_ll",
        "hc_prenorm",
        "hop_b_wide",
        "swapab_h8",
        "wo_a_g1",
        "target_lm_head",
        "target_lm_head_mxfp8",
        "target_lm_head_ll",
        "draft_lm_head_bf16",
        "draft_lm_head_mxfp8",
        "attn_q_cluster",
        "draft_shared_ll",
        "wo_b_publish_split",
        "attn_core_lean",
        "attn_core_lean_window_split",
        "hop_final_collapse",
        "moe_balanced",
        "engram_split_wkv",
        "attn_qnorm_defer",
        "attn_wo_b_wide",
        "attn_e",
        "attn_compressor_fast",
        "engram_gate_fuse",
    }
)
# The kernel slots this package ships; with the megakernel on, all of them run. The
# Engram prefetch needs SGLang's per-rank Engram host table (spec.REQUIREMENTS).
SHIPPED_SLOTS = (
    "hop_a",
    "moe",
    "gate",
    "attn",
    "embed",
    "two_shot",
    "markov",
    "draft_lm_head",
    # aux_mean_stats: the DSpark capture layers' streams mean on the mHC stats stream,
    # beside the attention instead of on the main stream before it (bitwise)
    "aux_mean_stats",
    # gate_wide: the fast gate top-k at every routed width (1-48), target and draft
    "gate_wide",
    # shared_ll: the shared expert's gate_up on the low-latency GEMM, quantized at the
    # MoE fork on the alternate stream (moe/shared_ll.py; not bitwise: summation order)
    "shared_ll",
    # hop_a_batch2: hop A at 9-16 rows (batch 2) on the fused wo_a's row-tile scales
    "hop_a_batch2",
    "engram",
    "attn_qkv_a",
    "attn_qkv_a_bf16",
    # index_q_mxfp8_in: the indexer wq_b reads the chain's q_lora quant (bitwise)
    "index_q_mxfp8_in",
    # attn_indexer: a covered step's indexer top-k in the plugin's forward, the index
    # query and head weights on the layer's second stream (attention/indexer.py; bitwise)
    "attn_indexer",
    # hc_prenorm: the mHC coefficients from DeepGEMM's TF32 prenorm (not bitwise)
    "hc_prenorm",
    "hop_b",
    # hop_b_wide: hop B (the MoE post) at 9-48 rows on a mailbox of its own, writing
    # row-tile scales for wqkv_a on the wide low-latency GEMM (not bitwise past 8 rows)
    "hop_b_wide",
    "early_trigger",
    # hop_b_start_trigger: the MoE post's Lamport consumer lets the next layer's
    # first GEMM launch at its start, so its weight loads overlap the poll (bitwise)
    "hop_b_start_trigger",
    "draft",
    "draft_moe",
    "draft_gate",
    "draft_tail",
    "draft_post",
    # draft_hop: at attention TP8 (MoE TP4 x EP2 or MoE TP8), where SGLang has no fused post,
    # draft_post's posts on the plugin's Lamport all-reduce + mHC (no effect at TP4)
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
    # kv_before_wait: on the low-ratio layers swap-AB gathers the window KV before its
    # PDL wait; a layer's own sparse range (its top-k's selection, its compressor's
    # rows) only after it, since a captured stream join is a programmatic edge and
    # SGLang's top-k releases its dependents before it writes (bitwise). The window KV
    # store also releases before it stores; its rows are still gathered before the wait
    "kv_before_wait",
    *DEFAULT_ON_SLOTS,
)
# the draft's slots, which build with the draft spec
DRAFT_SLOTS = frozenset(
    {
        "markov",
        "draft_lm_head",
        "draft_lm_head_bf16",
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
        "draft_embed",
        "draft_prenorm",
        "draft_qkv_a_ll",
        "draft_wo_b_ll",
        "markov_lowlat",
        "markov_tail",
        "markov_shard_logits",
        "draft_final_collapse",
        "draft_stage0_table",
        "draft_stage0_first",
        "draft_shared_ll",
        "draft_moe_front",
    }
)
# Slots that run only when listed (OPT_IN_SLOTS), and what the others do (draft_embed: the
# draft's tokens from the target's gathered table; hop_b_cap16: hop_b_wide's row tiles at 9-16 rows only, no 48-row
# mailbox, which measured +16 us on the batch-1 verify graph; target_lm_head: the
# target's LM head on FlashInfer's low-M kernel at 1-8 rows, not bitwise; hop_b_quad_trigger:
# hop B's finalize-publish lets the consumer launch right after its own wait, not at its end;
# lm_head_pinned_tactic: the low-M LM heads on one fixed tactic per row count, untuned;
# hop_mbar: the Lamport consumers' RMSNorm sums cross the cluster by st.async onto
# mbarriers, not a cluster barrier, bitwise; hop_final_collapse: the last layer's hop B
# also writes the head's mHC collapse, so the head runs only its RMSNorm (bitwise at
# TP4; not bitwise at attention TP8 + EP2, where one DSpark proposal in 4183 verify steps
# differed and one prompt took an extra verify step, with the same target outputs);
# attn_indexer_narrow: slot attn_indexer at the swap-AB widths too (1-24 rows);
# attn_indexer_fused: that, and the candidate consumers' logits + top-k at 1-8 rows in
# one cluster launch, sm103/attention/reindex_select.py;
# target_lm_head_mxfp8 / draft_lm_head_mxfp8: the target's / the draft's LM head at 1-8
# rows on an MXFP8 copy of the shard, a numerics change; the draft's is measurement only,
# plan.MEASUREMENT_ONLY_SLOTS;
# shared_fold: slot shared_ll's gate_up epilogue writes the clamped SwiGLU, bitwise;
# shared_fold_quant: it also writes down_proj's MXFP8 input, bitwise;
# shared_fold_early_release: that GEMM releases down_proj's GEMM at its loads, as
# FlashInfer's own gate_up does, not after its stores;
# prologue_fork: the Engram hashes forked at the step start and the embedding written
# into the streams, bitwise; hc_coeff_fused: the prenorm's mHC coefficients in one
# launch, bitwise with hc_prenorm's two;
# swapab_h8 / wo_a_g1: at attention TP8, swap-AB on the 8 local heads and the fused wo_a
# on the 1 local group, target and draft, in place of SGLang's FlashMLA and einsum, which
# TP8 runs (each bitwise to its TP4 kernel on the same heads / group, not to SGLang's
# TP8 arm, so a numerics change against SGLang at TP8); no effect at TP4;
# gate_route: the router's top-k and the routed pair's route
# record in one cluster launch at 1-8 rows, target and draft (sm103/moe/src/gate_route.cuh;
# bitwise with gate_topk + route); gate_route_quant: that launch also writes the routed
# input's MXFP8 quant (FlashInfer's linear-layout mxfp8_quantize bit for bit,
# sm103/moe/src/route_quant.cuh), so the MoE half forks no routed-quant stream and the
# top-k launches as the router's programmatic dependent, target and draft (bitwise);
# gate_route_early: SGLang's tensor-core router GEMM (tiny_gemm_bf16's MMA kernel, on its
# own schedule) rebuilt in the plugin (sm103/moe/src/router_mma.cu) to release that
# launch once its weight loads are issued, not after its cluster reduction, so the
# top-k's setup runs beside the GEMM; target and draft, bitwise (build checks the logits
# against tiny_gemm_bf16);
# markov_lowlat: the Markov chain's low-latency exchange, converged pollers and acquire
# loads, the direct exchange to 4 rows at world 4 and 2 at world 8, the narrow kernel to
# 8 rows at every world; bitwise);
# attn_q_norm_gemm: at 1-8 rows the q_lora norm + MXFP8 quant inside wq_b's GEMM in
# the layers without an indexer, target and draft (sm103/attention/q_norm_gemm.py;
# bitwise; 0-0.5 us a layer); attn_index_q_first: the plugin indexer's index query
# (wq_b, RoPE + pack) on the main stream and wq_b on the second, so the index chain does
# not wait for the SMs wq_b and the attention hold (bitwise); attn_index_weights_bf16:
# the index head weights the BF16 scorers read made beside the head weights, not cast
# before the logits (bitwise); attn_cluster_merge: swap-AB merges a row's tiles through its
# CTA cluster's shared memory instead of the separate combine (swapab.cluster_merge_takes:
# 8 heads, the low-ratio range, 1-8 rows), target and draft, bitwise; gemm2_pipe: the routed
# GEMM2, target and draft, on muLLM's reference-pipeline + prelude build of the same
# kernel (bitwise); attn_q_cluster: at 1-8 rows the q_lora norm + MXFP8 quant + wq_b in
# one cluster launch in the target's layers without an indexer
# (sm103/attention/q_cluster.py, ahead of attn_q_norm_gemm), a numerics change:
# a different RMS order and the FP8 mma.sync k-block fold in place of FlashInfer's GEMM;
# attn_wo_a_fp8: the target's fused wo_a streams wo_a as E4M3 with 32x32 UE8M0 scales
# (half the bytes), recovered from SGLang's BF16 wo_a and widened exactly in shared memory;
# bitwise where the recovery is exact, which build checks per layer;
# attn_compressor_priority (a scheduling switch derived from muLLM, NVIDIA Corporation,
# Apache-2.0; bitwise: the same kernels on the same inputs): the compressor layers'
# compressor on a stream at the device's highest priority;
# attn_core_lean: at 1-8 rows on attention TP8's 8 heads, muLLM's one-launch sparse
# attention core (cluster merge with the sink and the inverse RoPE in the kernel) in
# place of swap-AB + combine, target and draft, on SGLang's v41_new KV layout
# (SGLANG_DSV4_KV_LAYOUT=v41_new; swap-AB reads only the V4 layout), a numerics change:
# the V4.1 KV encodings, P in BF16, muLLM's split and merge order;
# markov_tail: the Markov chain's kernel also advances the draft-noise offset and, when
# SGLang hands the proposal its verify ids, writes [anchor | draft tokens] there (the
# add and SGLang's concat after the chain, bitwise); markov_shard_logits: when SGLang asks
# for it (its vocab-parallel fused accept reads only the own draft columns), each rank keeps
# only its shard of the step logits: no peer staging, no publishing fence, no epilogue copy
# (the draft logits stay sharded per rank as in muLLM; the kept values bitwise);
# draft_final_collapse: with draft_hop, the last draft stage's MoE post also writes the
# head's mHC collapse, so the draft forward skips its hc_combine (bitwise);
# draft_moe_front: with draft_gate, gate_route_early and
# gate_route_quant, the draft stages' router GEMM (gate_route_early's rebuild of SGLang's
# tiny_mma kernel), top-k, route record and routed-input MXFP8 in one launch
# (sm107/moe/src/router_mma.cu ROUTER_FRONT: the router CTAs post each logit's routing
# slot, a gate CTA of the same grid polls them, takes the top-k and builds the record) in
# place of the router GEMM and gate_route_quant's launch; the DSpark draft router (128
# experts, top-3) at the widths the early router serves, checked bit for bit against that
# chain at build (bitwise);
# moe_front (as draft_moe_front): with
# gate_route_early and gate_route_quant, the target layers' router GEMM (top-6 over 384
# experts), top-k, route record and routed-input MXFP8 in one launch at the widths the
# early router serves (sm107/moe/src/router_mma.cu ROUTER_FRONT + FRONT_ROW_CTAS: the
# router CTAs post each logit's routing slot, a cluster of gate CTAs of the same grid,
# one per row, polls them, takes the top-k and builds the record), in place of the
# router GEMM and gate_route_quant's launch, so GEMM1 launches once the gate has the
# top-k (router_mma.front_release); checked bit for bit against that chain on
# each layer at build (bitwise);
# draft_stage0_table: the first draft stage's input norm, [wq_a; wkv] GEMM, q-LoRA norm
# and wq_b are a function of each row's token id, so one launch gathers the query rows and
# the window K/V rows from a per-token table (draft_stage0.py; design derived from
# TensorRT-LLM's DSpark stage-0 token table), filled by the live kernels at the first eager
# forward and checked bit for bit per width before a step takes it (bitwise; ~1.1 GiB a
# GPU at TP8); draft_shared_ll: the draft stages' shared expert as slot shared_ll runs the
# target's (gate_up on the low-latency GEMM, with shared_fold* folding the SwiGLU and
# down_proj's quant; following muLLM's draft MoE; not bitwise: summation order, so the
# draft's tokens may change, the target's verify stays exact);
# draft_stage0_first: with draft_stage0_table, the first stage's attention (gather, window
# store, core, wo_a, wo_b) is issued from the token ids ahead of the embedding, whose lookup,
# hc broadcast and the stage's mHC coefficients run on a side stream joined at the stage's
# attention post (bitwise: same kernels on the same inputs);
# wo_b_publish_split: at 1-8 rows wo_b on muLLM's cluster split-K FP8 projection whose
# epilogue publishes into the hop's mailbox (sm103/attention/wo_b_split.py), on hop A in
# place of the publishing low-latency GEMM and, with slot draft_hop, on the draft stages
# in place of the low-latency GEMM + the hop's publish kernel, a numerics change: each
# k-block's FP8 mma.sync product folded into FP32 with its scales in muLLM's split order;
# engram_publish: with the Engram prefetch, each Engram layer's WKV columns go from the
# Engram stream into every rank's mailbox as tagged words (muLLM's Engram publish) and
# the main stream collects the layer's rows at its gate, in place of the zero-padded
# rows' all-reduce at the first Engram layer; a later Engram layer's columns start at
# the layer 4 before it (muLLM's late-layer schedule), off layer 1's path (engram/exchange.py;
# bitwise: SGLang's whole WKV GEMM bit for bit);
# engram_tail: with engram_publish, at 1-8 rows of a text-only step an Engram layer's
# mailbox collect, SGLang's Triton gate and the attention boundary's combine + RMSNorm +
# MXFP8 quant in one launch, hop B's programmatic dependent that polls the mailbox before
# its PDL wait (engram/tail.py; bitwise: the Triton kernels' reduction orders, which build
# checks per width against SGLang's gate and combine);
# engram_wkv_ll: with the Engram prefetch, each Engram layer's WKV quarter runs on
# FlashInfer's low-latency MXFP8 GEMM (pinned split_k=1, cta_k=256 tactic) fed by the
# 8-CTA PDL row-tile quantizer into a persistent per-layer buffer (engram/prefetch.py;
# bitwise: SGLang's whole WKV GEMM bit for bit);
# moe_balanced: when every rank holds its MoE-TP slice of all routed experts (SGLang's
# --ep-num-redundant-experts 384, which the user passes, or SGLang's balanced expert
# storage), the route record deals
# each step's distinct experts, in id order, to the two expert-parallel groups in turn
# (muLLM's balanced groups), so each group runs half of them whatever the routing; a
# numerics change: the experts' partial sums meet at hop B in another grouping
# (without the slot the pair reads the rank's EP window of that storage, bitwise);
# attn_indexer_logits_q6: with attn_indexer, the full paged index logits of 5-7 rows a
# request on DeepGEMM's kernel with the request's rows in one Q block, so the index K
# streams once per step, not once per 4 rows (sm103/attention/paged_logits_q6.py; bitwise);
# gemm2_reg_pool: with gemm2_pipe, that GEMM2 (target and draft) capped at 96 registers per
# thread (muLLM's register pool), so a co-running kernel's CTA can land beside it (bitwise:
# the same code, fewer registers);
# target_lm_head_xload: with target_lm_head_mxfp8, the stream's build that brings the rows
# of x in as 16-byte loads all issued before their shared stores, so the first MMAs wait one
# L2 round trip for x, not several (bitwise: the same shared bytes, MMAs and order)
# attn_qnorm_defer (QNORM_DEFER): with attn_qkv_a, at 1-8
# rows in the target's layers without an indexer, where wqkv_a's tactic splits K 4 or 8
# (sm107/attention/qnorm_defer.py, ahead of attn_q_cluster / attn_q_norm_gemm), wqkv_a's
# epilogue writes MXFP8(q gamma) and the rows' sums of squares and wq_b's scales its rows
# by the inverse RMS: no norm launch; a numerics change (the RMS scale moves past the
# quantization; wqkv_a's output stays bitwise)
OPT_IN_SLOTS = (
    "hop_b_cap16",
    "lm_head_pinned_tactic",
    "draft_lm_head_mxfp8",
)
# Hardware covered only when listed in the same variable (sm148: the 148 SMs of a B300,
# the target spec's resident blocks)
OPT_IN_COVERAGE = ("sm148",)
SLOTS_ENV = "SGLANG_NVIDIA_MEGAKERNEL_SLOTS"


def _requested_slots() -> frozenset:
    """``SLOTS_ENV`` (comma-separated; for tests and bisecting: "" runs every step
    function's stock code), else every shipped slot."""
    raw = os.environ.get(SLOTS_ENV)
    if raw is None:
        return frozenset(SHIPPED_SLOTS)
    return frozenset(name.strip() for name in raw.split(",")) - {""}


SLOTS = _requested_slots()


def default_start() -> bool:
    """No ``SLOTS_ENV``: the default slots, each left off where it has nothing to serve
    (or, as wo_b_publish_split at TP4, where it measured slower)."""
    return os.environ.get(SLOTS_ENV) is None


def kv_layout() -> str:
    """SGLang's DeepSeek-V4 KV layout setting (``SGLANG_DSV4_KV_LAYOUT``), lower case."""
    from sglang.srt.environ import envs

    return envs.SGLANG_DSV4_KV_LAYOUT.get().lower()


def arch_takes(slot: str) -> bool:
    """Whether this GPU's kernel directory serves slot ``slot`` (``slot_arches``):
    declined elsewhere, logged once (a listed one has already failed the start in
    slot_reasons)."""
    if arch.directory() in slot_arches(slot):
        return True
    if slot not in _ARCH_DECLINED:
        import logging

        _ARCH_DECLINED.add(slot)
        logging.getLogger(__name__).info(
            "NVIDIA megakernel: slot %s declined: the %s kernel directory alone serves "
            "it, this GPU's kernel directory is %s",
            slot,
            _arch_only(slot),
            arch.directory(),
        )
    return False


def takes(slot: str) -> bool:
    """Whether requested slot ``slot`` runs on this GPU (``SLOTS`` and ``arch_takes``),
    for the slots no head count gates."""
    return slot in SLOTS and arch_takes(slot)


def requested_unbuilt_error(missing: list, reasons: str) -> str:
    """The start's refusal for requested slots that built at no width: one whose code is
    in the sm107 directory alone says so off Rubin (not a failed build); the rest keep
    the builds' ``reasons``."""
    off = [s for s in missing if not arch_takes(s)]
    failed = [s for s in missing if s not in off]
    why = [
        f"slot {s} is {_arch_only(s)}-only; this GPU is {arch.directory()} (a "
        f"listed slot must build: leave it out of {SLOTS_ENV} here)"
        for s in off
    ]
    if failed:
        why.append(f"requested slots {failed} built at no width ({reasons})")
    return "NVIDIA megakernel: " + "; ".join(why)


def default_takes(slot: str, local_heads: int | None) -> bool:
    """Whether slot ``slot`` of ``SLOTS`` runs on a layer with ``local_heads`` attention
    heads: never on a GPU it does not serve (slot_arches); listed, always; on a default
    start a TP8_DEFAULT_SLOTS or RUBIN_ATTN_TP8_SLOTS slot at attention TP8 only,
    engram_tail only with engram_split_wkv (the publish it reads builds on Rubin only on
    the split WKV quarters, which are not SGLang's GEMM bit for bit there), a
    SM107_DEFAULT_OFF_SLOTS slot not on Rubin, and attn_core_lean only on SGLang's
    CORE_LEAN_KV_LAYOUT (it builds nothing a step could take on another layout)."""
    if slot not in SLOTS:
        return False
    if default_start() and not _default_start_takes(slot, local_heads):
        return False
    # last, so the decline is logged only where the start would otherwise take it
    return arch_takes(slot)


def _default_start_takes(slot: str, local_heads: int | None) -> bool:
    if (
        slot in TP8_DEFAULT_SLOTS | RUBIN_ATTN_TP8_SLOTS
        and local_heads != TP8_LOCAL_HEADS
    ):
        return False
    if slot == "engram_tail" and not (
        "engram_split_wkv" in SLOTS
        and _default_start_takes("engram_split_wkv", local_heads)
    ):
        return False
    if slot in SM107_DEFAULT_OFF_SLOTS and arch.directory() == "sm107":
        return False
    if slot == "attn_core_lean" and kv_layout() != CORE_LEAN_KV_LAYOUT:
        return False
    return True


def slots_here(local_heads: int | None) -> frozenset:
    """``SLOTS`` less those a default start leaves off at ``local_heads`` heads
    (``default_takes``)."""
    return frozenset(s for s in SLOTS if default_takes(s, local_heads))


def decode_heads(layers) -> int | None:
    """The local attention heads a default start keys slots on for ``layers`` (the
    target's decoder layers, or the draft's stages): the first layer's; None without
    one."""
    layers = list(layers)
    attn = getattr(layers[0], "self_attn", None) if layers else None
    return getattr(attn, "n_local_heads", None)


def target_layers(model) -> list:
    """The target's decoder layers this rank holds."""
    m = model.model
    return [m.layers[i] for i in range(m.start_layer, m.end_layer)]


def row_tile_layers(attention: dict, slots: frozenset) -> frozenset:
    """Slot hop_b_wide: the layers whose chain runs wqkv_a on the low-latency GEMM, for
    which hop B writes row-tile scales past 8 rows (none without the slot)."""
    if "hop_b_wide" not in slots:
        return frozenset()
    return frozenset(
        lid
        for lid, step in attention.items()
        if step.chain is not None and step.chain[0].qkv_a_ll
    )


def _engram_built(prefetch) -> str:
    """The summary's note on a built Engram prefetch."""
    whole = getattr(prefetch, "whole_reason", "")
    note = (
        f"built on all WKV columns ({whole}), checked bit for bit"
        if whole
        else ("built, checked bit for bit")
    )
    tail = getattr(prefetch, "tail", None)
    if tail is not None:
        return f"{note}; tail at layers {sorted(tail.layers)}"
    why = getattr(prefetch, "tail_reason", "")
    if why and "engram_tail" in SLOTS:
        return f"{note}; tail off ({why})"
    return note


def _engram_tail_note(prefetch) -> str:
    """The build failure's note on a requested Engram tail that is off."""
    if "engram_tail" not in SLOTS or getattr(prefetch, "tail", None) is not None:
        return ""
    why = getattr(prefetch, "tail_reason", "") or "no Engram prefetch"
    return f"; Engram tail: {why}"


def slot_reasons() -> list[str]:
    """Why the requested slots cannot be served ([] when they can)."""
    known = (*SHIPPED_SLOTS, *OPT_IN_SLOTS, *OPT_IN_COVERAGE)
    reasons = [
        f"{SLOTS_ENV}: unknown slot {name!r} (known: {', '.join(known)})"
        for name in sorted(SLOTS - set(known))
    ]
    # a listed slot must build: one whose code is in another kernel
    # directory alone fails the start (a default start declines it instead, in
    # arch_takes)
    here = arch.directory()
    reasons += [
        f"{SLOTS_ENV}: slot {slot} is {_arch_only(slot)}-only; this GPU is {here}"
        for slot in sorted(SLOTS & {*SHIPPED_SLOTS, *OPT_IN_SLOTS})
        if not default_start()
        if here not in slot_arches(slot)
    ]
    for slot, needs in (
        ("gate", "moe"),
        ("shared_ll", "moe"),
        ("shared_fold", "shared_ll"),
        ("shared_fold_quant", "shared_fold"),
        ("shared_fold_early_release", "shared_fold_quant"),
        ("shared_down_ll", "shared_fold_quant"),
        ("gate_wide", "gate"),
        ("gate_route", "gate"),
        ("gate_route_quant", "gate_route"),
        ("gate_route_early", "gate_route"),
        ("router_2stage_quant", "gate_route_early"),
        ("router_2stage_quant", "gate_route_quant"),
        ("hop_a_batch2", "hop_a"),
        ("attn_qkv_a", "attn"),
        ("attn_wo_b_wide", "attn"),
        ("attn_e", "attn"),
        ("attn_indexer", "attn"),
        ("attn_indexer_narrow", "attn_indexer"),
        ("attn_indexer_fused", "attn_indexer"),
        ("attn_qkv_a_bf16", "attn_qkv_a"),
        ("index_q_mxfp8_in", "attn"),
        ("hop_b", "hop_a"),
        ("early_trigger", "hop_a"),
        ("hop_b_start_trigger", "hop_b"),
        ("hop_a_start_trigger", "hop_a"),
        ("hop_b_wide", "hop_b"),
        ("hop_b_wide", "attn_qkv_a"),
        ("hop_b_cap16", "hop_b_wide"),
        ("hop_b_quad_trigger", "hop_b"),
        ("hop_mbar", "hop_a"),
        ("hop_final_collapse", "hop_b"),
        ("draft_lm_head", "markov"),
        ("target_lm_head_mxfp8", "target_lm_head"),
        ("draft_lm_head_bf16", "draft_lm_head"),
        ("draft_lm_head_mxfp8", "draft_lm_head"),
        ("markov_lowlat", "markov"),
        ("markov_tail", "markov"),
        ("markov_shard_logits", "markov"),
        ("draft_final_collapse", "draft_hop"),
        ("draft_stage0_table", "draft_swapab"),
        ("draft_stage0_first", "draft_stage0_table"),
        ("draft_shared_ll", "draft_moe"),
        ("draft_shared_ll", "shared_ll"),
        ("draft_moe_front", "draft_gate"),
        ("draft_moe_front", "gate_route_early"),
        ("draft_moe_front", "gate_route_quant"),
        ("kv_before_wait", "attn"),
        ("draft_moe", "draft"),
        ("draft_gate", "draft_moe"),
        ("draft_tail", "draft"),
        ("draft_post", "draft"),
        ("draft_seam", "draft_post"),
        ("draft_hop", "draft_post"),
        ("draft_attn", "draft"),
        ("draft_qfront", "draft_attn"),
        ("draft_wo_a", "draft_attn"),
        ("draft_swapab", "draft_attn"),
        ("draft_qkv_a", "draft_attn"),
        ("draft_embed", "draft"),
        ("draft_embed", "embed"),
        ("draft_prenorm", "draft"),
        ("draft_qkv_a_ll", "draft_qkv_a"),
        ("draft_wo_b_ll", "draft_wo_a"),
        ("hc_coeff_fused", "hc_prenorm"),
        ("swapab_h8", "attn"),
        ("wo_a_g1", "attn"),
        ("attn_q_norm_gemm", "attn"),
        ("attn_index_q_first", "attn_indexer"),
        ("attn_index_weights_bf16", "attn_indexer"),
        ("attn_cluster_merge", "attn"),
        ("attn_q_cluster", "attn"),
        ("attn_qnorm_defer", "attn_qkv_a"),
        ("attn_wo_a_fp8", "attn"),
        ("attn_compressor_priority", "attn"),
        ("attn_compressor_fast", "attn"),
        ("attn_core_lean", "attn"),
        ("attn_core_lean", "swapab_h8"),
        ("attn_core_lean", "wo_a_g1"),
        ("attn_core_lean_window_split", "attn_core_lean"),
        ("wo_b_publish_split", "hop_a"),
        ("engram_publish", "engram"),
        ("engram_tail", "engram"),
        ("engram_tail", "engram_publish"),
        ("engram_split_wkv", "engram"),
        ("engram_wkv_ll", "engram"),
        ("engram_gate_fuse", "engram_publish"),
        ("moe_balanced", "moe"),
        ("moe_persistent", "moe"),
        ("moe_seam", "moe_persistent"),
        ("moe_seam", "hop_b"),
        ("moe_front", "gate_route_early"),
        ("moe_front", "gate_route_quant"),
        ("attn_indexer_logits_q6", "attn_indexer"),
        ("gemm2_k128_3cta", "gemm2_pipe"),
        ("gemm2_reg_pool", "gemm2_pipe"),
        ("target_lm_head_xload", "target_lm_head_mxfp8"),
        ("target_lm_head_ll", "target_lm_head_mxfp8"),
    ):
        if slot in SLOTS and needs not in SLOTS:
            reasons.append(f"{SLOTS_ENV}: slot {slot!r} needs slot {needs!r}")
    if "lm_head_pinned_tactic" in SLOTS and not SLOTS & {
        "draft_lm_head",
        "target_lm_head",
    }:
        reasons.append(
            f"{SLOTS_ENV}: slot 'lm_head_pinned_tactic' needs slot 'draft_lm_head' "
            "or 'target_lm_head'"
        )
    return reasons


# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/runtime_context.py": (
        "get_parallel",
        '"tp_group"',
        '"attn_dp_size"',
    ),
    # kv_layout: the layout slot attn_core_lean reads
    "srt/environ.py": ("envs", "SGLANG_DSV4_KV_LAYOUT"),
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py": (
        "widths",
        "tokens_per_request",
        "deadline_s",
    ),
    "srt/models/deepseek_v4.py": (
        "DeepseekV4CudaDecoderLayer",
        "hc_pre_from_prev_sublayer",
        "model",
        "start_layer",
        "end_layer",
        "layers",
        # decode_heads: the local heads
        "self_attn",
        "n_local_heads",
    ),
}


class PackageContext(msgspec.Struct, frozen=True):
    """What every package's ``build(model, ctx, group)`` gets."""

    widths: tuple[int, ...]  # the covered steps' rows (requests x rows a request)
    tokens_per_request: int
    deadline_s: float  # each cross-GPU wait's deadline
    copies: dict  # (kind, name) -> tensor: weight copies the packages keep
    # SGLang's runtime state for this model (megakernels/binding.py), or None
    binding: Any = None


def model_disable_reasons(model) -> list[str]:
    """What the server arguments do not show: the layer loop the executor follows."""
    from sglang.srt.models.deepseek_v4 import DeepseekV4CudaDecoderLayer
    from sglang.srt.runtime_context import get_parallel

    m = model.model
    reasons = []
    if not m.hc_pre_from_prev_sublayer:
        reasons.append("needs the mHC pre-mix carried from the previous sublayer")
    if get_parallel().attn_dp_size > 1:
        reasons.append("attention DP: the covered step reads replicated token ids")
    other = [
        i
        for i in range(m.start_layer, m.end_layer)
        if not isinstance(m.layers[i], DeepseekV4CudaDecoderLayer)
    ]
    if other:
        reasons.append(f"layers {other}: not SGLang's CUDA decoder layer")
    return reasons


def built_slots(slots: dict, bound: dict, facts: Any) -> dict[str, bool]:
    """Each shipped slot: whether its build serves at least one width."""
    folds = [
        getattr(slot.shared, "fold", None)
        for slot in getattr(bound["moe"], "slots", {}).values()
        if slot.shared is not None
    ]
    folds = [fold for fold in folds if fold is not None]
    return {
        # slots shared_fold*: a shared expert's gate_up folds the SwiGLU (and the quant,
        # and releases down_proj early); a fold that steps aside leaves them unbuilt
        "shared_fold": bool(folds),
        "shared_fold_quant": any(fold.buffers is not None for fold in folds),
        "shared_fold_early_release": any(fold.early_release for fold in folds),
        "hop_a": any(s.hop_a for s in slots.values()),
        "moe": facts.routed,
        # the MoE build's own result: a layer's fast top-k may fail to build alone
        "gate": any(s.fast_gate for s in slots.values())
        and any(slot.gate for slot in getattr(bound["moe"], "slots", {}).values()),
        "attn": any(step.chain is not None for step in bound["attention"].values()),
        "embed": bound["embedding"] is not None,
        "shared_ll": any(
            slot.shared is not None
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        "shared_down_ll": any(
            slot.shared is not None and slot.shared.down_ll_weight is not None
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        "engram": bound["engram"].prefetch is not None,
        # slot engram_split_wkv: the prefetch took the column quarters within tolerance
        "engram_split_wkv": getattr(bound["engram"].prefetch, "split_wkv", False),
        # slot engram_publish: the prefetch built on the mailbox exchange
        "engram_publish": getattr(bound["engram"].prefetch, "exchange", None)
        is not None,
        # slot engram_tail: the one-launch tail built and checked on that exchange
        "engram_tail": getattr(bound["engram"].prefetch, "tail", None) is not None,
        # slot engram_wkv_ll: the prefetch's WKV quarters on the low-latency MXFP8 GEMM
        "engram_wkv_ll": bool(getattr(bound["engram"].prefetch, "wkv_ll", False)),
        # slot engram_gate_fuse: fused mailbox collect + Engram gate + mHC combine-norm-MXFP8
        "engram_gate_fuse": bool(
            getattr(bound["engram"].prefetch, "fused_gate", False)
        ),
        # slot moe_balanced: a layer's pair built to deal the step's experts
        "moe_balanced": any(
            getattr(slot.gemm, "deal_group", -1) >= 0
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        # slot gate_route: a layer's fast top-k built with the route record in one launch
        "gate_route": any(
            getattr(slot.gemm, "gate_route_kernel", None) is not None
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        # slot gate_route_quant: that launch's build that quantizes the routed input
        "gate_route_quant": any(
            getattr(slot.gemm, "gate_route_quant_kernel", None) is not None
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        # slot gate_route_early: a layer's router GEMM built to release the top-k early
        "gate_route_early": any(
            getattr(slot, "router", None) is not None
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        # slot router_2stage_quant: 2-stage PDL router+quant + 1-CTA clusterless route
        "router_2stage_quant": any(
            getattr(slot.gemm, "router_2stage_spec", None) is not None
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        # slot gemm2_k128_3cta: 256-thread 3-CTA/SM K=128 dynamic routed GEMM2
        "gemm2_k128_3cta": any(
            getattr(slot.gemm, "gemm2_k128", None) is not None
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        # slot moe_persistent: a layer's pair on the persistent GEMMs
        "moe_persistent": any(
            getattr(slot.gemm, "persistent", None) is not None
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        # slot moe_seam: a target layer's GEMM2 into the seam buffer
        "moe_seam": any(
            getattr(getattr(slot.gemm, "persistent", None), "gemm2_seam", None)
            is not None
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        # slot moe_front: a target layer's front built and checked bit for bit
        "moe_front": any(
            getattr(slot.gemm, "front_router", None) is not None
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        # slot gemm2_pipe: a layer's GEMM2 on the pipelined build
        "gemm2_pipe": any(
            getattr(slot.gemm, "gemm2_pipe", None) is not None
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        # slot gemm2_reg_pool: a layer's pipelined GEMM2 built under the register cap
        "gemm2_reg_pool": any(
            getattr(slot.gemm, "gemm2_registers", 0) > 0
            for slot in getattr(bound["moe"], "slots", {}).values()
        ),
        "target_lm_head": bound.get("logits") is not None,
        "target_lm_head_mxfp8": getattr(
            getattr(bound.get("logits"), "quant_method", None), "mxfp8", None
        )
        is not None,
        # slot target_lm_head_xload: that stream's build that loads x 16 bytes at a time
        "target_lm_head_xload": getattr(
            getattr(bound.get("logits"), "quant_method", None), "xload", False
        ),
        # slot target_lm_head_ll: the head built on the low-latency W8A8 GEMM
        "target_lm_head_ll": getattr(
            getattr(bound.get("logits"), "quant_method", None), "ll", False
        ),
    }


def attn_qkv_a_built(attention: dict, widths) -> bool:
    """Slot attn_qkv_a serves a width: a layer's chain runs wqkv_a on the low-latency
    GEMM, which takes 1-8 rows."""
    mxfp8_ll = arch.kernels("mxfp8_ll")

    return any(w <= mxfp8_ll.MAX_ROWS for w in widths) and any(
        step.chain is not None and step.chain[0].qkv_a_ll for step in attention.values()
    )


def _bind_seam(bound: dict, group) -> None:
    """Slot moe_seam: each target MoE layer's pair writes GEMM2 of the widths hop B
    serves into the armed seam buffer (sm107/moe/persistent_pair.py); the ranks must agree
    on the layers, else it raises on every rank."""
    boundary = bound["boundary"]
    hop = getattr(boundary, "hop_a", None)
    taken, error = [], ""
    if hop is not None and boundary.hop_b and boundary._seam is not None:
        try:
            for i, slot in getattr(bound["moe"], "slots", {}).items():
                enable = getattr(slot.gemm, "enable_seam", None)
                if enable is not None and enable(hop.hop_b_rows):
                    taken.append(i)
        except Exception as e:  # gathered, then raised on every rank
            error = f"{type(e).__name__}: {e}"
    import logging

    import torch

    gathered = [None] * group.world_size
    torch.distributed.all_gather_object(
        gathered, (error, sorted(taken)), group=group.cpu_group
    )
    failed = [f"rank {r}: {e}" for r, (e, _) in enumerate(gathered) if e]
    if failed or any(t != sorted(taken) for _, t in gathered):
        raise RuntimeError(
            "NVIDIA megakernel: slot moe_seam: "
            + ("; ".join(failed) or f"the ranks disagree on the layers: {gathered}")
        )
    slots = getattr(bound["moe"], "slots", {})
    localized = sum(
        bool(getattr(getattr(slots[i].gemm, "persistent", None), "localized", False))
        for i in taken
    )
    logging.getLogger(__name__).info(
        "NVIDIA megakernel: slot moe_seam: %d target MoE layers write GEMM2 of %s rows "
        "into the seam; the wide GEMM1 localized in %d",
        len(taken),
        sorted(hop.hop_b_rows) if hop is not None else [],
        localized,
    )


def build(model, ctx):
    """Each package's build (weights bound, buffers allocated, kernels compiled),
    the slot plan per width, and the executor; ``ctx`` is SGLang's BuildContext."""
    from sglang.srt.runtime_context import get_parallel

    from sgl_nvidia_mega.deepseek_v41 import plan as slot_plan
    from sgl_nvidia_mega.deepseek_v41.attention.chain import SWAPAB_MAX_ROWS
    from sgl_nvidia_mega.deepseek_v41.boundary import prenorm
    from sgl_nvidia_mega.deepseek_v41.runtime import bench, embedding
    from sgl_nvidia_mega.deepseek_v41.runtime.executor import (
        PACKAGES,
        MegakernelDecode,
        MegakernelDecodeAttnE,
    )

    CLUSTER_HEADS = arch.kernel_module("attention.swapab").CLUSTER_HEADS

    # benchmark-only switches: refused without simulated acceptance, before any build
    bench.setup()
    group = get_parallel().tp_group
    if not ctx.widths:
        raise RuntimeError(
            f"NVIDIA megakernel: {ctx.tokens_per_request} rows a request leave no "
            "covered width"
        )
    pctx = PackageContext(
        widths=ctx.widths,
        tokens_per_request=ctx.tokens_per_request,
        deadline_s=ctx.deadline_s,
        copies={},
        binding=getattr(ctx, "binding", None),
    )
    bound = {name: pkg.build(model, pctx, group) for name, pkg in PACKAGES.items()}
    bound["boundary"].row_tile_layers = row_tile_layers(bound["attention"], SLOTS)
    table, embed_reason = None, "not requested"
    if "embed" in SLOTS:
        table, embed_reason = embedding.replicate(
            model.model.embed_tokens, pctx.copies, group
        )
    bound["embedding"] = table
    engram = bound["engram"]
    # the boundary's hop A (its compiled widths) and the MoE step's GEMM pair, as built
    hop = getattr(bound["boundary"], "hop_a", None)
    if default_takes("moe_seam", decode_heads(target_layers(model))):
        _bind_seam(bound, group)
    facts = slot_plan.Facts(
        hop_a=hop is not None,
        hop_a_reason=getattr(bound["boundary"], "hop_a_reason", ""),
        routed=bool(getattr(bound["moe"], "slots", None)),
        embed=table is not None,
        engram_prefetch=engram.prefetch is not None,
        two_shot=getattr(bound["boundary"], "two_shot", None) is not None,
        fast_gate_wide="gate_wide" in SLOTS,
        prologue_fork="prologue_fork" in SLOTS,
    )
    slots = {
        w: msgspec.structs.replace(s, hop_a=s.hop_a and w in hop.rows)
        for w, s in slot_plan.plan(pctx.widths, facts).items()
    }
    heads = model.model.layers[model.model.start_layer].self_attn.n_local_heads
    built = {
        **built_slots(slots, bound, facts),
        "two_shot": any(s.two_shot for s in slots.values()),
        "hop_b": bound["boundary"].hop_b,
        "attn_qkv_a": attn_qkv_a_built(bound["attention"], pctx.widths),
        "attn_qkv_a_bf16": attn_qkv_a_built(bound["attention"], pctx.widths)
        and any(
            step.chain is not None and step.chain[0].qkv_a_bf16
            for step in bound["attention"].values()
        ),
        "hc_prenorm": bound["boundary"].prenorm,
        "hc_coeff_fused": bound["boundary"].prenorm and bool(prenorm.fused()),
        "early_trigger": "early_trigger" in SLOTS and facts.hop_a,
        "hop_a_start_trigger": facts.hop_a
        and default_takes("hop_a_start_trigger", heads),
        "hop_a_batch2": any(
            s.hop_a and w > slot_plan.HOP_A_BATCH1_ROWS for w, s in slots.items()
        ),
        "hop_b_start_trigger": "hop_b_start_trigger" in SLOTS
        and bound["boundary"].hop_b,
        # hop B past 8 rows, with a chain that reads its row-tile rows
        "hop_b_wide": bound["boundary"].hop_b
        and any(w > slot_plan.HOP_A_BATCH1_ROWS for w in hop.hop_b_rows)
        and bool(bound["boundary"].row_tile_layers),
        # hop B on hop A's widths only
        "hop_b_cap16": bound["boundary"].hop_b
        and all(w in hop.rows for w in hop.hop_b_rows),
        "hop_b_quad_trigger": bound["boundary"].hop_b
        and default_takes("hop_b_quad_trigger", heads),
        "hop_mbar": facts.hop_a,
        "hop_final_collapse": bound["boundary"].final_collapse,
        # step-head work that needs no build: on when requested
        "sched_ahead": "sched_ahead" in SLOTS,
        # swap-AB serves 1-24 rows on low-ratio layers: built when a covered width is
        "kv_before_wait": "kv_before_wait" in SLOTS
        and any(w <= SWAPAB_MAX_ROWS for w in pctx.widths)
        and any(a.swapab and a.low_ratio for a in bound["attention"].values()),
        "aux_mean_stats": "aux_mean_stats" in SLOTS,
        # built when the fast top-k serves a width past the default rows
        "gate_wide": any(
            s.fast_gate and w not in slot_plan.FAST_GATE_ROWS for w, s in slots.items()
        ),
        "req_pos_once": "req_pos_once" in SLOTS,
        "prologue_fork": "prologue_fork" in SLOTS,
        "attn_indexer": any(
            a.chain is not None and a.chain[0].indexer is not None
            for a in bound["attention"].values()
        ),
        "attn_indexer_narrow": any(
            a.chain is not None and a.chain[1].indexer is not None
            for a in bound["attention"].values()
        ),
        "attn_indexer_fused": any(
            a.chain is not None
            and a.chain[0].indexer is not None
            and a.chain[0].indexer.fused
            for a in bound["attention"].values()
        ),
        # attnE on swap-AB's ratio-1/2 layers at 16 local heads (attention TP4)
        "attn_e": any(a.attnE for a in bound["attention"].values()),
        # the in-cluster merge takes swap-AB on 8 local heads only (attention TP8)
        "attn_cluster_merge": any(
            getattr(a, "cluster_merge", False) and a.attn.n_local_heads in CLUSTER_HEADS
            for a in bound["attention"].values()
        ),
        # the norm inside wq_b's GEMM: a chain with the low-latency wq_b, 1-8 rows
        "attn_q_norm_gemm": any(w <= 8 for w in pctx.widths)
        and any(
            a.chain is not None and a.chain[1].q_norm_gemm
            for a in bound["attention"].values()
        ),
        "attn_wo_a_fp8": any(
            getattr(a, "wo_a_fp8_weight", None) is not None
            for a in bound["attention"].values()
        ),
        # muLLM's one-launch core: 8 local heads with the fused wo_a
        "attn_core_lean": any(a.core_lean for a in bound["attention"].values()),
        # muLLM's split-K wo_b + publish: hop A built with every target wo_b repacked
        "wo_b_publish_split": hop is not None and hop.wo_b_split,
        # the query's cluster launch: a chain with the low-latency wq_b, 1-8 rows
        "attn_q_cluster": any(w <= 8 for w in pctx.widths)
        and any(
            a.chain is not None and a.chain[1].q_cluster
            for a in bound["attention"].values()
        ),
        "attn_core_lean_window_split": (
            takes("attn_core_lean_window_split")
            and any(a.core_lean for a in bound["attention"].values())
        ),
        "attn_index_q_first": any(
            a.chain is not None
            and a.chain[0].indexer is not None
            and a.chain[0].index_q_first
            for a in bound["attention"].values()
        ),
        # QNORM_DEFER: a chain whose wqkv_a epilogue takes the q norm, 1-8 rows
        "attn_qnorm_defer": any(w <= 8 for w in pctx.widths)
        and any(
            a.chain is not None and a.chain[1].qnorm_defer
            for a in bound["attention"].values()
        ),
        # a compressor layer's chain runs its compressor on the high-priority stream
        "attn_compressor_priority": any(
            a.chain is not None and a.chain[0].compressor_stream is not None
            for a in bound["attention"].values()
        ),
        # a compressor layer's chain runs the low-latency compressor + fused index-K path
        "attn_compressor_fast": any(
            a.chain is not None and a.chain[0].compressor is not None
            for a in bound["attention"].values()
        ),
        # the plugin indexer runs the full paged logits on one Q block per request
        "attn_indexer_logits_q6": any(
            a.chain is not None
            and a.chain[0].indexer is not None
            and a.chain[0].indexer.logits_q6
            for a in bound["attention"].values()
        ),
        "attn_index_weights_bf16": any(
            a.chain is not None
            and a.chain[0].indexer is not None
            and a.chain[0].index_weights_bf16
            for a in bound["attention"].values()
        ),
        # the indexer wq_b on the chain's q_lora quant: indexer layers, 1-8 rows
        "index_q_mxfp8_in": any(w <= 8 for w in pctx.widths)
        and any(
            a.chain is not None and a.chain[0].index_q_mxfp8_in
            for a in bound["attention"].values()
        ),
    }
    # kv_before_wait only moves swap-AB's KV gather: with no low-ratio layer on
    # swap-AB (attention TP8 without slot swapab_h8) it has nothing to serve, which is
    # not a failed build; it is left off the active slots
    moot = (
        set()
        if any(a.swapab and a.low_ratio for a in bound["attention"].values())
        else {"kv_before_wait"}
    )
    # likewise attn_cluster_merge without 8 local heads (attention TP4)
    if not any(
        a.attn.n_local_heads in CLUSTER_HEADS for a in bound["attention"].values()
    ):
        moot.add("attn_cluster_merge")
    # a default start leaves off the default-on slots with nothing to serve here (for
    # example hc_coeff_fused where the prenorm cannot run, as in batch-invariant mode)
    declined = sorted(
        s for s in DEFAULT_ON_SLOTS if s in built and not built[s] and default_start()
    )
    moot.update(declined)
    # every package's build agrees across ranks, so this raises on every rank alike
    missing = sorted(name for name in (SLOTS & built.keys()) - moot if not built[name])
    if missing:
        raise RuntimeError(
            requested_unbuilt_error(
                missing,
                f"hop A: {facts.hop_a_reason or 'built'}; MoE: "
                f"{getattr(bound['moe'], 'reason', '') or 'built'}; shared_ll: "
                f"{getattr(bound['moe'], 'shared_reason', '') or 'built'}; early router: "
                f"{getattr(bound['moe'], 'router_reason', '') or 'built'}; moe_front: "
                f"{getattr(bound['moe'], 'front_reason', '') or 'built'}; embedding: "
                f"{embed_reason or 'built'}; Engram prefetch: {engram.reason or 'built'}"
                f"{_engram_tail_note(engram.prefetch)}",
            )
        )
    # the requested slots that serve: a slot built but not requested (hop_mbar,
    # hop_b_quad_trigger follow from hop A / hop B) does not run, so it is not listed
    active = sorted(name for name, on in built.items() if on and name in SLOTS)
    summary = (
        f"slots {active or 'none (stock)'}; "
        + (f"default slots left off {declined}; " if declined else "")
        + f"hop A at {[w for w, x in slots.items() if x.hop_a]} rows, fast gate at "
        f"{[w for w, x in slots.items() if x.fast_gate]} rows, Engram prefetch at "
        f"{[w for w, x in slots.items() if x.engram_prefetch]} rows "
        f"({engram.reason or _engram_built(engram.prefetch)}); boundary: "
        f"{bound['boundary'].summary()}; weight copies "
        + str(
            {
                k: f"{v.numel() * v.element_size() / 2**20:.1f} MiB"
                for k, v in pctx.copies.items()
            }
        )
        + bench.fixed_summary()
    )
    # slot attn_e keeps its shadow beside SGLang's KV pool (MegakernelDecodeAttnE)
    cls = MegakernelDecodeAttnE if built["attn_e"] else MegakernelDecode
    return cls(
        model, slots, bound, widths=pctx.widths, summary=summary, binding=ctx.binding
    )
