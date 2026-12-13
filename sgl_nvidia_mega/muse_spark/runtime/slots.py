# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The shipped slots' rules: what each is built for, read from the setup's facts (never a list of tested setups).

* ``verify_mk`` (in the target-verify step): TensorRT-LLM's decode megakernel on layers 1-60 of the one-request
  verify step (``sm103/verify_mk``). The build lays it out for the TP group (TEP8 or TEP16).
* ``draft_candidates`` (in the draft): the candidate gather, global top-k and transform of the DFlash2 draft in one
  kernel (``components/draft_candidates``).
* ``draft_boundary`` (in the draft): each draft sublayer's all-reduce, block convolution and residual RMSNorm in one
  kernel, with the GEMV projections (``components/draft_boundary``).

The TP16 group (decided once per setup, like the draft slots):

* ``draft2``: the 16-rank draft boundary (all-reduce, convolution, RMSNorm) on the workspace of SGLang's 16-rank
  two-shot push all-reduce, and the candidate path's shard top-16 (``sm103/msfp/draft2``).
* ``host2``: the FA4 draft's metadata prep of the DFlash decode round, captured once per replay key (``sm103/msfp/host2w``).
* ``mintail3``: the vocab-parallel small-M verify tail and sparse rejection sampler (``sm103/msfp/vtails``).
* ``selector_proj_overlap``: the selector's hidden projection on a side stream (``sm103/selector_proj_overlap``).

The TP4 / TP8 group (decided once per setup as well):

* ``input_norm``: the embedding norm and the first layer's input norm of a decode / verify forward in three kernels
  instead of ten (``components/input_norm``).
* ``prefill_qkn``: the prefill QK norm of the gated attention on the plugin's kernel (``components/prefill_qkn``).
* ``ctx_proj_prefill_shard``: on a sequence-parallel prefill pass, the draft's context projection on each rank's rows
  before the exit gather (``components/ctx_proj_prefill``).
* ``ctx_proj_overlap``: the draft's context projection of the verify hidden states on a side stream; a one-request
  verify block (``draft_tokens`` rows) is projected in column slices, one per TP rank, gathered on the side stream
  (``components/ctx_proj_overlap``).
* ``full_attn_wide``: the full-attention layers of a verify step of 9 to 256 requests on the plugin's persistent
  kernel (``components/verify_attn``).

The PD decode group (decided once per setup as well; ``rows`` below is the widest target-verify step a decode CUDA
graph captures, ``SetupFacts.max_verify_rows``):

* ``rwp``: replica-window placement of the multi-request verify steps' experts over the two-window ring
  (``sm103/verify_mk/rwp``); the window stacks come from verify_mk's build or from skew2.
* ``skew2``: the two-window stacks without verify_mk, RWP's fused placement + routing metadata, the tile pin
  (``sm103/msfp/skew2``).
* ``m9``: the router GEMM, routing and routing-metadata path of the verify steps (``sm103/msfp/m9``); ``fxt1``: its wide-row
  router GEMM tactic (``sm103/msfp/fxt1``); ``pt19``: the expert weights' L2 prefetch (``sm103/msfp/pt19``).
* ``dmoe6`` / ``dmoe8``: the RWP expert call of 2-4 / 2-16 requests on the window stacks, layers 1-60 / 0 and 61
  (``sm103/msfp/dmoe6``, ``sm103/msfp/dmoe8``); ``mka``: the two-request decoder layer around dmoe6 (``sm103/msfp/mka``); ``mkb``: the
  MoE weights' L2 prefetch of 3-8 requests (``sm103/msfp/mkb``).
* ``hop3s1``, ``hop2aro``: the wide verify steps' attention boundary (all-gather + norm, the o-proj all-reduce +
  norm) (``sm103/msfp/hop3s1``, ``sm103/msfp/hop2aro``).
* ``m11``: the BF16 GEMM tactics of 3-8 requests (``sm103/msfp/m11``); ``dswa``: the sliding-window verify attention of
  2-8 requests with fawx's gated merge on the full layers (``sm103/msfp/m11/dswa_plugin``).
* ``draft3`` / ``draft6``: the draft's GEMM tactics and convolution / the draft layers' fused norms
  (``sm103/msfp/draft3``, ``sm103/msfp/draft6``); ``dtail1``: the verify tail of the decode round (``sm103/msfp/dtail1``).

The last group (decided once per setup as well):

* ``swa_t``: the sliding-window layers' attention of a verify step on one thread-block cluster per request (and KV-head
  pair), with the QK-norm call's work as its prologue (``components/verify_attn``, ``components/ops/swa_t``).
* ``draft5``: the FA4 draft layer's whole attention (KV store, attention, combine) in one kernel
  (``sm103/msfp/draft5``).
* ``draft_kv_append``: the committed tokens' draft K/V rows of every draft layer written in one kernel
  (``components/draft_kv_append``).
* ``minlat``: SGLang's fused MoE finalize + push all-reduce and the pre-expert GEMM + all-gather, which SGLang gates to
  TP4 / TP8, at TP16 (``sm103/msfp/minlat``).
* ``mintail4``: the target LM head of a captured verify step of up to 16 rows on a split-K GEMM (``sm103/msfp/mintail4``).

Where a slot runs is decided from what its kernels serve (the TP group, the cache layout, the row counts of its
tables) and, where a slot serves a setup but does not pay off there, from a cost rule (FULL_ATTN_WIDE_MIN_REQS,
DRAFT_CANDIDATES_MAX_ROWS, DRAFT5_MIN_REQS).

Each component still checks every call against what it reads at run time (row counts, the custom all-reduce, the
layers' shapes) and hands that call back to SGLang's code when it does not fit.
"""

from __future__ import annotations

from typing import Optional

from sgl_nvidia_mega.muse_spark.plan import IN_ROUND, IN_STEP, SetupFacts, SlotRule

# ---- verify_mk ----

# The TEP groups the kernel is built for (sm103/trtllm_ab93b78/megakernel/geometry.RANKS_BUILT)
VERIFY_MK_RANKS = (8, 16)
# What it reads: SGLang's FP8 KV pages of 128 tokens (verify_mk/kv.py) and the verify step of 8 rows
VERIFY_MK_KV = ("fp8_e4m3", 128)
VERIFY_MK_ROWS = 8

# verify_mk replicates the expert windows of its ring on every rank (about 101 GiB a rank on TEP8) and serves only
# one-request verify steps; a server that batches more requests pays that memory out of its KV cache for the steps of
# one request alone. The largest decode CUDA graph batch size for which the replicas are taken; None: no bound.
# This is the one place the cost rule lives (design §7 risk 1); for now every batch size takes it, as the recipes do.
VERIFY_MK_MAX_DECODE_BS: Optional[int] = None


def _verify_mk_setup(f: SetupFacts) -> str:
    if not f.runs_target_verify:
        return "a PD prefill server runs no target-verify step"
    if f.tp not in VERIFY_MK_RANKS:
        return (
            f"TP{f.tp} (the kernel is built for TEP groups of {list(VERIFY_MK_RANKS)})"
        )
    if f.ep != f.tp or f.pp != 1 or f.attn_dp != 1:
        return (
            f"TP{f.tp} EP{f.ep} PP{f.pp} attention DP{f.attn_dp} (the kernel runs TP = EP, "
            "no PP, no attention DP)"
        )
    if (f.kv_cache_dtype, f.page_size) != VERIFY_MK_KV:
        return (
            f"KV cache {f.kv_cache_dtype} with pages of {f.page_size} (the kernel reads "
            f"{VERIFY_MK_KV[0]} pages of {VERIFY_MK_KV[1]})"
        )
    if f.draft_tokens != VERIFY_MK_ROWS:
        return (
            f"{f.draft_tokens} draft tokens (the kernel verifies {VERIFY_MK_ROWS} rows)"
        )
    if f.attention_backend not in (None, "trtllm_mha"):
        return f"attention backend {f.attention_backend} (the kernel reads trtllm_mha's verify metadata)"
    if f.unified_memory:
        return "unified memory (its pool interleaves the layers in each token row)"
    if f.hnd_kv_cache:
        return "HND KV pages (SGLANG_USE_HND_KVCACHE)"
    if (
        VERIFY_MK_MAX_DECODE_BS is not None
        and f.decode_graph_max_bs is not None
        and f.decode_graph_max_bs > VERIFY_MK_MAX_DECODE_BS
    ):
        return (
            f"decode graphs of up to {f.decode_graph_max_bs} requests: the expert replicas serve only one-request "
            f"steps and are taken up to {VERIFY_MK_MAX_DECODE_BS}"
        )
    return ""


def _verify_mk_rows(f: SetupFacts, rows: int) -> bool:
    return rows == VERIFY_MK_ROWS


# ---- the draft slots ----

# The candidate kernel's TP sizes (the sm103 kernel also serves 16: components/draft_candidates._TP_SIZES)
DRAFT_CANDIDATES_TP = (2, 4, 8, 16)
# The boundary kernel's push all-reduce groups (components/draft_boundary._model_eligible)
DRAFT_BOUNDARY_TP = (2, 4, 8)


def _draft_setup(tp_sizes, max_rows=None):
    def setup(f: SetupFacts) -> str:
        if not f.runs_target_verify:
            return "a PD prefill server proposes no draft block"
        if f.tp not in tp_sizes:
            return f"TP{f.tp} (the kernel serves tensor-parallel groups of {list(tp_sizes)})"
        if max_rows is not None:
            return _rows(f, None, max_rows, "where it pays off")
        return ""

    return setup


# ---- the TP16 group ----

# draft2's boundary serves the 16-rank group (sm103/msfp/draft2: d2bnd's 16 peers)
WORLD16 = (16,)
# mintail3 merges each rank's 64 candidates in one 2048-wide pass over a power-of-two group (vtails/tail.py: VerifyTail._unserved)
MINTAIL3_MAX_TP = 2048 // 64


def _decode_round(what: str, tp_sizes=None):
    """A slot of the DFlash decode round (it runs where target verify runs), for some TP sizes (None: any)."""

    def setup(f: SetupFacts) -> str:
        if not f.runs_target_verify:
            return f"a PD prefill server runs no {what}"
        if tp_sizes is not None and f.tp not in tp_sizes:
            return f"TP{f.tp} (the kernel serves tensor-parallel groups of {list(tp_sizes)})"
        return ""

    return setup


def _draft2_setup(f: SetupFacts) -> str:
    why = _decode_round("draft block", WORLD16)(f)
    if why:
        return why
    if not f.custom_all_reduce:
        return "--disable-custom-all-reduce (the boundary runs on the workspace of SGLang's custom all-reduce)"
    return ""


def _mintail3_setup(f: SetupFacts) -> str:
    if not f.runs_target_verify:
        return "a PD prefill server runs no verify tail"
    if f.tp & (f.tp - 1) or f.tp > MINTAIL3_MAX_TP:
        return f"TP{f.tp} (the merge takes power-of-two groups of at most {MINTAIL3_MAX_TP} ranks)"
    if not _decode_slot(_dtail1_tail)(f) and _push_all_gather(f):
        # where dtail1's large-M tail serves the setup, the verify tail is dtail1's; a TP group its gather is not
        # built for keeps SGLang's stock tail
        return (
            f"TP{f.tp} (the verify tail here is dtail1's, and its gather is only built for tensor-parallel groups of "
            f"{list(PUSH_ALL_GATHER_TP)}: SGLang's stock tail runs)"
        )
    return ""


# ---- the TP4 / TP8 group ----

# The attention backends whose calls the attention slots read (None: the backend SGLang picks on GB300, trtllm_mha)
TRTLLM_MHA = (None, "trtllm_mha")
# full_attn_wide pays off from these request counts up (components/ops/full_attn_wide.BREAK_EVEN_REQUESTS: 10 at 4
# KV heads per rank, 9 at 2); a server whose verify steps never hold that many requests never runs it
FULL_ATTN_WIDE_MIN_REQS = 9
# draft_candidates pays off up to verify steps of 64 rows (cost rule: the kernel time it saves shrinks with the rows);
# wider servers run SGLang's candidates.
DRAFT_CANDIDATES_MAX_ROWS = 64
FULL_ATTN_WIDE = "full_attn_wide"
# Muse Spark's full-attention KV heads (num_key_value_heads of the full layers): KV heads per rank = this / TP
KV_HEADS = 16
# KV heads per rank -> the smallest request count of the slot's fawxm variant (sm103/msfp/overlays + sm103/msfp/fawxm: the same
# kernel with merge v2 / v3 and PDL launches at 2-4 requests, served from 2 requests at 2 KV heads per rank); the
# component kernel serves the other KV-head counts
FAWXM_MIN_REQS = {2: 2}


def fawx_serves(f: SetupFacts) -> bool:
    """Whether the full_attn_wide slot runs as the fawxm overlay on this setup (by its KV heads per rank)."""
    return f.tp > 0 and KV_HEADS % f.tp == 0 and KV_HEADS // f.tp in FAWXM_MIN_REQS


def _input_norm_setup(f: SetupFacts) -> str:
    if not f.runs_target_verify:
        return "a PD prefill server runs no decode or target-verify forward"
    return ""


def _prefill_qkn_setup(f: SetupFacts) -> str:
    if not f.runs_prefill:
        return "a PD decode server runs no prefill pass"
    if f.attention_backend not in TRTLLM_MHA:
        return f"attention backend {f.attention_backend} (the kernel feeds trtllm_mha's prefill call)"
    return ""


def _ctx_proj_prefill_setup(f: SetupFacts) -> str:
    if not f.runs_prefill:
        return "a PD decode server runs no prefill pass"
    if not f.layernorm_sp:
        return "no --enable-layernorm-sp (the projection moves ahead of the sequence-parallel exit gather)"
    if f.tp < 2:
        return f"TP{f.tp} (the rows are split over the TP group)"
    return ""


def _ctx_proj_overlap_setup(f: SetupFacts) -> str:
    if not f.runs_target_verify:
        return "a PD prefill server runs no target-verify step"
    return ""


def _full_attn_wide_setup(f: SetupFacts) -> str:
    if not f.runs_target_verify:
        return "a PD prefill server runs no target-verify step"
    if f.attention_backend not in TRTLLM_MHA:
        return f"attention backend {f.attention_backend} (the kernel reads trtllm_mha's verify metadata)"
    lo = FAWXM_MIN_REQS[KV_HEADS // f.tp] if fawx_serves(f) else FULL_ATTN_WIDE_MIN_REQS
    if f.decode_graph_max_bs is not None and f.decode_graph_max_bs < lo:
        return (
            f"decode graphs of up to {f.decode_graph_max_bs} requests (the kernel pays off from "
            f"{lo} requests)"
        )
    return ""


# ---- the PD decode group ----

# RWP, skew2, m9, dmoe6 / dmoe8 and pt19 lay the 256 experts out as 8 blocks of 32, one per rank of a TP8 = EP8 group
TEP8 = 8


def _tep8(f: SetupFacts) -> str:
    if f.tp != TEP8 or f.ep != TEP8 or f.pp != 1 or f.attn_dp != 1:
        return (
            f"TP{f.tp} EP{f.ep} PP{f.pp} attention DP{f.attn_dp} (built for TP8 = EP8: 256 experts in 8 "
            "blocks of 32)"
        )
    return ""


def _tp8(f: SetupFacts) -> str:
    if f.tp != TEP8 or f.attn_dp != 1:
        return f"TP{f.tp} attention DP{f.attn_dp} (its tables and leases are the TP8 per-rank shapes)"
    return ""


def _rows(f: SetupFacts, lo: Optional[int], hi: Optional[int], why: str) -> str:
    """The widest verify step must reach ``lo`` rows and stay within ``hi`` (None: no bound; unknown: no bound)."""
    rows = f.max_verify_rows
    if rows is None:
        return ""
    if lo is not None and rows < lo:
        return f"verify steps of at most {rows} rows (it serves from {lo}: {why})"
    if hi is not None and rows > hi:
        return f"verify steps of up to {rows} rows (it is taken up to {hi}: {why})"
    return ""


def _decode_slot(*checks):
    """A PD decode group slot: target verify, then each check (a function of the facts -> reason)."""

    def setup(f: SetupFacts) -> str:
        if not f.runs_target_verify:
            return "a PD prefill server runs no target-verify step"
        for check in checks:
            why = check(f)
            if why:
                return why
        return ""

    return setup


def _no_per_token(f: SetupFacts) -> str:
    if f.per_token_activation:
        return "per-token NVFP4 activation scales (the window call quantizes at one global input scale)"
    return ""


# RWP serves verify steps from 2 requests (verify_mk/rwp.ROWS)
RWP_MIN_ROWS = 16
# fxt1's router GEMM tactic table starts at 72 rows (sm103/msfp/fxt1: T 72-512)
FXT1_MIN_ROWS = 72
# hop3s1's all-gather + norm table starts at 96 rows (sm103/msfp/hop3s1 _TAB)
WIDE_MIN_ROWS = 96
# hop2aro's all-reduce + norm sets start at 40 rows (sm103/msfp/hop2aro: 40-64, 96-512)
HOP2ARO_MIN_ROWS = 40
# The row ranges of the PD decode group's tables (a server whose widest verify step leaves the range is not taken):
# dmoe6 / mka serve 2-4 requests (sm103/msfp/dmoe6 ROWS 16-32; mka at 16 rows)
DMOE6_ROWS = (16, 32)
# dmoe8's own BF16 window stacks of layers 0 and 61 serve 16-128 rows (sm103/msfp/dmoe8 arm ROWS)
DMOE8_ROWS = (16, 128)
# mkb / m11: tables of 3-8 requests (sm103/msfp/mkb M 17-64; sm103/msfp/m11 v2c 24-64)
SMALL_ROWS = (24, 64)
# dswa serves 2-8 requests (sm103/msfp/m11/dswa_plugin)
DSWA_ROWS = (16, 64)
# draft3's tactic table covers M <= 128 (sm103/msfp/draft3 tables.SHAPES, TP8 per-rank shapes); draft6 runs beside it
DRAFT3_ROWS = (16, 128)
# why a server is outside one of these ranges
TABLE = "its table"
# dtail1's vocab-parallel large-M verify tail needs more than 16384 vocab rows per rank: TP <= 8 of the 2^17 vocab
DTAIL1_TP = (2, 4, 8)
# dtail1 gathers through SGLang's push all-gather, which is built for these TP group sizes
# (sglang.kernels.ops.communication.push_all_gather.WORLD_SIZES)
PUSH_ALL_GATHER_TP = (4, 8, 16)


def _dtail1_tail(f: SetupFacts) -> str:
    """Whether dtail1's large-M verify tail serves this setup (before its gather)."""
    if f.tp not in DTAIL1_TP:
        return f"TP{f.tp} (the vocab-parallel tail serves tensor-parallel groups of {list(DTAIL1_TP)})"
    if f.sparse_verify:
        return "SGLANG_OPT_DFLASH_SPARSE_VERIFY (SGLang's own sparse verify tail serves it)"
    return ""


def _push_all_gather(f: SetupFacts) -> str:
    if f.tp not in PUSH_ALL_GATHER_TP:
        return (
            f"TP{f.tp} (the tail gathers through SGLang's push all-gather, built for tensor-parallel groups of "
            f"{list(PUSH_ALL_GATHER_TP)})"
        )
    return ""


def _trtllm_target(f: SetupFacts) -> str:
    if f.attention_backend not in TRTLLM_MHA:
        return f"attention backend {f.attention_backend} (it hooks trtllm_mha's verify call)"
    return ""


# ---- the last group ----


def kv_heads_per_rank(f: SetupFacts) -> Optional[int]:
    """Muse Spark's KV heads on each rank of the attention TP group (every layer has KV_HEADS); None: not a divisor."""
    attn_tp = f.tp // max(1, f.attn_dp)
    if attn_tp < 1 or KV_HEADS % attn_tp:
        return None
    return KV_HEADS // attn_tp


# SWA-T reads SGLang's FP8 KV pages of 128 tokens (components/ops/swa_t: PAGE) through trtllm_mha's verify metadata
SWA_T_KV = ("fp8_e4m3", 128)
# KV heads per rank -> the request window SWA-T serves (components/ops/swa_t.supported: 2 or 4 KV heads per rank; the
# window is where bench/bench_attn_slice.py measured it faster than stock: 12-32 requests at 2 heads, 6-48 at 4)
SWA_T_REQS = {2: (12, 32), 4: (6, 48)}


def _swa_t_setup(f: SetupFacts) -> str:
    if not f.runs_target_verify:
        return "a PD prefill server runs no target-verify step"
    if f.attention_backend not in TRTLLM_MHA:
        return f"attention backend {f.attention_backend} (the kernel reads trtllm_mha's verify metadata)"
    if (f.kv_cache_dtype, f.page_size) != SWA_T_KV:
        return (
            f"KV cache {f.kv_cache_dtype} with pages of {f.page_size} (the kernel reads {SWA_T_KV[0]} pages of "
            f"{SWA_T_KV[1]})"
        )
    hkv = kv_heads_per_rank(f)
    if hkv not in SWA_T_REQS:
        return f"{hkv} KV heads per rank (the kernel serves {sorted(SWA_T_REQS)})"
    lo = SWA_T_REQS[hkv][0]
    if f.decode_graph_max_bs is not None and f.decode_graph_max_bs < lo:
        return (
            f"decode graphs of up to {f.decode_graph_max_bs} requests (it serves from {lo} requests at {hkv} KV "
            "heads per rank)"
        )
    return ""


# The draft attention backend whose FlashAttention calls draft5 serves, and whose bf16 draft KV pool
# draft_kv_append writes (a trtllm_mha draft keeps its pool in the target's KV dtype: the fused write never applies)
FA4 = "fa4"
# The fa4 draft's attention by the requests of its verify steps (cost rule): draft5 runs the steps of 2 requests and
# more; the one-request steps run SGLang's FA4 draft attention.
DRAFT5_MIN_REQS = 2


def _fa4_draft(what: str, min_reqs: Optional[int] = None):
    def setup(f: SetupFacts) -> str:
        if not f.runs_target_verify:
            return f"a PD prefill server runs no {what}"
        if f.draft_attention_backend != FA4:
            return f"draft attention backend {f.draft_attention_backend} (it serves the {FA4} draft's {what})"
        if min_reqs is not None and f.draft_tokens:
            return _rows(
                f,
                min_reqs * f.draft_tokens,
                None,
                f"the steps of fewer than {min_reqs} requests run SGLang's draft attention",
            )
        return ""

    return setup


# minlat lifts SGLang's own TP4 / TP8 gate on these paths to the worlds below (sm103/msfp/minlat WORLDS)
MINLAT_TP = (16,)


def _minlat_setup(f: SetupFacts) -> str:
    if f.tp not in MINLAT_TP:
        return f"TP{f.tp} (SGLang runs these paths itself at TP4 / TP8; the plugin lifts them at {list(MINLAT_TP)})"
    if f.ep != f.tp or f.attn_dp != 1:
        return f"TP{f.tp} EP{f.ep} attention DP{f.attn_dp} (the finalize all-reduce runs TP = EP, no attention DP)"
    return ""


# Muse Spark's vocabulary; mintail4's split-K tactics (sm103/msfp/mintail4 SK32_TACTICS) were tuned on the LM-head shard of
# these vocab rows per rank (the 16-rank shard); its M bound (sm103/msfp/mintail4 MAX_M)
VOCAB = 1 << 17
MINTAIL4_SHARD_ROWS = (VOCAB // 16,)
MINTAIL4_MAX_ROWS = 16


def _mintail4_setup(f: SetupFacts) -> str:
    if not f.runs_target_verify:
        return "a PD prefill server runs no target-verify step"
    attn_tp = f.tp // max(1, f.attn_dp)
    if attn_tp < 1 or VOCAB % attn_tp or VOCAB // attn_tp not in MINTAIL4_SHARD_ROWS:
        return (
            f"TP{f.tp}: LM-head shards of {VOCAB // max(1, attn_tp)} rows (its tactics are tuned for "
            f"{list(MINTAIL4_SHARD_ROWS)})"
        )
    widths = f.verify_widths
    if widths is not None and min(widths) > MINTAIL4_MAX_ROWS:
        return (
            f"verify steps of {min(widths)}+ rows (it serves up to {MINTAIL4_MAX_ROWS})"
        )
    return ""


RULES = {
    "verify_mk": SlotRule(setup=_verify_mk_setup, rows=_verify_mk_rows, where=IN_STEP),
    "draft_candidates": SlotRule(
        setup=_draft_setup(DRAFT_CANDIDATES_TP, DRAFT_CANDIDATES_MAX_ROWS),
        where=IN_ROUND,
    ),
    "draft_boundary": SlotRule(setup=_draft_setup(DRAFT_BOUNDARY_TP), where=IN_ROUND),
    "draft2": SlotRule(setup=_draft2_setup, where=IN_ROUND),
    "host2": SlotRule(setup=_decode_round("decode round"), where=IN_ROUND),
    "mintail3": SlotRule(setup=_mintail3_setup, where=IN_ROUND),
    "selector_proj_overlap": SlotRule(
        setup=_decode_round("draft block"), where=IN_ROUND
    ),
    "input_norm": SlotRule(setup=_input_norm_setup, where=IN_ROUND),
    "prefill_qkn": SlotRule(setup=_prefill_qkn_setup, where=IN_ROUND),
    "ctx_proj_prefill_shard": SlotRule(setup=_ctx_proj_prefill_setup, where=IN_ROUND),
    "ctx_proj_overlap": SlotRule(setup=_ctx_proj_overlap_setup, where=IN_ROUND),
    "full_attn_wide": SlotRule(setup=_full_attn_wide_setup, where=IN_ROUND),
    # the PD decode group
    "rwp": SlotRule(
        setup=_decode_slot(
            _tep8,
            _no_per_token,
            lambda f: _rows(f, RWP_MIN_ROWS, None, "steps of 2+ requests"),
        ),
        where=IN_ROUND,
    ),
    "skew2": SlotRule(
        setup=_decode_slot(
            _tep8, lambda f: _rows(f, RWP_MIN_ROWS, None, "RWP's steps")
        ),
        where=IN_ROUND,
    ),
    "m9": SlotRule(
        setup=_decode_slot(
            _tep8, lambda f: _rows(f, RWP_MIN_ROWS, None, "steps of 2+ requests")
        ),
        where=IN_ROUND,
    ),
    "fxt1": SlotRule(
        setup=_decode_slot(
            _tp8, lambda f: _rows(f, FXT1_MIN_ROWS, None, "its tactic table")
        ),
        where=IN_ROUND,
    ),
    "pt19": SlotRule(
        setup=_decode_slot(
            _tep8, lambda f: _rows(f, RWP_MIN_ROWS, None, "steps of 2+ requests")
        ),
        where=IN_ROUND,
    ),
    "dmoe6": SlotRule(
        setup=_decode_slot(_tep8, lambda f: _rows(f, *DMOE6_ROWS, TABLE)),
        where=IN_ROUND,
    ),
    "mka": SlotRule(
        setup=_decode_slot(_tp8, lambda f: _rows(f, *DMOE6_ROWS, TABLE)),
        where=IN_ROUND,
    ),
    "dmoe8": SlotRule(
        setup=_decode_slot(_tep8, lambda f: _rows(f, *DMOE8_ROWS, TABLE)),
        where=IN_ROUND,
    ),
    "mkb": SlotRule(
        setup=_decode_slot(lambda f: _rows(f, *SMALL_ROWS, TABLE)),
        where=IN_ROUND,
    ),
    "m11": SlotRule(
        setup=_decode_slot(_tp8, lambda f: _rows(f, *SMALL_ROWS, TABLE)),
        where=IN_ROUND,
    ),
    "hop3s1": SlotRule(
        setup=_decode_slot(_tp8, lambda f: _rows(f, WIDE_MIN_ROWS, None, "its table")),
        where=IN_ROUND,
    ),
    "hop2aro": SlotRule(
        setup=_decode_slot(
            _tp8, lambda f: _rows(f, HOP2ARO_MIN_ROWS, None, "its row sets")
        ),
        where=IN_ROUND,
    ),
    "dswa": SlotRule(
        setup=_decode_slot(_trtllm_target, lambda f: _rows(f, *DSWA_ROWS, TABLE)),
        where=IN_ROUND,
    ),
    "draft3": SlotRule(
        setup=_decode_slot(_tp8, lambda f: _rows(f, *DRAFT3_ROWS, TABLE)),
        where=IN_ROUND,
    ),
    "draft6": SlotRule(
        setup=_decode_slot(_tp8, lambda f: _rows(f, *DRAFT3_ROWS, TABLE)),
        where=IN_ROUND,
    ),
    "dtail1": SlotRule(
        setup=_decode_slot(_dtail1_tail, _push_all_gather), where=IN_ROUND
    ),
    # the last group
    "swa_t": SlotRule(setup=_swa_t_setup, where=IN_ROUND),
    "draft5": SlotRule(
        setup=_fa4_draft("draft attention", DRAFT5_MIN_REQS), where=IN_ROUND
    ),
    "draft_kv_append": SlotRule(setup=_fa4_draft("draft KV append"), where=IN_ROUND),
    "minlat": SlotRule(setup=_minlat_setup, where=IN_ROUND),
    "mintail4": SlotRule(setup=_mintail4_setup, where=IN_ROUND),
}

# (slot, the slot it needs): skew2 builds RWP's windows and folds m9's routing metadata; fxt1 is m9's router tactic;
# pt19 prefetches the own experts skew2's count rule serves first; dmoe6 / dmoe8 run RWP's windows; mka runs
# around dmoe6's expert call; dswa arms the fawx overlay's gate (full_attn_wide's fawxm variant); draft6's norms
# follow draft3's tactic tables. What draft2 and dtail1 need from SGLang (the 16-rank two-shot all-reduce's workspace,
# the push all-gather) they read from SGLang's communicators: draft2's rule asks for SGLang's custom all-reduce, and
# each call is handed back to SGLang when the communicator does not serve it.
NEEDS: tuple[tuple[str, str], ...] = (
    ("skew2", "m9"),
    ("skew2", "rwp"),
    ("fxt1", "m9"),
    ("pt19", "skew2"),
    ("dmoe6", "rwp"),
    ("dmoe8", "rwp"),
    ("mka", "dmoe6"),
    ("dswa", FULL_ATTN_WIDE),
    ("draft6", "draft3"),
)
# (slot, any of these slots): RWP runs on the window stacks that verify_mk's build or skew2 lays out
NEEDS_ANY: tuple[tuple[str, tuple[str, ...]], ...] = (("rwp", ("verify_mk", "skew2")),)
# (slot, the slot that turns it off where both serve a server): verify_mk's stacks already hold RWP's windows (skew2
# would lay out a second copy); dtail1's verify tail replaces mintail3's
YIELDS: tuple[tuple[str, str], ...] = (
    ("skew2", "verify_mk"),
    ("mintail3", "dtail1"),
)

# Where each slot's hook lives (its HOOK_REFUSAL says whether it registered at plugin load)
_MSFP = "sgl_nvidia_mega.muse_spark.sm103.msfp."
MODULES = {
    "draft_candidates": "sgl_nvidia_mega.muse_spark.components.draft_candidates",
    "draft_boundary": "sgl_nvidia_mega.muse_spark.components.draft_boundary",
    "draft2": _MSFP + "draft2.draft2_plugin",
    "host2": _MSFP + "host2w.host2_plugin",
    "mintail3": _MSFP + "vtails.mintail3_plugin",
    "selector_proj_overlap": "sgl_nvidia_mega.muse_spark.sm103.selector_proj_overlap",
    "input_norm": "sgl_nvidia_mega.muse_spark.components.input_norm",
    "prefill_qkn": "sgl_nvidia_mega.muse_spark.components.prefill_qkn",
    "ctx_proj_prefill_shard": "sgl_nvidia_mega.muse_spark.components.ctx_proj_prefill",
    "ctx_proj_overlap": "sgl_nvidia_mega.muse_spark.components.ctx_proj_overlap",
    "full_attn_wide": "sgl_nvidia_mega.muse_spark.components.verify_attn",
    "rwp": "sgl_nvidia_mega.muse_spark.sm103.verify_mk.rwp",
    "skew2": _MSFP + "skew2.skew2_plugin",
    "m9": _MSFP + "m9.m9_plugin",
    "fxt1": _MSFP + "fxt1.fxt1_plugin",
    "pt19": _MSFP + "pt19.pt19_plugin",
    "dmoe6": _MSFP + "dmoe6.dmoe6_plugin",
    "mka": _MSFP + "mka.mka_plugin",
    "dmoe8": _MSFP + "dmoe8.dmoe8_plugin",
    "mkb": _MSFP + "mkb.mkb_plugin",
    "m11": _MSFP + "m11.m11_plugin",
    "hop3s1": _MSFP + "hop3s1.hop3s1_plugin",
    "hop2aro": _MSFP + "hop2aro.hop2aro_plugin",
    "dswa": _MSFP + "m11.dswa_plugin",
    "draft3": _MSFP + "draft3.draft3_plugin",
    "draft6": _MSFP + "draft6.draft6_plugin",
    "dtail1": _MSFP + "dtail1.dtail1_plugin",
    "swa_t": "sgl_nvidia_mega.muse_spark.components.verify_attn",
    "draft5": _MSFP + "draft5.draft5_plugin",
    "draft_kv_append": "sgl_nvidia_mega.muse_spark.components.draft_kv_append",
    "minlat": _MSFP + "minlat.minlat_plugin",
    "mintail4": _MSFP + "mintail4.mintail4_plugin",
}
