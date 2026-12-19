# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""What the server runs (``SetupFacts``) and which slots serve a covered step of
each width (``plan``), both fixed at build.

Rows are target-verify rows: the requests in the step times the DFLASH draft
block, so 112 requests with 8 draft tokens reach 896.
"""

from __future__ import annotations

from typing import Callable, Mapping, Optional

import msgspec

# The widest covered step: 112 requests x 8 draft tokens.
MAX_ROWS = 896

# The PD roles; "null" is a server that is not disaggregated (SGLang's name)
ROLES = ("null", "prefill", "decode")


class SetupFacts(msgspec.Struct, frozen=True):
    """The resolved settings the slots decide on: the same on every rank, and the
    same at argument resolution and at build."""

    role: str  # "null", "prefill" or "decode"
    tp: int
    ep: int
    pp: int
    # attention data-parallel groups inside the TP group (1: attention is tensor parallel)
    attn_dp: int
    nnodes: int
    kv_cache_dtype: str
    page_size: int
    attention_backend: Optional[str]
    draft_attention_backend: Optional[str]
    draft_tokens: int
    max_running_requests: Optional[int]
    decode_graph_backend: str
    # the largest batch size a decode CUDA graph is captured for (None: not known)
    decode_graph_max_bs: Optional[int]
    # the batch sizes the decode CUDA graphs capture, ascending (empty: not known)
    decode_graph_bs: tuple[int, ...]
    hierarchical_cache: bool
    # SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION: per-token NVFP4 activation scales
    per_token_activation: bool
    unified_memory: bool = False
    # SGLANG_USE_HND_KVCACHE: KV pages laid out [heads][slots]
    hnd_kv_cache: bool = False
    # --enable-layernorm-sp: prefill passes run the sequence-parallel layer boundaries
    layernorm_sp: bool = False
    # --enable-megamoe-for-layernorm-sp: those prefill passes run DeepGEMM's MegaMoE
    megamoe: bool = False
    # SGLANG_OPT_DFLASH_SPARSE_VERIFY: SGLang's own sparse verify tail (vocab-parallel top-k merge and accept)
    sparse_verify: bool = False
    # not --disable-custom-all-reduce: the TP group runs SGLang's custom all-reduce (CustomAllReduceV2)
    custom_all_reduce: bool = True

    @property
    def runs_target_verify(self) -> bool:
        """A PD prefill server runs no target-verify step."""
        return self.role != "prefill"

    @property
    def runs_prefill(self) -> bool:
        """A PD decode server runs no prefill pass of its own."""
        return self.role != "decode"

    @property
    def verify_widths(self) -> Optional[tuple[int, ...]]:
        """The target-verify widths the decode CUDA graphs capture: those of the listed
        batch sizes, else every width up to the largest (None: not known)."""
        sizes = self.decode_graph_bs or (
            tuple(range(1, self.decode_graph_max_bs + 1))
            if self.decode_graph_max_bs
            else ()
        )
        if not sizes:
            return None
        return tuple(bs * self.draft_tokens for bs in sizes)

    @property
    def verify_width_count(self) -> Optional[int]:
        """How many target-verify widths the decode CUDA graphs capture (None: not known)."""
        widths = self.verify_widths
        return None if widths is None else len(widths)

    @property
    def max_verify_rows(self) -> Optional[int]:
        """The widest target-verify step a decode CUDA graph captures."""
        if self.decode_graph_max_bs is None:
            return None
        return self.decode_graph_max_bs * self.draft_tokens


def setup_facts(
    cfg,
    per_token_activation: bool,
    hnd_kv_cache: bool = False,
    sparse_verify: bool = False,
) -> SetupFacts:
    """``cfg`` is a view of the resolved server arguments: SGLang's resolving view at
    argument resolution, or ``resolved_view(get_server_args())`` in a model process."""
    graph = cfg.cuda_graph_config.decode
    listed = sorted({int(bs) for bs in (graph.bs or ()) if bs})
    sizes = listed or ([graph.max_bs] if graph.max_bs else [])
    return SetupFacts(
        role=cfg.disaggregation_mode or "null",
        tp=int(cfg.tp_size),
        ep=int(cfg.ep_size or 1),
        pp=int(cfg.pp_size or 1),
        attn_dp=int(cfg.attn_dp_size or 1),
        nnodes=int(cfg.nnodes),
        kv_cache_dtype=str(cfg.kv_cache_dtype),
        page_size=int(cfg.page_size or 1),
        attention_backend=cfg.attention_backend,
        draft_attention_backend=cfg.speculative_draft_attention_backend,
        draft_tokens=int(cfg.speculative_num_draft_tokens or 1),
        max_running_requests=cfg.max_running_requests,
        decode_graph_backend=str(graph.backend),
        decode_graph_max_bs=max(sizes) if sizes else None,
        decode_graph_bs=tuple(listed),
        hierarchical_cache=bool(cfg.enable_hierarchical_cache),
        per_token_activation=bool(per_token_activation),
        unified_memory=bool(cfg.enable_unified_memory),
        hnd_kv_cache=bool(hnd_kv_cache),
        layernorm_sp=bool(cfg.enable_layernorm_sp),
        megamoe=bool(cfg.enable_layernorm_sp and cfg.enable_megamoe_for_layernorm_sp),
        sparse_verify=bool(sparse_verify),
        custom_all_reduce=not cfg.disable_custom_all_reduce,
    )


# Where a slot runs (design §2a): inside the covered target-verify step (the build
# plans it per width), or in the draft / round (decided once per setup)
IN_STEP, IN_ROUND = "step", "round"


def _no_rows(facts: SetupFacts, rows: int) -> bool:
    return False


class SlotRule(msgspec.Struct, frozen=True):
    """What a slot is built for. ``setup`` is the reason it cannot serve this server
    ("" when it can); ``rows`` whether it serves a covered step of that width (a
    round slot runs in no target-verify step)."""

    setup: Callable[[SetupFacts], str]
    rows: Callable[[SetupFacts, int], bool] = _no_rows
    where: str = IN_STEP


class Slots(msgspec.Struct, frozen=True):
    """The slots that serve a covered step of one width; empty: the step is SGLang's."""

    on: frozenset = frozenset()

    def __contains__(self, slot: str) -> bool:
        return slot in self.on


def plan(
    widths: tuple[int, ...],
    facts: SetupFacts,
    slots: frozenset,
    rules: Mapping[str, SlotRule],
) -> dict[int, Slots]:
    """Each built width's slots: those of ``slots`` whose rule takes that width."""
    out = {}
    for w in widths:
        if not 1 <= w <= MAX_ROWS:
            raise ValueError(f"{w} rows are outside the covered widths 1-{MAX_ROWS}")
        out[w] = Slots(on=frozenset(s for s in slots if rules[s].rows(facts, w)))
    return out
