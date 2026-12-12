# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MiniMax-M3.1-Flash megakernel: the target's spec (``spec``), its per-width slot
plan (``plan``) and covered verify steps (``runtime``) of one to sixteen requests, the
DSpark draft's spec (``draft``), step (``draft_step``) and proposal (``sampler``), and
the kernels: MegaAttention, the token-parallel MoE, the draft backbone and the draft's
Markov chain, for SM103 (``sm103``) and SM107 (``sm107``, a copy changed for Rubin), one
directory picked by ``kernels`` from the GPU.

At one request (8 rows) slot ``mega`` runs every MoE layer on MegaAttention and the
token-parallel MoE (operands from ``weights``). At 2-16 requests (16-128 rows) the
step runs SGLang's own modules in SGLang's order (``attention``, ``boundary``,
``logits``) with the MoE slots (``moe``): ``moe_lowbatch``, the routed experts on
three low-batch CuTe DSL launches, at 2-4 requests, and the bitwise ``moe_nofill`` and
``moe_swap`` at 5-16. The
draft's slot ``markov`` offers SGLang's folded proposal the draft sampler at 1-16
requests.

That is TP4 on one node. At TP8 (one node or two) the spec serves the same verify
steps on the stock executor with the MoE slots alone, ``moe_lowbatch`` at one
request's 8 rows too: slot ``mega``,
the draft backbone and slot ``markov`` are built for four ranks (``TP``), so they are
off there and SGLang's draft forward and proposal run (``runtime.SLOT_TP_SIZES``)."""

# Fixed by the kernels; per TP4 rank unless noted
TP = 4  # the ranks slot mega, the draft backbone and slot markov are built for
# The TP sizes the spec admits: TP's, and TP8, where the stock executor runs SGLang's
# modules and the rank-local MoE slots (no kernel of theirs reads another rank)
TP_SIZES = (TP, 8)
ROWS = 8  # one request's eight verify rows
MAX_REQUESTS = 16  # the covered verify steps: 1-16 requests
MAX_ROWS = MAX_REQUESTS * ROWS  # 128 rows
DRAFT_ROWS = 7  # one request's draft block: the bonus token and six mask tokens
DRAFT_LAYERS = 5
PAGE = 128
MAX_CONTEXT = 8192 * PAGE  # the attention's page tables: 1M tokens

# The text config fields the target kernels are built for
HF_CONFIG = dict(
    hidden_size=6144,
    head_dim=128,
    num_attention_heads=64,
    num_key_value_heads=4,
    rotary_dim=64,
    num_local_experts=128,
    num_experts_per_tok=4,
    intermediate_size=3072,
    n_shared_experts=1,
    scoring_func="sigmoid",
    hidden_act="swigluoai",
    swiglu_alpha=1.702,
    swiglu_limit=7.0,
    use_gemma_norm=True,
    qk_norm_type="per_head",
)
# sparse_attention_config, as SGLang's MSA-v1 backend reads it
SPARSE_CONFIG = dict(
    sparse_index_dim=128,
    sparse_num_index_heads=4,
    sparse_topk_blocks=16,
    sparse_block_size=128,
    sparse_local_block=1,
    sparse_init_block=0,
    sparse_score_type="max",
)
# sparse_attention_config switches the kernels do not implement
SPARSE_OFF = (
    "sparse_enable_kv_share",
    "sparse_enable_vo_rope",
    "sparse_kvshare_value_drop_rope_dim",
    "sparse_indexer_lookahead_num_layers",
)
# The draft config fields the draft backbone is built for (SGLang derives the draft's
# config from the checkpoint's dspark fields)
DRAFT_HF_CONFIG = dict(
    hidden_size=6144,
    head_dim=128,
    num_attention_heads=64,
    num_key_value_heads=4,
    rotary_dim=64,
    num_hidden_layers=DRAFT_LAYERS,
    dense_intermediate_size=12288,
    hidden_act="swigluoai",
    swiglu_alpha=1.702,
    swiglu_limit=7.0,
    use_gemma_norm=True,
    qk_norm_type="per_head",
    sliding_window=4096,
)
