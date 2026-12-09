# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# verify_mk (sgl-nvidia-mega): a new file, not from TensorRT-LLM.
"""verify_mk tp16: the TEP group the megakernel build and its host plans are laid out for.

``MSO_MK_RANKS`` (environment, read once at import; default 8) is also the build's ``-DMSO_MK_RANKS``
(``library._build``): 8 (TEP8: 16 query heads, 2 KV heads, 32 experts a ring block) or 16 (TEP16: 8 query heads,
1 KV head, 16 experts a ring block). Every rank-derived shape of the host code follows it; at 8 every value is the
TEP8 code's.
"""

import os

RANKS = int(os.environ.get("MSO_MK_RANKS", "8"))
assert RANKS in (8, 16), f"MSO_MK_RANKS={RANKS}: 8 or 16"
HEAD_DIM = 64
Q_HEADS = 128 // RANKS  # query heads of a rank
KV_HEADS = 16 // RANKS  # KV heads of a rank
O_COLS = Q_HEADS * HEAD_DIM  # the rank's o_proj input width (= its residual K slice of 8192)
QKV_ROWS = (2 * Q_HEADS + 2 * KV_HEADS) * HEAD_DIM  # the rank's QKV projection rows
EXPERTS = 256
LOCAL_EXPERTS = EXPERTS // RANKS  # router rows / ring block experts of a rank
POOL_LOCAL = 4096 // RANKS  # the rank's pool rows
UNPOOL_LOCAL = 8192 // RANKS  # the rank's unpool rows
#: The library build's suffix (extension names): empty at 8, so the TEP8 builds keep their names.
BUILD_SUFFIX = "" if RANKS == 8 else f"_r{RANKS}"
#: verify_mk tp16: the experts stage's expert-parallel split of the RANKS-rank group, ``RANKS = EP x ETP``: EP ring
#: blocks of whole experts, each expert's intermediate split ETP ways. Only ETP = 1 (EP = RANKS) is built: an eTP split
#: needs the FC tile geometry and byte cut at I / ETP, a cross-rank h exchange (row split) or a per-slot combine hop
#: (K split) ahead of the post-expert norm, and expert stacks sliced along I (notes/kernels/mega_tep16.md, eTP).
ETP = int(os.environ.get("MSO_MK_ETP", "1"))
assert ETP == 1, f"MSO_MK_ETP={ETP}: eTP inside the megakernel is not built"
EP = RANKS // ETP
EXPERT_INTER = 4096 // ETP  # an expert's intermediate rows on a rank
