# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# This file has been modified from its original version (the MiniMax-M3.1
# routed-expert shapes and the routing record's sizes only).
# Adapted from vLLM's
# vllm/models/deepseek_v41/nvidia/specialized_decode/moe/routed_expert_gemm.py
# and vllm/models/minimax_m3/nvidia/specialized_decode/__init__.py
# (vllm-project/vllm@ddd43a54).
"""What the MiniMax-M3.1-Flash low-batch routed MoE kernels are built for, and the
sizes of their routing record; importable without CuTe DSL. One MoE layer of one TP4
or TP8 rank (768 or 384 intermediate columns), 1-32 rows."""

HIDDEN = 6144
EXPERTS = 128
TOP_K = 4
# Intermediate columns per rank the kernels are built for: TP4 and TP8.
INTERMEDIATE_WIDTHS = (768, 384)
TILE = 8
MAX_ROWS = 32
WIDTHS = (8, 16, 32)


def width(rows: int) -> int:
    return next(w for w in WIDTHS if rows <= w)


def max_ctas(rows: int, top_k: int, experts: int) -> int:
    """The most 8-row token tiles any routing of ``rows * top_k`` slots needs."""
    slots = rows * top_k
    filled = min(experts, slots)
    return filled + (slots - filled) // TILE


def cta_words(ctas: int) -> int:
    return (ctas + 3) // 4 * 4


def route_words(ctas: int) -> int:
    return 4 + 3 * cta_words(ctas) + TILE * ctas
