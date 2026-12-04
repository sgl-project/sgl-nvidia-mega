# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""(route32) The sm107 wide route builds keep each expert's row mask in two
32-bit words, on CPU (source): a 32-bit shared atomicOr is one native instruction
(ATOMS.OR), a 64-bit one a compare-and-swap loop (ATOMS.CAST.SPIN.64) that
serializes the slots of an expert. route_wide.cu (gate_topk + route_wide past 8
rows) and gate_route_wide.cuh (the fused 9-16-row build) hold no 64-bit mask,
atomic or population count; the record they write is checked word for word on a
GPU (test/kernels/test_deepseek_v41_route_masks.py)."""

import re
from pathlib import Path

import pytest

SRC = (
    Path(__file__).resolve().parents[2]
    / "sgl_nvidia_mega"
    / "deepseek_v41"
    / "sm107"
    / "moe"
    / "src"
)


@pytest.mark.parametrize("name", ["route_wide.cu", "gate_route_wide.cuh"])
def test_the_row_masks_are_32_bit_words(name):
    text = (SRC / name).read_text()
    assert re.search(r"unsigned int rows_of\[2\]\[kMaxExperts\];", text), name
    assert "atomicOr(&" in text and "rows_of[row >> 5][expert], 1U << (row & 31))" in (
        text
    ), name
    for wide in (r"unsigned long long\s+rows_of", r"1ULL\s*<<\s*row", r"__popcll\("):
        assert not re.search(wide, text), f"{name}: {wide}"
