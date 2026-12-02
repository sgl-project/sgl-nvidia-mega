# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""FlashInfer's low-latency MXFP8 GEMM as a dependent a hop consumer releases at its start.

With a start trigger, a Lamport consumer that writes the next layer's MXFP8 rows lets
that layer's wqkv_a GEMM (FlashInfer's ``LowLatencyBlockscaledGemmKernel``, as the arch's
``mxfp8_ll`` compiles it) launch while it is still writing them. That is safe while the
GEMM reads those rows and their scales only after its grid wait: its activation warp
waits before its first load, its weight warp loads only the weights and their scales
before it, and ``mxfp8_ll`` passes no output scale or bias (the epilogue's other
operands). FlashInfer 0.7.2, 0.7.3, 0.7.4 and 0.7.5.post1 were read so (the SASS of the
sm107 pinned tactics); a GPU test (test/kernels/test_deepseek_v41_ll_start_release.py)
races the installed release on Rubin, so a later one that reads the rows before its wait
fails it. Before ``MIN_FLASHINFER`` the consumer releases the GEMM after its epilogue.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# the first FlashInfer release whose low-latency GEMM was read for its pre-wait loads
MIN_FLASHINFER = "0.7.2"
_WARNED: set = set()


def why_not() -> str:
    """Why a hop consumer may not release FlashInfer's low-latency GEMM at its start
    ("" when it may)."""
    try:
        import flashinfer
        from packaging.version import InvalidVersion, Version
    except ImportError as e:
        return f"FlashInfer is not importable ({e})"
    version = getattr(flashinfer, "__version__", "unknown")
    try:
        if Version(version) >= Version(MIN_FLASHINFER):
            return ""
    except InvalidVersion:
        pass
    return (
        f"FlashInfer {version}: its low-latency GEMM's wait is unchecked before "
        f"{MIN_FLASHINFER}"
    )


def takes(post: str) -> bool:
    """Whether ``post`` (a hop consumer whose dependent is the GEMM) may release it at
    its start; when it may not, says so once per post."""
    why = why_not()
    if why and post not in _WARNED:
        _WARNED.add(post)
        logger.warning(
            "NVIDIA megakernel: %s releases the next layer's GEMM after its epilogue "
            "(%s)",
            post,
            why,
        )
    return not why
