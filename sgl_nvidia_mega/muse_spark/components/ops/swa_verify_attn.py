# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The arithmetic form of SGLang's fused QK-norm Triton kernel that the prefill QK-norm kernels (``ops.prefill_qkn``)
reproduce, per validated Triton release."""

from __future__ import annotations

import functools

# Arithmetic form of SGLang's fused QK-norm Triton kernel per (Triton release, FP-fusion default) the kernels were
# validated against bit for bit: "fused" = with FP fusion (fma contractions, the mean as div.full), "unfused" = without
# (every product and sum rounded separately, the mean as a product with div.approx(1, 64)). The Triton kernel is launched
# without an explicit enable_fp_fusion, so the release's default (triton.knobs.language) decides; any other combination
# keeps the stock call.
QK_ARITH = {
    ("3.8.0", True): "fused",
    ("3.9.0", False): "unfused",
    ("3.9.0", True): "fused",
}


@functools.lru_cache(maxsize=None)
def qk_arith() -> str | None:
    """The arithmetic form for the running Triton, or None when it is not validated."""
    try:
        import triton
        from triton import knobs

        lang = knobs.language
        fusion = bool(getattr(lang, "default_fp_fusion", True)) and not bool(
            getattr(lang, "force_disable_fp_fusion", False)
        )
        return QK_ARITH.get((str(triton.__version__), fusion))
    except Exception:  # noqa: BLE001
        return None
