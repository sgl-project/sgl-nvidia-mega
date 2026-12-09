# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""pfm2dg_eng: engage line for the NVFP4 MegaMoE tile override (log only, results unchanged).

The prefill recipes mount ``msfp/pfm2dg/impls`` over DeepGEMM's impls headers; nothing in that mount logs. This plugin
wraps sglang.srt.layers.muse_spark.muse_spark_megamoe._tile_override (AROUND, result unchanged) and logs, once per
process, the first NVFP4 MegaMoE launch that takes the PFK_NVFP4_MEGAMOE_TILES override (DeepGEMM heuristic chose
BLOCK_M 240, i.e. >= ~6144 tokens/rank: the breakable prefill-graph capture at 8k-32k tokens hits it at startup):

    pfm2dg: NVFP4 MegaMoE tiles override ENGAGED tiles 2,240,40,128,2 tokens 8192 header 0631a373 ...

The DeepGEMM JIT key hashes the included headers' contents (deep_jit/utils/parser.hpp parse_includes_into_hash), so
the mounted header is what compiles. At register the served header's md5 is compared with HEADER_MD5 (the mounted
``impls/sm100_fp8_fp4_mega_moe.cuh``): a different header with the 240 tiles spills registers (+27% MegaMoE time), so
a mismatch logs "pfm2dg: header mismatch" and the ENGAGED line is never written.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("pfm2dg_eng")

HEADER_MD5 = "0631a373c5c45eda61679632f8ee1789"  # md5 of msfp/pfm2dg/impls/sm100_fp8_fp4_mega_moe.cuh
_HDR = "sm100_fp8_fp4_mega_moe.cuh"
_state = {"logged": False, "md5": None, "path": None}


def _header_md5():
    if _state["md5"] is None:
        try:
            spec = importlib.util.find_spec("deep_gemm")
            roots = list(spec.submodule_search_locations or []) if spec else []
            path = (
                os.path.join(roots[0], "include", "deep_gemm", "impls", _HDR)
                if roots
                else None
            )
            _state["path"] = path
            with open(path, "rb") as f:
                _state["md5"] = hashlib.md5(f.read()).hexdigest()
        except Exception as e:  # report, never break the launch path
            _state["md5"] = f"unreadable:{type(e).__name__}"
    return _state["md5"]


def _tile_around(original_fn, buf, num_tokens, *args, **kwargs):
    tiles = original_fn(buf, num_tokens, *args, **kwargs)
    if (
        tiles is not None
        and not _state["logged"]
        and getattr(buf, "mma_type", None) == "nvfp4xnvfp4"
    ):
        _state["logged"] = True
        md5 = _header_md5()
        try:
            import torch

            cap = torch.cuda.is_current_stream_capturing()
        except Exception:
            cap = None
        if md5 == HEADER_MD5:
            logger.warning(
                "pfm2dg: NVFP4 MegaMoE tiles override ENGAGED tiles %s tokens %s header %s capture %s",
                tiles,
                num_tokens,
                md5[:8],
                cap,
            )
        else:
            logger.error(
                "pfm2dg: override taken with a foreign header: tiles %s header %s (want %s) at %s",
                tiles,
                md5,
                HEADER_MD5,
                _state["path"],
            )
    return tiles


def register():
    md5 = _header_md5()
    if md5 != HEADER_MD5:
        logger.error(
            "pfm2dg: header mismatch: %s md5 %s, want %s (stock header with the 240 tiles = spill hazard)",
            _state["path"],
            md5,
            HEADER_MD5,
        )
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.muse_spark.muse_spark_megamoe._tile_override",
        _tile_around,
        HookType.AROUND,
    )  # literal target: the launcher's static hook scan reads it
    logger.warning(
        "pfm2dg: engage hook registered (header %s md5 %s, tiles env %s)",
        _state["path"],
        md5,
        os.environ.get("PFK_NVFP4_MEGAMOE_TILES"),
    )
