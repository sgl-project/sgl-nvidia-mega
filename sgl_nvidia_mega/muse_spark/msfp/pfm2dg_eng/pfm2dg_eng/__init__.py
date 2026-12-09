"""pfm2dg engage marker (PLATFORM-3 12-03, lead 22:5x: "verify by an engage line, not the load line").

Log-only (Q1). The pfm2dg package is a DeepGEMM impls-header mount + two env gates; nothing in it logs. This plugin
wraps sglang.srt.layers.muse_spark.muse_spark_megamoe._tile_override (AROUND, result unchanged) and logs, once per
process, the first NVFP4 MegaMoE launch that takes the PFK_NVFP4_MEGAMOE_TILES override (DeepGEMM heuristic chose
BLOCK_M 240, i.e. >= ~6144 tokens/rank: the breakable prefill-graph capture at 8k-32k tokens hits it at startup):

    pfm2dg: NVFP4 MegaMoE tiles override ENGAGED tiles 2,240,40,128,2 tokens 8192 header 9f341fb1 ...

The DeepGEMM JIT key hashes the included headers' contents (deep_jit/utils/parser.hpp parse_includes_into_hash), so
the mounted header is what compiles. At register the served header's md5 is compared with PFM2DG_HEADER_MD5: a
different header with the 240 tiles is the PFMOE-2 spill hazard (+27%) -> "pfm2dg: header mismatch" (the launcher's
log_fail: the run fails at load) and the ENGAGED line is never written.

Env: PFM2DG_ENGAGE=1 enables; PFM2DG_HEADER_MD5=<md5 of impls/sm100_fp8_fp4_mega_moe.cuh>.
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import os

logger = logging.getLogger("pfm2dg_eng")

_ON = os.environ.get("PFM2DG_ENGAGE", "0") == "1"
_WANT = os.environ.get("PFM2DG_HEADER_MD5", "").strip().lower()
_HDR = "sm100_fp8_fp4_mega_moe.cuh"
_state = {"logged": False, "md5": None, "path": None}


def _header_md5():
    if _state["md5"] is None:
        try:
            spec = importlib.util.find_spec("deep_gemm")
            roots = list(spec.submodule_search_locations or []) if spec else []
            path = os.path.join(roots[0], "include", "deep_gemm", "impls", _HDR) if roots else None
            _state["path"] = path
            with open(path, "rb") as f:
                _state["md5"] = hashlib.md5(f.read()).hexdigest()
        except Exception as e:  # report, never break the launch path
            _state["md5"] = f"unreadable:{type(e).__name__}"
    return _state["md5"]


def _tile_around(original_fn, buf, num_tokens, *args, **kwargs):
    tiles = original_fn(buf, num_tokens, *args, **kwargs)
    if tiles is not None and not _state["logged"] and getattr(buf, "mma_type", None) == "nvfp4xnvfp4":
        _state["logged"] = True
        md5 = _header_md5()
        try:
            import torch
            cap = torch.cuda.is_current_stream_capturing()
        except Exception:
            cap = None
        if md5 == _WANT:
            logger.warning("pfm2dg: NVFP4 MegaMoE tiles override ENGAGED tiles %s tokens %s header %s capture %s",
                           tiles, num_tokens, md5[:8], cap)
        else:
            logger.error("pfm2dg: override taken with a foreign header: tiles %s header %s (want %s) at %s",
                         tiles, md5, _WANT, _state["path"])
    return tiles


def register():
    if not _ON:
        logger.info("pfm2dg: PFM2DG_ENGAGE!=1, engage marker inert")
        return
    md5 = _header_md5()
    if md5 != _WANT:
        logger.error("pfm2dg: header mismatch: %s md5 %s, want %s (stock header with the 240 tiles = spill hazard)",
                     _state["path"], md5, _WANT)
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register("sglang.srt.layers.muse_spark.muse_spark_megamoe._tile_override", _tile_around,
                          HookType.AROUND)  # literal target: the launcher's static hook scan reads it
    logger.warning("pfm2dg: engage hook registered (header %s md5 %s, tiles env %s)", _state["path"], md5,
                   os.environ.get("PFK_NVFP4_MEGAMOE_TILES"))
