# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""hop6finrt: runtime-M build of the fused MoE finalize + RMSNorm + TP all-reduce.

The served wrapper (muse_spark_moe_finalize_all_reduce.FusedPostExpertNormWeightedSumTRTLLM.forward_cute_dsl) calls
kernel_module._get_compiled_kernel(dtype, num_tokens, ...) per M and launches with Int32(num_tokens). An AROUND hook on
that builder hands the all-reduce builds to the fork (fin_rt.py, generated from the served module, md5 f0353410): one
build per STRUCTURE (cluster C, threads, pdl, two-shot, multicast + the rows / group_width / persistent the exact build
at that M picks), layouts static at FIN_RT_MMAX, runtime M for the grid and the device token bounds. Bitwise vs the
exact-M build by construction. Non-all-reduce (standalone finalize) builds stay on the served builder. Startup: one
build per regime instead of one exact build (~0.65 s) per captured M. Logs one line per new build.
The fork is used only when the served module's md5 is the fork's base.
"""

from __future__ import annotations

import logging
import os
import sys

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/communication/muse_spark_moe_finalize_all_reduce_cutedsl.py": (
        "_get_compiled_kernel",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("hop6finrt_plugin")
_HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = "hop6finrt_v0"
_N = {"rt": 0, "exact": 0}


def _file_md5(f):
    import hashlib

    try:
        return hashlib.md5(open(os.path.join(_HERE, f), "rb").read()).hexdigest()[:8]
    except OSError:
        return "?"


_TARGET = "sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce_cutedsl._get_compiled_kernel"
_KR = None  # the fork module (fin_rt), set at register()


def _get_compiled_kernel_around(orig, dtype, num_tokens, *args, **kwargs):
    """AROUND the served cutedsl module's ``_get_compiled_kernel`` (called per M as ``kernel_module._get_compiled_kernel``
    by FusedPostExpertNormWeightedSumTRTLLM.forward_cute_dsl): AR builds come from the runtime-M fork, the rest from the
    served builder."""
    KR = _KR
    ar = kwargs.get("ar_world_size", 0)
    if not ar:
        _N["exact"] += 1
        return orig(dtype, num_tokens, *args, **kwargs)
    n0 = len(KR._compile_cache)
    fn = KR._get_compiled_kernel(dtype, num_tokens, *args, **kwargs)
    if len(KR._compile_cache) != n0:
        _N["rt"] += 1
        logger.warning(
            "hop6finrt: build %d at M=%d (C %s, threads %s, pdl %s, ar %s, two_shot %s) %s",
            _N["rt"],
            num_tokens,
            kwargs.get("cluster_size"),
            kwargs.get("threads_per_row"),
            kwargs.get("use_pdl"),
            ar,
            kwargs.get("ar_two_shot"),
            RELEASE,
        )
    return fn


def register():
    global _KR
    import hashlib

    import sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce_cutedsl as K
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    md5 = hashlib.md5(open(K.__file__, "rb").read()).hexdigest()
    if not md5.startswith("f0353410"):
        logger.warning(
            "hop6finrt: served module md5 %s != fork base f0353410: disabled", md5[:8]
        )
        return
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    import fin_rt as KR  # noqa: E402  (top-level name kept: CuTe DSL names its kernels after the module path)

    K._get_compiled_kernel  # noqa: B018  (raise here if this build has no builder)
    _KR = KR
    # applied by HookRegistry.apply_hooks() right after every plugin registered, i.e. before any model is built or any
    # kernel compiled
    HookRegistry.register(_TARGET, _get_compiled_kernel_around, HookType.AROUND)
    logger.warning(
        "hop6finrt plugin %s loaded: finalize runtime-M swap on (fork md5 %s, FIN_RT_MMAX %d)",
        RELEASE,
        _file_md5("fin_rt.py"),
        KR.FIN_RT_MMAX,
    )
