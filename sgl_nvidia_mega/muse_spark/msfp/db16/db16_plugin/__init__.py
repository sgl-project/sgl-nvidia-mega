# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""db16: launch config of the TP8 decode post-FFN all-gather + norm + residual at M 96-512 (verify rows).

The served AG-norm (sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual) asks the module global
norm_residual_launch_config(hidden, M) for (cluster C, threads, prefetch). At M >= 65 it is the C = 1 persistent row
kernel (grid = min(M, num_sms); 256 threads + weight prefetch below M 192, 512 threads above). This plugin wraps that
module global (AROUND) and, for hidden 8192 and M in _ROWS, returns 1024 threads + weight prefetch with C = 1. The grid
stays min(M, num_sms) (computed in C++) and the Lamport push / poll keeps the served co-residency (one CTA per SM, the
multimem push pattern is unchanged): only thread count and weight prefetch move. M outside _ROWS and prefill chunks
above _BIG keep the served config. The JIT module for a new config compiles on the first eager call (the warmups of
graph capture).

Numerics: thread count changes the CTA tree order of the two FP32 sum-of-squares reductions; every element op is the
same. Prefetch only changes load timing.
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("db16_plugin")
_HID = 8192
_BIG = 512  # top of the covered range: the verify rows of up to 64 requests x 8
# (lo, hi, cluster, threads, prefetch)
# DB16_AG preset 2, the served one: (lo, hi, clusters, threads, prefetch) per row range
_ROWS = ((96, 191, 1, 1024, True), (192, _BIG, 1, 1024, True))

_LOGGED = set()


def _ag_cfg_around(original, hidden_size, num_tokens):
    cfg = original(hidden_size=hidden_size, num_tokens=num_tokens)
    if hidden_size != _HID or cfg[0] != 1:
        return cfg
    for lo, hi, c, thr, pf in _ROWS:
        if lo <= num_tokens <= hi and hidden_size % (c * thr * 8) == 0:
            new = (c, thr, pf)
            if num_tokens not in _LOGGED:
                _LOGGED.add(num_tokens)
                logger.warning(
                    "db16: AG-norm M %d preset 2: %s -> %s", num_tokens, cfg, new
                )
            return new
    return cfg


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual.norm_residual_launch_config",
        _ag_cfg_around,
        HookType.AROUND,
    )
    logger.warning("db16 plugin loaded: AG-norm launch config hook (M <= %d)", _BIG)
