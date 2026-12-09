# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""dcl8q: the SWA layers' fused q/k norm + RoPE + FP8 K/V store with a fixed Triton launch config (qkn_stock.py).

register() installs qkn_stock's AROUND hook on FusedQKNorm._forward_triton (RoPE calls run with BLOCK_M 4 / 4 warps and
the graph-input loads issued before the PDL wait; per-row arithmetic unchanged) and an AROUND hook on
MuseSpark1xAttention.forward that runs the original forward. Logs: "dcl8q plugin v0.1 loaded (md5 ..): hooks
registered" at register.
"""

from __future__ import annotations

import logging
import os

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("dcl8q")
_VER = "0.1"


def _fwd_around(orig, self, positions, hidden_states, forward_batch, *args, **kwargs):
    return orig(self, positions, hidden_states, forward_batch, *args, **kwargs)


def _pkg_md5():
    import hashlib

    h = hashlib.md5()
    d = os.path.dirname(os.path.abspath(__file__))
    for f in ("__init__.py", "qkn_stock.py"):
        h.update(open(os.path.join(d, f), "rb").read())
    return h.hexdigest()[:8]


def register():
    # WARNING level: register() runs before SGLang configures logging (INFO lines are dropped there)
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from . import qkn_stock

    qkn_stock.install()
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xAttention.forward",
        _fwd_around,
        HookType.AROUND,
    )
    logger.warning(
        "dcl8q plugin v%s loaded (md5 %s): hooks registered (qk_norm BLOCK_M %d x %d warps, graph-input "
        "loads before the PDL wait)",
        _VER,
        _pkg_md5(),
        qkn_stock.BLOCK_M,
        qkn_stock.NUM_WARPS,
    )
