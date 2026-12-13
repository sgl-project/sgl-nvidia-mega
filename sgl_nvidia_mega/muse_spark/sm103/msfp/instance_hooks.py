# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Per-instance overrides of SGLang methods, through one HookRegistry AROUND hook per method.

Some plugins replace a method on chosen instances only: a few layers' experts and routing op (RWP, dmoe8), one o_proj
for the length of one layer call (hop2aro, mka), the draft layers' RMSNorms (draft6). Assigning the instance attribute
would patch SGLang outside HookRegistry. Here each such method has one AROUND hook, registered after every plugin's
own hooks on it (``components.register_hooks``; so an override wraps them, as the instance attribute did), and the
overrides live in a table keyed by the instance:

* ``push(target, obj, fn)`` stacks ``fn(nxt, *args, **kwargs)`` on ``obj``; ``nxt(*args, **kwargs)`` runs what was
  there before (an earlier override of the same instance, else the class's hooked method).
* ``pop(target, obj, fn)`` removes it (a per-call override pushes and pops around the call).

An instance without an override runs the class's method; host-only, so a captured graph keeps what ran at capture.
"""

from __future__ import annotations

from typing import Callable

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
    "srt/layers/linear.py": ("RowParallelLinear",),
    "srt/layers/layernorm.py": ("RMSNorm",),
    "srt/models/muse_spark.py": ("MuseSpark1xMoE", "_routing_op", "_forward_experts"),
    "srt/layers/muse_spark/muse_spark_fp4_moe.py": (
        "MuseSpark1xFp4Experts",
        "prepare_input",
    ),
    "srt/layers/muse_spark/muse_spark_bf16_moe.py": ("MuseSpark1xBf16Experts",),
    "srt/models/dflash.py": ("DFlashDraftModel", "project_target_hidden"),
    "srt/speculative/dflash_worker_v2.py": (
        "DFlashWorkerV2",
        "_selector_sampling_accept",
    ),
}

# The methods plugins override per instance
ROW_LINEAR_FORWARD = "sglang.srt.layers.linear.RowParallelLinear.forward"
RMSNORM_FORWARD = "sglang.srt.layers.layernorm.RMSNorm.forward"
MOE_ROUTING_OP = "sglang.srt.models.muse_spark.MuseSpark1xMoE._routing_op"
MOE_FORWARD_EXPERTS = "sglang.srt.models.muse_spark.MuseSpark1xMoE._forward_experts"
FP4_EXPERTS = "sglang.srt.layers.muse_spark.muse_spark_fp4_moe.MuseSpark1xFp4Experts"
FP4_PREPARE_INPUT = FP4_EXPERTS + ".prepare_input"
FP4_FORWARD = FP4_EXPERTS + ".forward"
BF16_FORWARD = (
    "sglang.srt.layers.muse_spark.muse_spark_bf16_moe.MuseSpark1xBf16Experts.forward"
)
# dtail1: the worker's selector accept (its fused verify tail) and one draft projection call (the side-stream result)
DFLASH_SELECTOR_ACCEPT = (
    "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2._selector_sampling_accept"
)
DFLASH_PROJECT_TARGET_HIDDEN = (
    "sglang.srt.models.dflash.DFlashDraftModel.project_target_hidden"
)
TARGETS = (
    ROW_LINEAR_FORWARD,
    RMSNORM_FORWARD,
    MOE_ROUTING_OP,
    MOE_FORWARD_EXPERTS,
    FP4_PREPARE_INPUT,
    FP4_FORWARD,
    BF16_FORWARD,
    DFLASH_SELECTOR_ACCEPT,
    DFLASH_PROJECT_TARGET_HIDDEN,
)

# target -> id(instance) -> the overrides, innermost first
_TABLE: dict[str, dict[int, list]] = {t: {} for t in TARGETS}
_registered = False


def _run(chain: list, i: int, orig: Callable, obj, args, kwargs):
    if i < 0:
        return orig(obj, *args, **kwargs)

    def nxt(*a, **k):
        return _run(chain, i - 1, orig, obj, a, k)

    return chain[i](nxt, *args, **kwargs)


def _around_for(target: str) -> Callable:
    table = _TABLE[target]

    def around(orig, self, *args, **kwargs):
        chain = table.get(id(self))
        if not chain:
            return orig(self, *args, **kwargs)
        return _run(list(chain), len(chain) - 1, orig, self, args, kwargs)

    around.__qualname__ = f"instance_hooks.around[{target.rsplit('.', 2)[-2:]}]"
    return around


def register() -> None:
    """Register the AROUND hooks once (components.register_all calls it after every plugin)."""
    global _registered
    if _registered:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for target in TARGETS:
        HookRegistry.register(target, _around_for(target), HookType.AROUND)
    _registered = True


def push(target: str, obj, fn: Callable) -> None:
    """Override ``target`` on ``obj``: ``fn(nxt, *args, **kwargs)``."""
    if not _registered:
        raise RuntimeError(
            f"instance_hooks: no hook on {target} (the plugins' hooks did not register)"
        )
    _TABLE[target].setdefault(id(obj), []).append(fn)


def pop(target: str, obj, fn: Callable) -> None:
    chain = _TABLE[target].get(id(obj), [])
    for i in range(len(chain) - 1, -1, -1):
        if chain[i] is fn:
            del chain[i]
            break
    if not chain:
        _TABLE[target].pop(id(obj), None)


def overrides(target: str, obj) -> tuple:
    """The overrides on ``obj`` (innermost first); tests and lookups only."""
    return tuple(_TABLE[target].get(id(obj), ()))


def reset() -> None:
    """Tests only."""
    global _registered
    for table in _TABLE.values():
        table.clear()
    _registered = False
