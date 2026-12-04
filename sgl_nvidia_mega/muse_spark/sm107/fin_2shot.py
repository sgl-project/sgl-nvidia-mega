# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Component ``fin_2shot`` (env ``MUSE_VR_FIN_2SHOT=1``, default off): wide decode / verify MoE finalize calls fused with a
TWO-SHOT push all-reduce, over a wider row range than SGLang's table picks it.

SGLang fuses the routed-MoE finalize (unpermute, post-expert RMSNorm, weighted top-k sum) with the all-reduce of the
finalized rows (``FusedPostExpertNormWeightedSumTRTLLM`` with a ``FinalizePushWorkspace``): a one-shot push exchange up to
384 rows, and a two-shot one (reduce-scatter by column slice in source-rank order, then a gather of the reduced slices)
where the tensor-parallel communicator's table picks ``2shot_push`` (the workspace's ``uses_two_shot_push``); other calls
run the finalize and a standalone all-reduce. This component forces the two-shot form for ``MUSE_VR_FIN_2SHOT_MIN_M <= M
<= MUSE_VR_FIN_2SHOT_MAX_M`` (defaults 176 and 1024, capped at the workspace's two-shot capacity) and leaves every other
call (in particular every M below MIN_M) on SGLang's own path unchanged. The exchange is SGLang's own kernel: the
component only passes a workspace whose ``uses_two_shot_push`` answers yes for its range.

Hooks (their SGLang names are in ``SGLANG_READS``; ``SGLANG_MIRRORS`` holds the digest of the stock method whose fused
branch the second hook reproduces):
- AFTER ``MuseSpark1xMoE.set_finalize_ar_workspace``: once per stock workspace, a ``FinalizePushWorkspace`` subclass on the
  same lease, policy, group, width and multicast setting (model construction, every rank, outside CUDA-graph capture).
- AROUND ``MuseSpark1xMoE._forward_tp``: for a decode / verify call that the stock conditions would fuse except for the row
  cap (non-SP, bf16, expert-TP 1, the workspace's own ``can_fuse``) with M in range, the stock statements of the fused
  branch with that workspace: ``_forward_experts(..., ar_workspace=ws)`` then ``_reduce_and_unpool(output,
  already_reduced=True)``. Other calls run the stock method.

Numerics: those of SGLang's two-shot exchange (rank-order fp32 sums with one bf16 rounding); bitwise to SGLang's fused
one-shot path where that exists (to 384 rows), value-equal class (a few elements a few ULP) against SGLang's separate
finalize + all-reduce above it. Exclusive with ``fin2``, which replaces the exchange of the same op calls. Decisions are
counted under ``fin_2shot`` in ``bed``.
"""

from __future__ import annotations

import logging

import torch

from sgl_nvidia_mega.muse_spark.components import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/runtime_context.py": ("get_forward", "get_parallel"),
    "srt/models/muse_spark.py": (
        "MuseSpark1xMoE",
        "set_finalize_ar_workspace",
        "finalize_ar_workspace",
        "_forward_tp",
        "_forward_experts(ar_workspace)",
        "_reduce_and_unpool(already_reduced)",
        "moe_tp_size",
    ),
    "srt/layers/communication/muse_spark_finalize_workspace.py": (
        "FinalizePushWorkspace",
        "can_fuse",
        "group",
        "hidden_dim",
        "lease",
        "policy",
        "two_shot_max_tokens",
        "uses_two_shot_push",
        "wants_multicast",
        "world_size",
    ),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
}

# The SGLang functions whose body this module mirrors, by the digest of their code (test/unit/test_contract.py
# recomputes them on the installed SGLang)
SGLANG_MIRRORS = {
    # the fused branch _around_forward_tp reproduces statement for statement
    "srt/models/muse_spark.py:MuseSpark1xMoE._forward_tp": "1c1aa0fe77681cd0",
}


logger = logging.getLogger("muse_vr_plugin")

NAME = "fin_2shot"
T_TP = "sglang.srt.models.muse_spark.MuseSpark1xMoE._forward_tp"
T_SET = "sglang.srt.models.muse_spark.MuseSpark1xMoE.set_finalize_ar_workspace"

_state: dict = {"ws": {}, "cls": None}


def enabled() -> bool:
    return bed.enabled(NAME)


def min_m() -> int:
    return bed.env_int("MUSE_VR_FIN_2SHOT_MIN_M", 176)


def max_m() -> int:
    return bed.env_int("MUSE_VR_FIN_2SHOT_MAX_M", 1024)


def workspace_class():
    """SGLang's finalize workspace with its fused two-shot forced on in MIN_M..MAX_M (capped at its two-shot capacity)."""
    if _state["cls"] is None:
        from sglang.srt.layers.communication.muse_spark_finalize_workspace import (
            FinalizePushWorkspace,
        )

        class TwoShotFinalizeWorkspace(FinalizePushWorkspace):
            def __init__(
                self, lease, policy, hidden_dim, *, device_group, multicast, lo, hi
            ):
                super().__init__(
                    lease,
                    policy,
                    hidden_dim,
                    device_group=device_group,
                    multicast=multicast,
                )
                self.lo = int(lo)
                self.hi = int(min(hi, self.two_shot_max_tokens))

            def uses_two_shot_push(self, num_tokens: int) -> bool:
                return self.lo <= num_tokens <= self.hi

        _state["cls"] = TwoShotFinalizeWorkspace
    return _state["cls"]


def two_shot_workspace(stock_ws):
    """This component's workspace for a stock workspace (None when not built)."""
    return None if stock_ws is None else _state["ws"].get(id(stock_ws))


def _after_set_workspace(result, self, workspace, *args, **kwargs):
    """AFTER ``set_finalize_ar_workspace``: build this component's workspace once per stock workspace (collective)."""
    if workspace is None or id(workspace) in _state["ws"]:
        return result
    try:
        cls = workspace_class()
        ws = cls(
            workspace.lease,
            workspace.policy,
            workspace.hidden_dim,
            device_group=workspace.group,
            multicast=workspace.wants_multicast,
            lo=min_m(),
            hi=max_m(),
        )
        _state["ws"][id(workspace)] = ws
        bed.report(
            NAME + ":workspace",
            True,
            lo=ws.lo,
            hi=ws.hi,
            world=ws.world_size,
            two_shot_max_tokens=ws.two_shot_max_tokens,
            multicast=ws.multicast,
        )
    except Exception as e:  # noqa: BLE001 - every rank sees the same arguments; stay stock on failure
        _state["ws"][id(workspace)] = None
        bed.report(NAME + ":workspace", False, reason=f"{type(e).__name__}: {e}")
    return result


def _ineligible(moe, hidden_states, forward_batch, ws) -> str | None:
    """Reason a call stays stock, or None. The stock fused branch's conditions (MuseSpark1xMoE._forward_tp), with the
    row cap taken from this component's range."""
    from sglang.srt.runtime_context import get_forward, get_parallel

    m = hidden_states.shape[0]
    if not (ws.lo <= m <= ws.hi):
        return f"M={m}"
    if forward_batch is None or not (
        forward_batch.forward_mode.is_decode()
        or forward_batch.forward_mode.is_target_verify()
    ):
        return "mode"
    if (
        moe.moe_tp_size != 1
        or get_forward().sp_active
        or hidden_states.dtype != torch.bfloat16
    ):
        return "config"
    if not ws.can_fuse(get_parallel().tp_group, m):
        return "can_fuse"
    return None


def _around_forward_tp(
    original, self, hidden_states, router_input=None, forward_batch=None
):
    ws = two_shot_workspace(self.finalize_ar_workspace)
    if ws is None:
        return original(self, hidden_states, router_input, forward_batch)
    why = _ineligible(self, hidden_states, forward_batch, ws)
    if why is not None:
        if not why.startswith("M="):
            bed.count(NAME, "stock:" + why)
        return original(self, hidden_states, router_input, forward_batch)
    # MuseSpark1xMoE._forward_tp's fused branch (SGLANG_MIRRORS), with this component's workspace
    output = self._forward_experts(hidden_states, router_input, ar_workspace=ws)
    bed.count(NAME, f"fin_2shot:M={hidden_states.shape[0]}:tp={ws.world_size}")
    return self._reduce_and_unpool(output, already_reduced=True)


def register() -> bool:
    if not enabled():
        return False
    if bed.enabled("fin2"):
        bed.report(NAME, False, reason="exclusive with fin2 (same finalize op calls)")
        return False
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(T_SET, _after_set_workspace, HookType.AFTER)
    HookRegistry.register(T_TP, _around_forward_tp, HookType.AROUND)
    bed.report(NAME, True, min_m=min_m(), max_m=max_m())
    return True
