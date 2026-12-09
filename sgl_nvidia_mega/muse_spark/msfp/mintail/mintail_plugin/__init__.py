# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""mintail: DFlash decode-tail state log and the CUDA-graphed selector sampling accept.

agraph  DFlashWorkerV2._selector_sampling_accept is CUDA-graphed per key (agraph.py; bit-exact, synthetic acceptance
        stays eager).
state   at the 64th DFlash decode step every rank logs, once, how the worker resolved its DFlash decode-tail
        switches: "mintail: dflash tail tp_aux_fc=.. aux_graph=.. aux_overlap=.. small_copy=.. cand_ag=.. l2pf=..
        agraph=.." (several resolve to off on unsupported layouts, and none logs on its own).
"""

from __future__ import annotations

import logging
import os

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/models/dflash.py": ("_candidate_ag_registered",),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/speculative/dflash_draft_l2_prefetch.py": ("DraftL2Prefetch",),
}


logger = logging.getLogger("mintail_plugin")

_STATE = {"n": 0, "done": False}


def _tail_state(worker):
    """How the worker resolved its DFlash decode-tail switches (attributes only; no side effects)."""
    out = {}
    dm = getattr(worker, "draft_model", None)
    out["tp_aux_fc"] = getattr(dm, "fc_tp_columns", None) is not None
    out["aux_graph"] = bool(getattr(worker, "_use_aux_graph", False))
    out["aux_overlap"] = bool(getattr(worker, "_aux_overlap", False))
    out["small_copy"] = bool(getattr(worker, "_batched_small_copy", False))
    try:
        import sglang.srt.models.dflash as dmod

        reg = dmod._candidate_ag_registered
        # only read cached results. Never call k3_ar_fusion.enabled() here: it is a lazy auto-probe that leases the
        # TP symmetric workspace on first call. reg is only ever cached after dflash saw k3 enabled.
        fcag = os.environ.get("SGLANG_OPT_DFLASH_FUSED_CANDIDATE_AG", "0") not in (
            "",
            "0",
        )
        out["cand_ag"] = bool(fcag and reg.cache_info().currsize > 0 and reg())
    except Exception:
        out["cand_ag"] = None
    try:
        from sglang.srt.speculative.dflash_draft_l2_prefetch import DraftL2Prefetch

        hooks = (
            getattr(
                getattr(worker, "draft_model_runner", None), "capture_head_hooks", []
            )
            or []
        )
        out["l2pf"] = any(
            isinstance(getattr(h, "__self__", None), DraftL2Prefetch) for h in hooks
        )
    except Exception:
        out["l2pf"] = None
    out["agraph"] = True
    return out


def _state_around(orig, self, *args, **kwargs):
    if _STATE["done"]:
        return orig(self, *args, **kwargs)
    # classify before the call: the worker rewrites batch.forward_mode during the step
    try:
        batch = args[0] if args else kwargs.get("batch")
        fm = getattr(batch, "forward_mode", None)
        decode = (
            fm is not None
            and not fm.is_extend()
            and not fm.is_idle()
            and not getattr(batch, "is_extend_in_batch", False)
        )
    except Exception:
        decode = False
    out = orig(self, *args, **kwargs)
    if decode:
        _STATE["n"] += 1
        if _STATE["n"] >= 64:
            _STATE["done"] = True
            try:
                st = _tail_state(self)
                logger.warning(
                    "mintail: dflash tail %s (tp rank %s)",
                    " ".join(f"{k}={v}" for k, v in st.items()),
                    getattr(self, "_target_tp_rank", "?"),
                )
            except Exception as e:
                logger.warning("mintail: dflash tail state unavailable: %r", e)
    return out


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    on = []
    HookRegistry.register(
        "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.forward_batch_generation",
        _state_around,
        HookType.AROUND,
    )
    on.append("state")
    from .agraph import AcceptGraph

    state = {"ag": None}

    def _ag_around(orig, self, *args, **kwargs):
        if state["ag"] is None:
            state["ag"] = AcceptGraph()
        return state["ag"](orig, self, *args, **kwargs)

    HookRegistry.register(
        "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2._selector_sampling_accept",
        _ag_around,
        HookType.AROUND,
    )
    on.append("agraph")
    logger.warning("mintail plugin loaded: %s", on)
