# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""pfk: DFlash context projection before the target's SP exit gather.

In an SP prefill, MuseSparkTextForCausalLM.forward packs the DFlash taps on the local token shard ([M/tp, 5 x 8192])
and all-gathers them (2.7 GB per 32k chunk at TP4). The drafter's ``project_target_hidden`` then runs the replicated
fc on all M tokens (32768 x 40960 -> 8192, ~11 ms). Here the drafter fc runs on the local shard before the gather
(~2.8 ms) and the gather moves [M, 8192] (537 MB); the drafter then applies only ``hidden_norm``. Row-wise op, so the
gather commutes with it. Passes with fewer than MIN_TOKENS tokens keep the stock path (decode-sized row counts, e.g.
the megakernel draft-aux rows).

Hooks:
  AFTER   sglang.srt.models.dflash.DFlashDraftModel.__init__              remember the drafter (DFlash2 inherits it)
  AROUND  sglang.srt.layers.layernorm_sp.sp_exit_gather                   project [*, 5H] bf16 shards before gathering
  AROUND  sglang.srt.models.dflash.DFlashDraftModel.project_target_hidden [N, H] input -> hidden_norm only

Eligible only when the drafter fc is replicated (SGLANG_OPT_DFLASH_TP_AUX_FC off: a column-split fc would need an
all-to-all) and has more than one context feature. Numerics: the same fc on the same rows; cuBLAS may choose a
different kernel for M/tp rows than for M rows, so the result can differ in rounding order.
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


logger = logging.getLogger("pfk_plugin")

MIN_TOKENS = 1024  # smaller passes keep the stock gather + fc

_DRAFT = None  # the DFlash drafter module (one per process)
_STATE = {"applied": 0, "projected_in": 0, "warned_split": False}


def _dims(d):
    fc = d.fc
    k = int(fc.input_size if getattr(d, "quantizable", False) else fc.in_features)
    return k, int(d.config.hidden_size)


def _fc(d, x):
    y = d.fc(x)
    return y[0] if isinstance(y, tuple) else y


def _eligible(d) -> bool:
    if d is None or not hasattr(d, "fc") or not hasattr(d, "hidden_norm"):
        return False
    if getattr(d, "fc_tp_columns", None) is not None:
        if not _STATE["warned_split"]:
            _STATE["warned_split"] = True
            logger.warning(
                "pfk: DFLASH pre-gather fc skipped: fc is TP column-split (SGLANG_OPT_DFLASH_TP_AUX_FC=1)"
            )
        return False
    k, h = _dims(d)
    return k != h


def _draft_init_after(result, self, *args, **kwargs):
    global _DRAFT
    _DRAFT = self
    try:
        k, h = _dims(self)
        logger.warning(
            "pfk: DFLASH drafter registered (%s, fc %d -> %d, tp split %s)",
            type(self).__name__,
            k,
            h,
            getattr(self, "fc_tp_columns", None),
        )
    except (
        Exception
    ):  # dims unknown until the fc exists; eligibility re-checks at call time
        pass
    return None


def _gather_around(original, *args, **kwargs):
    x = args[0] if args else kwargs.get("hidden_states")
    d = _DRAFT
    if d is None or x is None or x.ndim != 2 or not _eligible(d):
        return original(*args, **kwargs)
    k, h = _dims(d)
    num_tokens = args[1] if len(args) > 1 else kwargs.get("num_tokens")
    if (
        int(x.shape[-1]) != k
        or x.dtype.itemsize != 2
        or num_tokens is None
        or int(num_tokens) < MIN_TOKENS
    ):
        return original(*args, **kwargs)
    import torch

    rest = tuple(args[1:])
    kw = {kk: vv for kk, vv in kwargs.items() if kk != "hidden_states"}
    proj = _fc(d, x)
    out = original(proj, *rest, **kw)
    _STATE["applied"] += 1
    if _STATE["applied"] == 1 or _STATE["applied"] % 2000 == 0:
        logger.warning(
            "pfk: DFLASH pre-gather fc applied (n=%d, local rows %d, k %d -> %d, capturing %s)",
            _STATE["applied"],
            int(x.shape[0]),
            k,
            h,
            torch.cuda.is_current_stream_capturing(),
        )
    return out


def _project_around(original, self, target_hidden, *args, **kwargs):
    if target_hidden is not None and target_hidden.ndim == 2 and _eligible(self):
        k, h = _dims(self)
        if int(target_hidden.shape[-1]) == h:
            _STATE["projected_in"] += 1
            if _STATE["projected_in"] == 1:
                logger.warning(
                    "pfk: DFLASH drafter received pre-projected context [%d, %d]; hidden_norm only",
                    int(target_hidden.shape[0]),
                    h,
                )
            return self.hidden_norm(target_hidden)
    return original(self, target_hidden, *args, **kwargs)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.dflash.DFlashDraftModel.__init__",
        _draft_init_after,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.layers.layernorm_sp.sp_exit_gather", _gather_around, HookType.AROUND
    )
    HookRegistry.register(
        "sglang.srt.models.dflash.DFlashDraftModel.project_target_hidden",
        _project_around,
        HookType.AROUND,
    )
    logger.warning("pfk plugin loaded: dflash_pregather_fc(min_tokens=%d)", MIN_TOKENS)
