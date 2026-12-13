# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""host2: the FA4 DFlash draft's replay metadata prep, captured once per replay key: the same device work in a CUDA
graph, bit-exact.

Draft glue
  The FA4 draft runner (DFlash draft, TARGET_VERIFY, topk 1) declares its replay metadata prep host-free, so
  DecodeCudaGraphRunner's MetadataGlueGraph captures it once per replay key and replays it (the stock
  ``glue_draft_metadata`` refuses: "the attention backend declares no host-free draft prep"). The prep it captures
  (flashattention_backend._apply_cuda_graph_metadata, target-verify topk<=1 branch) reads only the runner's static
  slots (req_pool_indices, seq_lens), the ring's persistent min_pos and the backend's static metadata buffers, with
  host ints that are constant per backend (seq-len delta, page size, max pages): ring.relative_seq_lens, the
  normal_decode_set_metadata Triton kernel, ring.fill_page_table. Refused (reason logged) for a translating
  runner (copies the per-step plan's table), an SWA draft pool, prefill-aware SWA, local attention, host seq lens,
  a KV shard pool, topk > 1, ragged verify, context parallelism, or fa != 4.
  Pair with SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW=1 (a captured replay skips building the replay ForwardBatch view).
  Every COUNTER_EVERY draft-glue replays TP0 logs counters ("host2 counters").

Slot ``host2`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``): every server that runs the decode
round. The draft glue declares itself only for an FA4 draft backend, and refuses with its reason otherwise. The hooks
register on GB300 and pass through unless the slot runs.
"""

from __future__ import annotations

import logging
import os
import weakref

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/runtime_context.py": ("get_parallel",),
    "srt/speculative/ragged_verify.py": (
        "RaggedVerifyMode",
        "read_ragged_verify_mode",
    ),
}


logger = logging.getLogger("host2_plugin")

COUNTER_EVERY = 4000
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


_GLUE_STATE = {}  # "on": whether the draft glue ran at its last check (each change is logged once)


def _glue_on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    on = msfp.slot_on("host2")
    if _GLUE_STATE.get("on") is not on:
        _GLUE_STATE["on"] = on
        logger.warning("host2 draft_glue runs=%s (via the flag's slot)", on)
    return on


class _St:
    draft_runners = weakref.WeakSet()
    rank = None
    n = {"glue_replay": 0, "glue_other": 0}


def _rank():
    if _St.rank is None:
        try:
            from sglang.srt.runtime_context import get_parallel

            _St.rank = int(get_parallel().tp_rank)
        except Exception:
            return -1
    return _St.rank


# ----------------------------------------------------------------------------------------- draft glue declaration
def _fa4_draft_glue_refusal(be) -> str:
    try:
        from sglang.srt.runtime_context import get_parallel

        cp = get_parallel().attn_cp_size
    except Exception:
        cp = 1
    try:
        from sglang.srt.speculative.ragged_verify import (
            RaggedVerifyMode,
            read_ragged_verify_mode,
        )

        ragged = read_ragged_verify_mode() is not RaggedVerifyMode.STATIC
    except Exception:
        ragged = None
    rid = getattr(be, "runner_ids", None)
    checks = (
        (getattr(be, "fa_impl_ver", None) != 4, "fa != 4"),
        ((getattr(be, "topk", 0) or 0) > 1, "topk > 1"),
        (rid is None, "no runner ids"),
        (
            rid is not None and bool(getattr(rid, "is_translating", True)),
            "a translating runner",
        ),
        (
            rid is not None and bool(getattr(rid, "reads_are_translated", True)),
            "translated reads",
        ),
        (bool(getattr(be, "use_sliding_window_kv_pool", True)), "an SWA draft pool"),
        (bool(getattr(be, "is_prefill_aware_swa", True)), "prefill-aware SWA"),
        (getattr(be, "local_attn_builder", None) is not None, "local attention"),
        (bool(getattr(be, "needs_cpu_seq_lens", True)), "host sequence lengths"),
        (getattr(be, "_kv_shard_pool", None) is not None, "a KV shard pool"),
        (bool(getattr(be, "use_mla", False)), "MLA"),
        (ragged is not False, f"ragged verify ({ragged})"),
        (cp != 1, "context parallelism"),
    )
    for bad, why in checks:
        if bad:
            return why
    return ""


def _glue_draft_around(orig, self, *a, **k):
    if not getattr(self, "is_draft_runner", False) or not _glue_on():
        return orig(self, *a, **k)
    why = _fa4_draft_glue_refusal(self)
    ring = getattr(self, "_draft_kv_ring", None) is not None
    logger.warning(
        "host2 draft glue (tp rank %s): %s (ring=%s fa=%s topk=%s)",
        _rank(),
        "captured per replay key" if not why else "refused: " + why,
        ring,
        getattr(self, "fa_impl_ver", None),
        getattr(self, "topk", None),
    )
    return why or ""


# ----------------------------------------------------------------------------------------- runner tracking
def _runner_init_around(orig, self, *a, **k):
    out = orig(self, *a, **k)
    if not _glue_on():
        return out
    try:
        if getattr(self, "_draft_metadata_glue", False):
            _St.draft_runners.add(self)
    except Exception:
        pass
    return out


def _init_replay_attn_around(orig, self, forward_batch, *a, **k):
    if self not in _St.draft_runners:
        return orig(self, forward_batch, *a, **k)
    glue = self._metadata_glue
    if glue is None:
        _St.n["glue_other"] += 1
        return orig(self, forward_batch, *a, **k)
    out = orig(self, forward_batch, *a, **k)
    _St.n["glue_replay"] += 1
    if _rank() == 0 and _St.n["glue_replay"] % COUNTER_EVERY == 0:
        logger.warning(
            "host2 counters: %s glue replays=%d eager=%d disabled=%s",
            _St.n,
            glue.replays,
            glue.eager,
            glue.disabled,
        )
    return out


def register():
    """The hooks register on GB300; they pass through unless the slot runs."""
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    R, A = HookRegistry.register, HookType.AROUND
    DR = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner."
    R(DR + "__init__", _runner_init_around, A)
    R(
        "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend.glue_draft_metadata",
        _glue_draft_around,
        A,
    )
    R(DR + "_init_replay_attn_metadata", _init_replay_attn_around, A)
    HOOK_REFUSAL = ""
    logger.warning(
        # whether the draft glue runs is known at its first check (the flag decides after plugin load)
        "host2 plugin loaded: draft glue hooks registered, skip_glued_view=%s",
        os.environ.get("SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW"),
    )
