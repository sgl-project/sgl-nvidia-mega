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
  runner (copies the per-step plan's table), an SWA draft pool, prefill-aware SWA, local attention, host seq lens
  (which a KV shard pool implies), topk > 1, ragged verify, context parallelism, MLA, or fa != 4.

Slot ``host2`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``): every server that runs the decode
round. The draft glue declares itself only for an FA4 draft backend, and refuses with its reason otherwise. The hook
registers on GB300 and passes through unless the slot runs.
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/arg_groups/fields/parallel.py": ("attn_cp_size", "tp_rank"),
    "srt/layers/attention/base_attn_backend.py": ("glue_draft_metadata",),
    "srt/layers/attention/flashattention_backend.py": (
        "FlashAttentionBackend",
        "fa_impl_ver",
        "is_draft_runner",
        "is_prefill_aware_swa",
        "local_attn_builder",
        "needs_cpu_seq_lens",
        "runner_ids",
        "topk",
        "use_mla",
        "use_sliding_window_kv_pool",
    ),
    "srt/mem_cache/kv/alloc/runner_ids.py": (
        "is_translating",
        "reads_are_translated",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/runtime_context.py": ("get_parallel",),
    "srt/speculative/ragged_verify.py": (
        "RaggedVerifyMode",
        "STATIC",
        "read_ragged_verify_mode",
    ),
}


logger = logging.getLogger("host2_plugin")

# Why the hook did not register at plugin load ("" once it did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


_GLUE_STATE = {}  # "on": whether the draft glue ran at its last check (each change is logged once)


def _glue_on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    on = msfp.slot_on("host2")
    if _GLUE_STATE.get("on") is not on:
        _GLUE_STATE["on"] = on
        logger.warning("host2 draft_glue runs=%s (via the flag's slot)", on)
    return on


def _fa4_draft_glue_refusal(be) -> str:
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.ragged_verify import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )

    rid = be.runner_ids
    ragged = read_ragged_verify_mode() is not RaggedVerifyMode.STATIC
    checks = (
        (be.fa_impl_ver != 4, "fa != 4"),
        ((be.topk or 0) > 1, "topk > 1"),
        (rid is None, "no runner ids"),
        (rid is not None and rid.is_translating, "a translating runner"),
        (rid is not None and rid.reads_are_translated, "translated reads"),
        (be.use_sliding_window_kv_pool, "an SWA draft pool"),
        (be.is_prefill_aware_swa, "prefill-aware SWA"),
        (be.local_attn_builder is not None, "local attention"),
        (be.needs_cpu_seq_lens, "host sequence lengths"),
        (be.use_mla, "MLA"),
        (ragged, "ragged verify"),
        (get_parallel().attn_cp_size != 1, "context parallelism"),
    )
    for bad, why in checks:
        if bad:
            return why
    return ""


def _glue_draft_around(orig, self, *a, **k):
    if not self.is_draft_runner or not _glue_on():
        return orig(self, *a, **k)
    from sglang.srt.runtime_context import get_parallel

    why = _fa4_draft_glue_refusal(self)
    logger.warning(
        "host2 draft glue (tp rank %s): %s (fa=%s topk=%s)",
        get_parallel().tp_rank,
        "captured per replay key" if not why else "refused: " + why,
        self.fa_impl_ver,
        self.topk,
    )
    return why


def register():
    """The hook registers on GB300; it passes through unless the slot runs."""
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend.glue_draft_metadata",
        _glue_draft_around,
        HookType.AROUND,
    )
    HOOK_REFUSAL = ""
    logger.warning("host2 plugin loaded: draft glue hook registered")
