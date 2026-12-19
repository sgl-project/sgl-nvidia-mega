# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""mintail3: the vocab-parallel DFlash verify tail (``vtails/tail.py``) at small M only (M below FlashInfer's
FilteredTopK rows, where stock top-k runs the multi-CTA radix path), on the TP group's own all-gather.

Slot ``mintail3`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``): it yields to SGLang's own verify
tail and to the dtail1 slot (the same tail, with large M). The hook registers on GB300 and passes through unless the
slot runs.

Hook:
  AROUND DFlashWorkerV2.make_verify_tail   the worker's verify tail, when SGLang builds none
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/kernel_plugins/nvidia/dflash_binding.py": ("DFlashBinding",),
    "srt/speculative/dflash_worker_v2.py": ("make_verify_tail",),
}

logger = logging.getLogger("mintail3")

# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    # dtail1 serves the same tail; the rules already turn mintail3 off where it runs (runtime/slots.py YIELDS)
    return msfp.slot_on("mintail3") and not msfp.slot_on("dtail1")


def _make_verify_tail_around(original, self):
    tail = original(self)
    if tail is not None or not _on():
        return tail
    from sglang.srt.kernel_plugins.nvidia.dflash_binding import DFlashBinding

    from ..tail import BINDING_NAMES, VerifyTail

    logger.info("mintail3: the worker's verify tail is the small-M vocab-parallel tail")
    return VerifyTail(
        DFlashBinding(self, BINDING_NAMES),
        name="mintail3",
        slot_on=_on,
        large=False,
        max_rows_large=lambda: 0,
        gather_check=False,
        direct_shard=False,
    )


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.make_verify_tail",
        _make_verify_tail_around,
        HookType.AROUND,
    )
    HOOK_REFUSAL = ""
