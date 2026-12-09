# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""car16: CustomAllReduceV2 dispatch-table fix for world 16 on SM100 (GB300 NVL72, TEP16 / TP16).

The stock w16 SM100 row runs 1shot_push up to 256 KiB, then the staged multicast 2shot_pull (memcpy in, mc ld_reduce
kernel with two McBarriers, memcpy out) up to 128 MiB, with 2shot_push disabled. At w16, 2shot_push is faster than
2shot_pull from 256 KiB to 2 MiB, and 1shot_push stays faster than 2shot_push up to 128 KiB.

This plugin wraps configs.custom_all_reduce_v2.get_all_reduce_config (the HookRegistry propagates to every importer)
and, for world_size == WORLD only, raises two_shot_push_threshold to TWO_SHOT_PUSH_BYTES and lowers
one_shot_push_threshold to ONE_SHOT_PUSH_BYTES, in both the graph and the eager heuristics. The push slot stays
256 KiB (two_shot_push_slot_bytes(2 MiB, 16) = 256 KiB = the stock 1shot slot), so no workspace or other consumer
changes. Numerics: 2shot_push reduces in fp32 rank order on the owner and broadcasts the bf16 result (all ranks
bit-identical), the in-tree kernel the w4 / w8 SM100 rows already use; it changes the accumulation order against the
mc 2shot_pull it replaces.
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


logger = logging.getLogger("car16_plugin")

WORLD = 16
TWO_SHOT_PUSH_BYTES = 2048 * 1024
ONE_SHOT_PUSH_BYTES = 192 * 1024
_logged = set()


def _fix(h):
    return h._replace(
        two_shot_push_threshold=max(h.two_shot_push_threshold, TWO_SHOT_PUSH_BYTES),
        one_shot_push_threshold=min(h.one_shot_push_threshold, ONE_SHOT_PUSH_BYTES),
    )


def _cfg_around(original_fn, world_size, *args, **kwargs):
    cfg = original_fn(world_size, *args, **kwargs)
    if world_size != WORLD:
        return cfg
    import torch

    if torch.version.hip or torch.cuda.get_device_capability()[0] != 10:
        return cfg
    new = cfg._replace(graph=_fix(cfg.graph), eager=_fix(cfg.eager))
    if world_size not in _logged:
        _logged.add(world_size)
        logger.warning(
            "car16: CA v2 w%d table ENABLED graph 1shot_push<=%d 2shot_push<=%d (was %d/%d)",
            world_size,
            new.graph.one_shot_push_threshold,
            new.graph.two_shot_push_threshold,
            cfg.graph.one_shot_push_threshold,
            cfg.graph.two_shot_push_threshold,
        )
    return new


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2.get_all_reduce_config",
        _cfg_around,
        HookType.AROUND,
    )
    logger.warning(
        "car16: hook registered (world %d, 1shot_push<=%d, 2shot_push<=%d)",
        WORLD,
        ONE_SHOT_PUSH_BYTES,
        TWO_SHOT_PUSH_BYTES,
    )
