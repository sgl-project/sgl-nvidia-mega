"""COMM-3 SGLang plugin: CustomAllReduceV2 dispatch-table fix for world 16 on SM100 (GB300 NVL72, TEP16 / TP16).

Stock w16 SM100 row: 1shot_push <= 256 KiB, then the staged multicast 2shot_pull (memcpy in, mc ld_reduce kernel with two
McBarriers, memcpy out) up to 128 MiB; 2shot_push is disabled. Measured at w16 (4 same-job d025 nodes, in-graph, max over
ranks, notes/kernels/comm_ll.md sec 8): auto vs forced 2shot_push, us
    256 KiB 11.3 -> 9.3   512 KiB 13.3-17.9 -> 9.6   1 MiB 14.2-14.4 -> 10.3-10.6   2 MiB 16.1-16.2 -> 13.0-13.4
1shot_push stays best up to 128 KiB (7.5-7.8 vs 2shot 8.8-9.2).
This plugin wraps configs.custom_all_reduce_v2.get_all_reduce_config (the HookRegistry propagates to every importer) and,
for world_size == CAR16_WORLD only, sets two_shot_push_threshold = CAR16_TWO_SHOT_PUSH_KB and lowers
one_shot_push_threshold to CAR16_ONE_SHOT_PUSH_KB, in both the graph and the eager heuristics. The push slot stays 256 KiB
(two_shot_push_slot_bytes(2 MiB, 16) = 256 KiB = the stock 1shot slot), so no workspace or other consumer changes.
Numerics: 2shot_push reduces in fp32 rank order on the owner and broadcasts the bf16 result (all ranks bit-identical),
the in-tree kernel already used by the w4/w8 SM100 rows: Q2 vs the mc 2shot_pull it replaces.

Env (read at import): CAR16=1 enables; CAR16_WORLD=16; CAR16_TWO_SHOT_PUSH_KB=2048; CAR16_ONE_SHOT_PUSH_KB=192.
Loaded through the sglang.srt.plugins entry point car16 (dist-info next to this package; PYTHONPATH=<parent>).
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("car16_plugin")

_ON = os.environ.get("CAR16", "0") == "1"
_WORLD = int(os.environ.get("CAR16_WORLD", "16"))
_TWO = int(os.environ.get("CAR16_TWO_SHOT_PUSH_KB", "2048")) * 1024
_ONE = int(os.environ.get("CAR16_ONE_SHOT_PUSH_KB", "192")) * 1024
_logged = set()


def _fix(h):
    return h._replace(two_shot_push_threshold=max(h.two_shot_push_threshold, _TWO),
                      one_shot_push_threshold=min(h.one_shot_push_threshold, _ONE))


def _cfg_around(original_fn, world_size, *args, **kwargs):
    cfg = original_fn(world_size, *args, **kwargs)
    if world_size != _WORLD:
        return cfg
    import torch
    if torch.version.hip or torch.cuda.get_device_capability()[0] != 10:
        return cfg
    new = cfg._replace(graph=_fix(cfg.graph), eager=_fix(cfg.eager))
    if world_size not in _logged:
        _logged.add(world_size)
        logger.warning("car16: CA v2 w%d table ENABLED graph 1shot_push<=%d 2shot_push<=%d (was %d/%d)", world_size,
                       new.graph.one_shot_push_threshold, new.graph.two_shot_push_threshold,
                       cfg.graph.one_shot_push_threshold, cfg.graph.two_shot_push_threshold)
    return new


def register():
    if not _ON:
        logger.info("car16: CAR16!=1, plugin inert")
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register("sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2.get_all_reduce_config",
                          _cfg_around, HookType.AROUND)
    logger.warning("car16: hook registered (world %d, 1shot_push<=%d, 2shot_push<=%d)", _WORLD, _ONE, _TWO)
