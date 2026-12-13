# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""mkb_plugin: early L2 prefetch of the next layer's qkv weights during the MoE finalize all-reduce at TP8 verify.

After the MoE finalize + AR of layer L, the served chain is post GEMM (W_post(L) rank slice) -> AG-norm-residual
(128 CTAs) -> qkv GEMM of layer L+1 (W_qkv). The qkv kernel's CTAs need the whole SM's SMEM, so they cannot co-reside
with the AG-norm CTAs, start only when AG-norm exits and then stream the qkv weights from DRAM. HBM is idle during the
finalize AR.

Mechanism: at layer L's fused finalize + AR call (FusedPostExpertNormWeightedSumTRTLLM.forward_cute_dsl with an AR
workspace) a side stream forks from the main stream (its dependency is the expert stage's last kernel, so the prefetch
runs under the finalize AR, after the expert weight stream) and issues SGLang's l2_prefetch
(cp.async.bulk.prefetch.L2, `kernels/jit/csrc/speculative/l2_prefetch.cuh`) over W_qkv(L+1). The side stream joins
the main stream once, after MuseSpark1xModel.forward. A prefetch is a hint with no data effect: bitwise identical to
the stock step.

The prefetch engages for verify rows M in [PF_MIN_ROWS, PF_MAX_ROWS]; each table entry prefetches PF_CHUNK_BYTES
(the prefetch kernel runs ceil(entries / 256) CTAs).

Slot ``mkb`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``): the hooks register on every GB300; the
tables are built at load only when the slot runs, and the forward hooks
pass through while no table is built.
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/speculative/l2_prefetch.py": (
        "build_l2_prefetch_table",
        "l2_prefetch",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/runtime_context.py": ("get_parallel",),
}


logger = logging.getLogger("mkb_plugin")

# rows M that engage the prefetch (B3-8 at DFlash 8 verify tokens)
PF_MIN_ROWS = 17
PF_MAX_ROWS = 64
# bytes per prefetch instruction (table entry)
PF_CHUNK_BYTES = 4096


class _State:
    def __init__(self):
        self.tabs = {}  # moe layer_idx -> int64 [n, 2] device table over the next layer's W_qkv
        # moe layer_idx -> table over the layer's W_post rank slice: built at load and never issued; kept resident
        # because the served configuration sized its KV cache with these tables allocated
        self.post_tabs = {}
        self.cur = None  # layer_idx of the MoE forward in flight (host)
        self.side = None  # side stream
        self.forked = False  # a fork happened in this model forward (join owed)
        self.eng = set()  # (M, capturing) logged


_S = _State()
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("mkb")


def _build(model):
    import torch
    from sglang.kernels.ops.speculative.l2_prefetch import build_l2_prefetch_table
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    world, rank = tp.world_size, tp.rank_in_group
    layers = list(model.model.language_model.layers)
    nbytes = 0
    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if (
            not getattr(layer, "is_moe_layer", False)
            or getattr(mlp, "post_expert_proj", None) is None
        ):
            continue
        idx = getattr(mlp, "layer_idx", layer.layer_idx)
        wp = mlp.post_expert_proj.weight
        n_local = wp.shape[0] // world
        wps = wp[rank * n_local : (rank + 1) * n_local]
        if not wps.is_contiguous():
            logger.warning("mkb: layer %s post slice not contiguous: skipped", idx)
            continue
        _S.post_tabs[idx] = build_l2_prefetch_table([wps], chunk_bytes=PF_CHUNK_BYTES)
        if i + 1 < len(layers):
            wq = layers[i + 1].self_attn.qkv_proj.weight
            _S.tabs[idx] = build_l2_prefetch_table([wq], chunk_bytes=PF_CHUNK_BYTES)
            nbytes += wq.numel() * wq.element_size()
    _S.side = torch.cuda.Stream()
    logger.warning(
        "mkb plugin: %d qkv prefetch tables (%.1f MB per step), chunk %d, rank %d/%d",
        len(_S.tabs),
        nbytes / 1e6,
        PF_CHUNK_BYTES,
        rank,
        world,
    )


def _post_load_after(result, self, *args, **kwargs):
    if not _on():
        return result
    try:
        _build(self)
    except Exception:
        logger.exception("mkb: build failed; prefetch disabled")
        _S.tabs.clear()
    return result


def _moe_forward_around(original, self, hidden_states, *args, **kwargs):
    if not _S.tabs:
        return original(self, hidden_states, *args, **kwargs)
    prev = _S.cur
    _S.cur = getattr(self, "layer_idx", None)
    try:
        return original(self, hidden_states, *args, **kwargs)
    finally:
        _S.cur = prev


def _finalize_around(original, self, gemm2_output, *args, **kwargs):
    if _S.tabs and kwargs.get("ar_workspace") is not None and _S.cur is not None:
        out = args[3] if len(args) > 3 else kwargs.get("output")
        M = int(out.shape[0]) if out is not None else -1
        tab = _S.tabs.get(_S.cur)
        if PF_MIN_ROWS <= M <= PF_MAX_ROWS and tab is not None:
            import torch
            from sglang.kernels.ops.speculative.l2_prefetch import l2_prefetch

            main = torch.cuda.current_stream()
            _S.side.wait_stream(main)
            with torch.cuda.stream(_S.side):
                l2_prefetch(tab)
            _S.forked = True
            key = (M, torch.cuda.is_current_stream_capturing())
            if key not in _S.eng:
                _S.eng.add(key)
                logger.warning(
                    "mkb: prefetch engaged at M=%d (capture=%s) layer %s what qkv chunk %d (%d CTAs)",
                    M,
                    key[1],
                    _S.cur,
                    PF_CHUNK_BYTES,
                    (tab.shape[0] + 255) // 256,
                )
    return original(self, gemm2_output, *args, **kwargs)


def _model_forward_around(original, self, *args, **kwargs):
    if not _S.tabs:
        return original(self, *args, **kwargs)
    _S.forked = False
    try:
        return original(self, *args, **kwargs)
    finally:
        if _S.forked:
            import torch

            torch.cuda.current_stream().wait_stream(_S.side)
            _S.forked = False


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSparkTextForCausalLM.post_load_weights",
        _post_load_after,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xMoE.forward",
        _moe_forward_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce.FusedPostExpertNormWeightedSumTRTLLM.forward_cute_dsl",
        _finalize_around,
        HookType.AROUND,
    )  # noqa: E501 one literal: launcher static hook scan
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xModel.forward",
        _model_forward_around,
        HookType.AROUND,
    )
    HOOK_REFUSAL = ""
    logger.warning(
        "mkb plugin loaded: qkv L2 prefetch at M %d..%d, chunk %d",
        PF_MIN_ROWS,
        PF_MAX_ROWS,
        PF_CHUNK_BYTES,
    )
