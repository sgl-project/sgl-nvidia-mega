# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot ``draft_kv_append`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``). The hook passes through
unless ``gate.on`` says the slot runs.

After every verify, SGLang's DFLASH worker writes the committed tokens' context K/V into the draft KV cache: one batched
projection and one norm + RoPE kernel for all draft layers (``FusedKVMaterializeHelper.materialize``), then
``DFlashWorkerV2.store_draft_kv_all_layers``, one prefix-valid write kernel per draft layer. This component wraps that
store and writes every layer's rows in one kernel (``csrc/draft_kv_append.cuh``): the same rows (block positions below
each request's commit length) to the same slots, as plain copies of the same bf16 rows (tests/test_draft_kv_append.py).

Engaged only for the prefix-valid path (``cache_loc_2d`` and ``commit_lens`` given, no sliding-window slots), a plain
``MHATokenToKVPool`` draft pool whose cache and store dtype equal the rows' dtype (bf16, no quantization), equal K/V row
widths, and per-layer rows that come from one workspace at a constant layer stride. Everything else runs SGLang's
store. Eager only (this region is not graph-captured). The kernel is built when the draft model finishes loading.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path

import torch

from . import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "is_arch_support_pdl",
        "load_jit",
        "make_cpp_args",
    ),
    "srt/mem_cache/memory_pool.py": (
        "MHATokenToKVPool",
        "dtype",
        "k_buffer",
        "v_buffer",
        "row_dim",
        "v_row_dim",
        "store_dtype",
        "start_layer",
    ),
    "srt/model_executor/model_runner.py": ("token_to_kv_pool",),
    "srt/layers/radix_attention.py": ("layer_id",),
    "srt/models/dflash.py": (
        "DFlashDraftModel",
        "post_load_weights",
        "layers",
        "self_attn",
        "attn",
    ),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
    "srt/speculative/dflash_worker_v2.py": (
        "DFlashWorkerV2",
        "store_draft_kv_all_layers",
        "draft_model_runner",
        "draft_model",
    ),
}


logger = logging.getLogger(__name__)

NAME = "draft_kv_append"
TARGET = (
    "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.store_draft_kv_all_layers"
)
TARGET_LOAD = "sglang.srt.models.dflash.DFlashDraftModel.post_load_weights"
_CUH = Path(__file__).resolve().parent / "csrc" / "draft_kv_append.cuh"

_tables: dict = {}
# Why the hook did not register at plugin load ("" once it did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark import gate

    return gate.on(NAME)


@functools.lru_cache(maxsize=None)
def _use_pdl() -> bool:
    from sglang.kernels.jit.utils import is_arch_support_pdl

    return bool(is_arch_support_pdl())


@functools.lru_cache(maxsize=None)
def module(pdl: bool):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(pdl)
    return load_jit(
        "muse_vr_draft_kv_append",
        *args,
        cuda_files=[str(_CUH)],
        cuda_wrappers=[("run", f"muse_vr::draft_kv_append::KvAppend<{args}>::run")],
    )


def write_all(rows, k_buffers, v_buffers, loc_2d, commit_lens):
    """``rows``: [(k, v)] per layer (bf16 [n, ...] contiguous, one workspace, constant layer stride); buffers: the
    pool's per-layer K / V tensors. Returns False (nothing written) when the layout does not qualify."""
    k0, v0 = rows[0]
    n_layers = len(rows)
    if n_layers > 1:
        stride = rows[1][0].data_ptr() - k0.data_ptr()
        for i, (k, v) in enumerate(rows):
            if (
                k.data_ptr() - k0.data_ptr() != i * stride
                or v.data_ptr() - v0.data_ptr() != i * stride
            ):
                return False
    else:
        stride = 0
    for k, v in rows:
        if (
            not (k.is_contiguous() and v.is_contiguous())
            or k.shape != k0.shape
            or k.dtype != torch.bfloat16
        ):
            return False
    key = tuple(b.data_ptr() for b in k_buffers) + tuple(
        b.data_ptr() for b in v_buffers
    )
    tab = _tables.get(key)
    if tab is None:
        dev = k0.device
        tab = (
            torch.tensor(
                [b.data_ptr() for b in k_buffers], dtype=torch.int64, device=dev
            ),
            torch.tensor(
                [b.data_ptr() for b in v_buffers], dtype=torch.int64, device=dev
            ),
        )
        _tables[key] = tab
    k2 = k0.reshape(k0.shape[0], -1)
    v2 = v0.reshape(v0.shape[0], -1)
    dst_row_bytes = k_buffers[0].stride(0) * k_buffers[0].element_size()
    if k2.shape[1] * 2 != dst_row_bytes:
        return False
    module(_use_pdl()).run(
        k2,
        v2,
        int(stride),
        tab[0],
        tab[1],
        int(dst_row_bytes),
        loc_2d,
        commit_lens,
        n_layers,
    )
    return True


def store_all(
    original,
    worker,
    *,
    layer_kv,
    cache_loc,
    cache_loc_2d,
    commit_lens,
    swa_cache_loc,
):
    """``DFlashWorkerV2.store_draft_kv_all_layers``: every layer's rows in one kernel, or SGLang's per-layer store."""
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    def stock(why: str):
        bed.count(NAME, "stock:" + why)
        return original(
            worker,
            layer_kv=layer_kv,
            cache_loc=cache_loc,
            cache_loc_2d=cache_loc_2d,
            commit_lens=commit_lens,
            swa_cache_loc=swa_cache_loc,
        )

    if cache_loc_2d is None or commit_lens is None or swa_cache_loc is not None:
        return stock(
            "call form"
        )  # the full-row store, or SGLang's own windowed draft pool
    pool = worker.draft_model_runner.token_to_kv_pool
    if (
        type(pool) is not MHATokenToKVPool
        or pool.dtype != torch.bfloat16
        or pool.store_dtype != torch.bfloat16
        or (pool.v_row_dim != pool.row_dim)
    ):
        return stock("pool")
    loc_2d = cache_loc_2d
    if loc_2d.dtype != torch.int64:
        loc_2d = loc_2d.to(torch.int64)
    lens = (
        commit_lens if commit_lens.dtype == torch.int32 else commit_lens.to(torch.int32)
    )
    loc_2d, lens = loc_2d.contiguous(), lens.contiguous()
    layers = worker.draft_model.layers
    ids = [
        layers[i].self_attn.attn.layer_id - pool.start_layer
        for i in range(len(layer_kv))
    ]
    kb = [pool.k_buffer[j] for j in ids]
    vb = [pool.v_buffer[j] for j in ids]
    if not write_all(layer_kv, kb, vb, loc_2d, lens):
        return stock("row layout")
    bed.count(NAME, f"fused:bs={loc_2d.shape[0]}")
    return None


def _build_after_load(result, *args, **kwargs):
    """The draft model finished loading: build the kernel now, never inside a step."""
    if _on():
        module(_use_pdl())
    return result


def register() -> bool:
    """The hooks register under the flag; returns False: nothing runs before the flag's build decides."""
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def hook(original, *args, **kwargs):
        if len(args) != 1 or not _on():
            return original(*args, **kwargs)
        return store_all(original, args[0], **kwargs)

    HookRegistry.register(TARGET, hook, HookType.AROUND)
    HookRegistry.register(TARGET_LOAD, _build_after_load, HookType.AFTER)
    HOOK_REFUSAL = ""
    return False
