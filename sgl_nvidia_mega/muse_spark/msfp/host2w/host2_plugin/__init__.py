# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""host2: host-side cuts on the DFlash decode loop. Each lever moves the same device work into a CUDA graph or keeps
the same kernels on other memory: bit-exact.

H2_DRAFT_GLUE=1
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

Aux workspace (always on): a FusedKVMaterializeHelper.materialize call made under CUDA-graph capture (the DFlash
  decode aux graph, a megakernel tail that appends aux) runs on its own workspace, allocated inside the capture
  (graph-private pool) and held for the process lifetime, instead of the helper's shared workspace that a later larger
  eager extend regrows and frees (the captured graph would then write K/V rows into freed memory). Same kernels, same
  rows, same math. Each regrow of the shared workspace is logged.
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

_GLUE = os.environ.get("H2_DRAFT_GLUE", "0") not in ("", "0")
COUNTER_EVERY = 4000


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
    if not getattr(self, "is_draft_runner", False):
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


# ----------------------------------------------------------------------------------------- aux workspace
# FusedKVMaterializeHelper keeps one process-lifetime workspace (_proj/_k/_v_workspace) and regrows it (doubling) on
# an eager call with more rows. The DFlash decode aux CUDA graph (captured lazily, rows = bs * block) would capture
# materialize() with the workspace of that moment; the next larger extend regrows it and frees the captured blocks.
_WS = {"regrow": 0, "private": 0}


def _ws_ranges(h):
    out = []
    for name in ("_proj_workspace", "_k_workspace", "_v_workspace"):
        t = getattr(h, name, None)
        if t is not None:
            out.append(
                (
                    name,
                    int(t.data_ptr()),
                    int(t.data_ptr()) + t.numel() * t.element_size(),
                )
            )
    return out


def _ensure_ws_around(orig, self, total_ctx, dtype, *a, **k):
    before = _ws_ranges(self)
    cap0 = int(getattr(self, "_workspace_capacity", 0))
    out = orig(self, total_ctx, dtype, *a, **k)
    if before and before != _ws_ranges(self):
        _WS["regrow"] += 1
        logger.warning(
            "host2 auxws regrow (tp rank %s): cap %d -> %d rows=%d capturing=%s %s",
            _rank(),
            cap0,
            int(self._workspace_capacity),
            int(total_ctx),
            _capturing(),
            _WS,
        )
    return out


def _capturing():
    try:
        import torch

        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _materialize_around(orig, self, *a, **k):
    if not _capturing():
        return orig(self, *a, **k)
    # the captured call gets its own workspace, allocated inside the capture (the graph's private pool) and held for
    # the process lifetime; the eager path keeps (and may regrow) the shared one. Same kernels, same rows.
    names = (
        "_proj_workspace",
        "_k_workspace",
        "_v_workspace",
        "_workspace_capacity",
        "_workspace_dtype",
    )
    saved = tuple(getattr(self, n, None) for n in names)
    self._proj_workspace = self._k_workspace = self._v_workspace = None
    self._workspace_capacity, self._workspace_dtype = 0, None
    try:
        out = orig(self, *a, **k)
        own = (self._proj_workspace, self._k_workspace, self._v_workspace)
        if not hasattr(self, "_h2_graph_ws"):
            self._h2_graph_ws = []
        self._h2_graph_ws.append(own)
        _WS["private"] += 1
        logger.warning(
            "host2 auxws fix (tp rank %s): captured materialize on a graph-private workspace rows=%d %s",
            _rank(),
            int(self._workspace_capacity),
            [(n, hex(lo), hi - lo) for (n, lo, hi) in _ws_ranges(self)],
        )
        return out
    finally:
        for n, v in zip(names, saved):
            setattr(self, n, v)


def _iter_around(orig, self, *a, **k):
    # Pass-through: registered only so the plugin's hook list stays identical to the measured configuration.
    return orig(self, *a, **k)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    R, A = HookRegistry.register, HookType.AROUND
    DR = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner."
    R(DR + "__init__", _runner_init_around, A)
    R(
        "sglang.srt.managers.scheduler.Scheduler.increment_scheduler_iterations",
        _iter_around,
        A,
    )
    if _GLUE:
        R(
            "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend.glue_draft_metadata",
            _glue_draft_around,
            A,
        )
        R(DR + "_init_replay_attn_metadata", _init_replay_attn_around, A)
    FK = "sglang.kernels.ops.speculative.fused_kv_materialize.FusedKVMaterializeHelper."
    R(FK + "materialize", _materialize_around, A)
    R(FK + "_ensure_workspace", _ensure_ws_around, A)
    logger.warning("host2 plugin loaded: auxws_fix=True")
    logger.warning(
        "host2 plugin loaded: draft_glue=%s skip_glued_view=%s",
        _GLUE,
        os.environ.get("SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW"),
    )
