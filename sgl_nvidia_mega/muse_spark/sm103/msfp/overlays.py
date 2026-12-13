# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""msfp overlays: the fawx SGLang source overlay of the handoff image, as HookRegistry hooks.

The handoff baked it into SGLang's source. Here it is a hook on the function the overlay edited, registered ahead of
every msfp plugin (the overlay code sat inside the stock function, so every plugin hook wrapped it):

``attn1-fawx`` + ``attn2-fawx`` (the ``full_attn_wide`` slot's variant at ``slots.FAWXM_MIN_REQS`` KV heads per rank)
    Full-attention (window < 0) target-verify decode with q_len 8, FP8 KV and q, page 64 / 128 goes to the fawx
    kernel (``full_attn_wide``) instead of trtllm-gen. Two AROUND hooks, registered on every GB300 by
    ``register_fawx`` and passing through unless the variant runs: ``TRTLLMHAAttnBackend.forward_extend`` records
    (backend, layer, forward_batch) for the call; ``_run_fixed_q_len_decode`` takes the target-verify branch's call
    (the overlay's ``elif`` sat right before it, after the ragged-verify branch). The fawx module is the subpackage
    ``fawxm``; dswa reaches it through ``fawx_module()``. The smallest request count served: ``slots.FAWXM_MIN_REQS``.
"""

from __future__ import annotations

import logging
import os
import sys
import threading

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger(__name__)

_MHA = "sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend"


# ------------------------------------------------------------------------------------------- attn1-fawx + attn2-fawx
_ATTN1 = {
    "mod": None,
    "failed": False,
    "logged": set(),
    "preloaded": set(),
}
_call = threading.local()


# The fawx subpackage the full_attn_wide slot runs
FAWX_PKG = "fawxm"


def _fawx_serves(hkv: int) -> bool:
    """Whether the fawx overlay serves this call's layer: the full_attn_wide slot runs and its fawxm variant covers
    ``hkv`` KV heads per rank (the persistent component kernel serves the others)."""
    from sgl_nvidia_mega.muse_spark import gate
    from sgl_nvidia_mega.muse_spark.runtime import slots

    return gate.on(slots.FULL_ATTN_WIDE) and hkv in slots.FAWXM_MIN_REQS


def _fawx_min_reqs(hkv: int) -> int:
    from sgl_nvidia_mega.muse_spark.runtime import slots

    return slots.FAWXM_MIN_REQS[hkv]


def fawx_module():
    """The fawx module once the overlay loaded it (dswa arms its gate slot on it), else None."""
    return _ATTN1["mod"]


def _fawx_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), FAWX_PKG, "fawx.py")


def _attn1_fawx_mod():
    if _ATTN1["mod"] is None and not _ATTN1["failed"]:
        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location("attn1_fawx", _fawx_path())
            mod = importlib.util.module_from_spec(spec)
            sys.modules["attn1_fawx"] = mod
            spec.loader.exec_module(mod)
            _ATTN1["mod"] = mod
            logger.warning(
                "ATTN-1 fawx: loaded %s (attn2fx pages %s)", spec.origin, mod.PAGES
            )
        except Exception as e:  # never break serving: fall back to the stock kernel
            _ATTN1["failed"] = True
            sys.modules.pop("attn1_fawx", None)
            logger.warning("ATTN-1 fawx: load failed (%s); stock trtllm-gen path", e)
    return _ATTN1["mod"]


def _attn1_fawx_verify(
    self,
    q,
    layer,
    forward_batch,
    page_table,
    bmm1_scale,
    bmm2_scale,
    attention_sink,
    uses_native_fp4,
):
    """The overlay's ``TRTLLMHAAttnBackend._attn1_fawx_verify``: fawx output, or None (stock path)."""
    import torch

    window = layer.sliding_window_size
    if (
        not forward_batch.forward_mode.is_target_verify()
        or (window is not None and window >= 0)
        or uses_native_fp4
        or attention_sink is not None
        or self.is_xqa_impl
        or self.page_size not in (64, 128)
        or self.data_type != torch.float8_e4m3fn
        or q.dtype != torch.float8_e4m3fn
        or self.q_data_type != torch.bfloat16
        or self.forward_metadata.max_seq_len_q != 8
        or not isinstance(bmm1_scale, float)
        or not isinstance(bmm2_scale, float)
    ):
        return None
    hq, hd = q.shape[-2], q.shape[-1]
    hkv = layer.tp_k_head_num
    bsz = q.shape[0] // 8
    if not _fawx_serves(hkv):
        return None
    mod = _attn1_fawx_mod()
    if mod is None or not mod.supported(hq, hkv, hd, self.page_size):
        return None
    min_reqs = _fawx_min_reqs(hkv)
    if bsz < min_reqs or bsz > mod.MAX_REQUESTS:
        return None
    k_raw, v_raw = self.kv_layers.read(layer.layer_id).kv()
    if k_raw.dim() == 3:
        k_raw = k_raw.view(k_raw.shape[0], -1)
        v_raw = v_raw.view(v_raw.shape[0], -1)
    if (
        k_raw.dim() != 2
        or k_raw.shape[1] != hkv * hd
        or not k_raw.is_contiguous()
        or not v_raw.is_contiguous()
        or k_raw.dtype != torch.float8_e4m3fn
    ):
        return None
    key = (q.device.index, hq, hkv, self.page_size)
    if key not in _ATTN1["preloaded"]:
        if torch.cuda.is_current_stream_capturing():
            logger.warning(
                "ATTN-1 fawx: first call inside graph capture (%s); stock path for this graph",
                key,
            )
            return None
        mod.preload(hq, hkv, q.device, page=self.page_size)
        _ATTN1["preloaded"].add(key)
    lk = (hkv, bsz, torch.cuda.is_current_stream_capturing())
    if lk not in _ATTN1["logged"] and len(_ATTN1["logged"]) < 64:
        _ATTN1["logged"].add(lk)
        logger.warning(
            "ATTN-1 fawx: engaged hq %d hkv %d bs %d capture %s page %d",
            hq,
            hkv,
            bsz,
            lk[2],
            self.page_size,
        )
    return mod.full_attn_wide(
        q,
        k_raw,
        v_raw,
        page_table,
        self.forward_metadata.cache_seqlens_int32,
        bmm1_scale,
        bmm2_scale,
        page=self.page_size,
    )


def _forward_extend_around(orig, self, *args, **kwargs):
    # forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs)
    if not _fawx_any():
        return orig(self, *args, **kwargs)
    layer = args[3] if len(args) > 3 else kwargs.get("layer")
    forward_batch = args[4] if len(args) > 4 else kwargs.get("forward_batch")
    prev = getattr(_call, "ctx", None)
    _call.ctx = (self, layer, forward_batch)
    try:
        return orig(self, *args, **kwargs)
    finally:
        _call.ctx = prev


def _fixed_q_len_decode_around(
    orig, self, query, kv_cache, block_tables, seq_lens, **kw
):
    ctx = getattr(_call, "ctx", None)
    # Only forward_extend's target-verify ``else`` branch: whole page table, whole seq-lens tensor, q_len 8 (the
    # prefill tail call passes slices; forward_decode never sets the context).
    if (
        ctx is not None
        and ctx[0] is self
        and ctx[1] is not None
        and ctx[2] is not None
        and kw.get("q_len_per_req") == 8
        and seq_lens is self.forward_metadata.cache_seqlens_int32
        and kw.get("out") is None
    ):
        _, layer, forward_batch = ctx
        o = _attn1_fawx_verify(
            self,
            query,
            layer,
            forward_batch,
            block_tables,
            kw.get("bmm1_scale"),
            kw.get("bmm2_scale"),
            kw.get("sinks"),
            kw.get("kv_cache_sf") is not None,
        )
        if o is not None:
            return o
    return orig(self, query, kv_cache, block_tables, seq_lens, **kw)


# ------------------------------------------------------------------------------------------------------ register
def _fawx_any() -> bool:
    """Whether the fawx overlay may serve some call of this server (host-only; the per-call check is _fawx_serves)."""
    from sgl_nvidia_mega.muse_spark import gate
    from sgl_nvidia_mega.muse_spark.runtime import slots

    return gate.on(slots.FULL_ATTN_WIDE)


_fawx_hooks = [False]


def register_fawx() -> None:
    """Register the fawx overlay's two hooks (once; every GB300 process): they pass through unless the full_attn_wide
    slot's fawxm variant runs."""
    if not _fawx_hooks[0]:
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        HookRegistry.register(
            f"{_MHA}.forward_extend", _forward_extend_around, HookType.AROUND
        )
        HookRegistry.register(
            f"{_MHA}._run_fixed_q_len_decode",
            _fixed_q_len_decode_around,
            HookType.AROUND,
        )
        _fawx_hooks[0] = True
