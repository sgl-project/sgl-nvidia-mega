# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""msfp overlays: the fawx SGLang source overlay of the handoff image, as a HookRegistry hook.

The handoff baked it into SGLang's source. Here it is a hook on the call the overlay edited, registered ahead of
every msfp plugin (the overlay code sat inside the stock function, so every plugin hook wrapped it):

``attn1-fawx`` + ``attn2-fawx`` (the ``full_attn_wide`` slot's variant at ``slots.FAWXM_MIN_REQS`` KV heads per rank)
    Full-attention (window < 0) target-verify decode with q_len 8, FP8 KV and q, page 64 / 128 goes to the fawx
    kernel (``full_attn_wide``) instead of trtllm-gen. One AROUND hook on ``TRTLLMHAAttnBackend.target_verify_decode``
    (forward_extend's fixed-length verify decode), registered on every GB300 by ``register_fawx`` and passing through
    unless the variant runs; it reads the call's inputs from the backend's ``verify_view``. The fawx module is the
    subpackage ``fawxm``; dswa reaches it through ``fawx_module()``. Every (q heads, KV heads, page) variant the model's
    full layers can call is built by ``build`` (the Muse Spark build, before any graph capture). The smallest request
    count served: ``slots.FAWXM_MIN_REQS``.
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/layers/attention/trtllm_mha_backend.py": (
        "target_verify_decode",
        "verify_view",
        "TRTLLMHAVerifyView",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}
# The names that land with sglang PR <S19a>
SGLANG_REQUIRES = {
    "srt/layers/attention/trtllm_mha_backend.py:target_verify_decode": "sglang PR <S19a>",
    "srt/layers/attention/trtllm_mha_backend.py:verify_view": "sglang PR <S19a>",
    "srt/layers/attention/trtllm_mha_backend.py:TRTLLMHAVerifyView": "sglang PR <S19a>",
}


logger = logging.getLogger(__name__)

_MHA = "sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend"


# ------------------------------------------------------------------------------------------- attn1-fawx + attn2-fawx
_ATTN1 = {
    "mod": None,
    "logged": set(),
    "preloaded": set(),
}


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
    """The fawx module once the build loaded it (dswa arms its gate slot on it), else None."""
    return _ATTN1["mod"]


def _is_full(attn) -> bool:
    return attn.sliding_window_size is None or attn.sliding_window_size < 0


def build(model) -> None:
    """Load fawx and build every variant the model's full-attention layers can call (every TP rank, before capture)."""
    import torch

    from sgl_nvidia_mega.muse_spark.sm103 import msfp
    from sgl_nvidia_mega.muse_spark.sm103.msfp.fawxm import fawx

    page = msfp.facts().page_size
    device = torch.device("cuda", torch.cuda.current_device())
    shapes = {
        (layer.self_attn.attn.tp_q_head_num, layer.self_attn.attn.tp_k_head_num)
        for layer in model.model.language_model.layers
        if _is_full(layer.self_attn.attn)
    }
    for hq, hkv in sorted(shapes):
        if _fawx_serves(hkv) and fawx.supported(hq, hkv, fawx.HEAD_DIM, page):
            fawx.preload(hq, hkv, device, page=page)
            _ATTN1["preloaded"].add((device.index, hq, hkv, page))
    if _ATTN1["preloaded"]:
        _ATTN1["mod"] = fawx
        logger.warning(
            "ATTN-1 fawx: built %s (attn2fx pages %s)",
            sorted(_ATTN1["preloaded"]),
            fawx.PAGES,
        )


def _attn1_fawx_verify(
    self, q, layer, forward_batch, page_table, bmm1_scale, bmm2_scale, sinks
):
    """The overlay's ``TRTLLMHAAttnBackend._attn1_fawx_verify``: fawx output, or None (stock path)."""
    import torch

    if not forward_batch.forward_mode.is_target_verify() or not _is_full(layer):
        return None
    hkv = layer.tp_k_head_num
    if not _fawx_serves(hkv):
        return None
    view = self.verify_view(layer, forward_batch)
    if (
        view is None
        or view.uses_native_fp4
        or sinks is not None
        or view.is_xqa_impl
        or view.page_size not in (64, 128)
        or view.kv_dtype != torch.float8_e4m3fn
        or q.dtype != torch.float8_e4m3fn
        or view.out_dtype != torch.bfloat16
        or view.max_seq_len_q != 8
        or not isinstance(bmm1_scale, float)
        or not isinstance(bmm2_scale, float)
    ):
        return None
    hq, hd = q.shape[-2], q.shape[-1]
    bsz = q.shape[0] // 8
    mod = _ATTN1["mod"]
    if mod is None or not mod.supported(hq, hkv, hd, view.page_size):
        return None
    min_reqs = _fawx_min_reqs(hkv)
    if bsz < min_reqs or bsz > mod.MAX_REQUESTS:
        return None
    k_raw, v_raw = view.k_cache, view.v_cache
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
    key = (q.device.index, hq, hkv, view.page_size)
    if key not in _ATTN1["preloaded"]:
        logger.warning("ATTN-1 fawx: %s was not built; stock path", key)
        return None
    lk = (hkv, bsz, torch.cuda.is_current_stream_capturing())
    if lk not in _ATTN1["logged"] and len(_ATTN1["logged"]) < 64:
        _ATTN1["logged"].add(lk)
        logger.warning(
            "ATTN-1 fawx: engaged hq %d hkv %d bs %d capture %s page %d",
            hq,
            hkv,
            bsz,
            lk[2],
            view.page_size,
        )
    return mod.full_attn_wide(
        q,
        k_raw,
        v_raw,
        page_table,
        view.cache_seqlens,
        bmm1_scale,
        bmm2_scale,
        page=view.page_size,
    )


def _target_verify_decode_around(orig, self, q, kv_cache, layer, forward_batch, **kw):
    # forward_extend's target-verify branch passes the whole page table and no preallocated output
    if _fawx_any() and kw["out"] is None:
        o = _attn1_fawx_verify(
            self,
            q,
            layer,
            forward_batch,
            kw["page_table"],
            kw["bmm1_scale"],
            kw["bmm2_scale"],
            kw["sinks"],
        )
        if o is not None:
            return o
    return orig(self, q, kv_cache, layer, forward_batch, **kw)


# ------------------------------------------------------------------------------------------------------ register
def _fawx_any() -> bool:
    """Whether the fawx overlay may serve some call of this server (host-only; the per-call check is _fawx_serves)."""
    from sgl_nvidia_mega.muse_spark import gate
    from sgl_nvidia_mega.muse_spark.runtime import slots

    return gate.on(slots.FULL_ATTN_WIDE)


_fawx_hooks = [False]


def register_fawx() -> None:
    """Register the fawx overlay's hook (once; every GB300 process): it passes through unless the full_attn_wide
    slot's fawxm variant runs."""
    if not _fawx_hooks[0]:
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        HookRegistry.register(
            f"{_MHA}.target_verify_decode",
            _target_verify_decode_around,
            HookType.AROUND,
        )
        _fawx_hooks[0] = True
