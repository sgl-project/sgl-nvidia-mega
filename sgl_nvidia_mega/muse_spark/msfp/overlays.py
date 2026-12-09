# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""msfp overlays: the four SGLang source overlays of the handoff image, as HookRegistry hooks.

The handoff baked these into SGLang's source; each stayed off (stock) unless its setting was given. Here each one is
a hook on the function the overlay edited, registered ahead of every msfp plugin (the overlay code sat inside the
stock function, so every plugin hook wrapped it):

``attn1-fawx`` + ``attn2-fawx`` (``ATTN1_FAWX=1``)
    Full-attention (window < 0) target-verify decode with q_len 8, FP8 KV and q, page 64 / 128 goes to the fawx
    kernel (``full_attn_wide``) instead of trtllm-gen. Two AROUND hooks: ``TRTLLMHAAttnBackend.forward_extend``
    records (backend, layer, forward_batch) for the call; ``_run_fixed_q_len_decode`` takes the target-verify
    branch's call (the overlay's ``elif`` sat right before it, after the ragged-verify branch). The fawx module is
    ``MUSE_VR_FAWX=<subpackage>`` under this package (``fawxm``, ``fawx2``); it is registered as
    ``sys.modules["attn1_fawx"]`` (dswa arms its gate slot through that name). ``ATTN1_FAWX_MIN_REQS`` sets the
    smallest request count served (unset: the per-KV-head-count table ``_ATTN1_MIN_REQS``).
``pfk-megamoe-nvfp4-tiles`` (always on with msfp)
    NVFP4 MegaMoE prefill: replace the heuristic's BLOCK_M 240 tile (``PFK_NVFP4_MEGAMOE_TILES``, default
    ``2,192,32,128,2``), or force it at >= ``PFK_NVFP4_MEGAMOE_TILES_MIN_N`` rows/rank. AROUND ``_tile_override``.
``kvpool5-agev`` (``SGLANG_K5_AG_EVENTS=1``)
    The SP cuBLAS all-gather GEMM orders its peer copies and GEMMs with CUDA events instead of stream memops.
    AROUND ``_all_gather_matmul_cublas``.
"""

from __future__ import annotations

import logging
import os
import sys
import threading

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/layers/muse_spark/muse_spark_megamoe.py": (
        "_TILES_ENV",
        "_heuristic_block_m",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger(__name__)

_MHA = "sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend"
_MEGAMOE = "sglang.srt.layers.muse_spark.muse_spark_megamoe"
_SPGEMM = "sglang.kernels.ops.communication.sp_collective_gemm"

FAWX_SWITCH = "ATTN1_FAWX"
FAWX_PKG = "MUSE_VR_FAWX"


# ------------------------------------------------------------------------------------------- attn1-fawx + attn2-fawx
_ATTN1 = {"mod": None, "failed": False, "logged": set(), "preloaded": set()}
_ATTN1_MIN_REQS = {16: 1, 8: 1, 4: 2, 2: 4, 1: 1}
_call = threading.local()


def _fawx_path() -> str:
    pkg = os.environ.get(FAWX_PKG, "").strip()
    if not pkg:
        raise RuntimeError(f"{FAWX_PKG} names no fawx subpackage")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), pkg, "fawx.py")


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
    mod = _attn1_fawx_mod()
    if mod is None or not mod.supported(hq, hkv, hd, self.page_size):
        return None
    min_reqs = int(os.environ.get("ATTN1_FAWX_MIN_REQS", "0")) or _ATTN1_MIN_REQS.get(
        hkv, 1
    )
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


# --------------------------------------------------------------------------------------- pfk-megamoe-nvfp4-tiles
def _tile_override_around(orig, buf, num_tokens):
    import sglang.srt.layers.muse_spark.muse_spark_megamoe as mm

    if buf.mma_type != "nvfp4xnvfp4" or os.environ.get(mm._TILES_ENV):
        return orig(buf, num_tokens)
    tiles = os.environ.get("PFK_NVFP4_MEGAMOE_TILES", "2,192,32,128,2")
    # optional floor on rows/rank at which the override tile is forced regardless of the heuristic
    min_n = int(os.environ.get("PFK_NVFP4_MEGAMOE_TILES_MIN_N", "0") or 0)
    if min_n and num_tokens >= min_n:
        return tiles
    block_m = mm._heuristic_block_m(
        buf.group.size(),
        buf.num_experts,
        buf.num_max_tokens_per_rank,
        num_tokens,
        buf.num_topk,
        buf.mma_type,
    )
    return tiles if block_m == 240 else None


# ------------------------------------------------------------------------------------------------- kvpool5-agev
_k5_ag_logged = False


def _all_gather_matmul_cublas_around(orig, local, weight, ws, rank, rows, out):
    """1207 ``_all_gather_matmul_cublas`` with the overlay's event ordering in place of the stream memops."""
    import cuda.bindings.driver as cuda
    import torch

    global _k5_ag_logged
    if not _k5_ag_logged:
        _k5_ag_logged = True
        print(
            f"KVPOOL-5 agev: ENABLED (SP cuBLAS all-gather ordered by events) rank={rank}",
            file=sys.stderr,
            flush=True,
        )
    padded, k = local.shape
    gathered = ws.gathered[: padded * ws.world]
    main = torch.cuda.current_stream()
    ws.handle.barrier(channel=0)
    ws.storage[:padded].copy_(local)
    ws.flags.zero_()
    ws.handle.barrier(channel=0)
    ws.copy_stream.wait_stream(main)
    size = padded * k * local.element_size()
    peer_events = getattr(ws, "_k5_peer_events", None)
    if peer_events is None:
        peer_events = [torch.cuda.Event() for _ in range(ws.world)]
        ws._k5_peer_events = peer_events
    with torch.cuda.stream(ws.copy_stream):
        stream = cuda.CUstream(ws.copy_stream.cuda_stream)
        for step in range(1, ws.world):
            peer = (rank + step) % ws.world
            (status,) = cuda.cuMemcpyDtoDAsync(
                gathered.data_ptr() + peer * size,
                ws.handle.buffer_ptrs[peer],
                size,
                stream,
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"SP cuBLAS peer copy failed: {status}")
            peer_events[peer].record(ws.copy_stream)
    weight_t = weight.t()
    for step in range(ws.world):
        peer = (rank + step) % ws.world
        if step:
            main.wait_event(peer_events[peer])
        torch.mm(
            ws.storage[:rows]
            if step == 0
            else gathered[peer * padded : peer * padded + rows],
            weight_t,
            out=out[peer * rows : (peer + 1) * rows],
        )
    main.wait_stream(ws.copy_stream)


# ------------------------------------------------------------------------------------------------------ register
def register() -> list[str]:
    """Register the overlays their settings ask for; returns their names."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    done = []
    if os.environ.get(FAWX_SWITCH, "0") == "1":
        HookRegistry.register(
            f"{_MHA}.forward_extend", _forward_extend_around, HookType.AROUND
        )
        HookRegistry.register(
            f"{_MHA}._run_fixed_q_len_decode",
            _fixed_q_len_decode_around,
            HookType.AROUND,
        )
        done.append("attn1-fawx+attn2-fawx")
    HookRegistry.register(
        f"{_MEGAMOE}._tile_override", _tile_override_around, HookType.AROUND
    )
    done.append("pfk-megamoe-nvfp4-tiles")
    if os.environ.get("SGLANG_K5_AG_EVENTS", "0") not in ("", "0"):
        HookRegistry.register(
            f"{_SPGEMM}._all_gather_matmul_cublas",
            _all_gather_matmul_cublas_around,
            HookType.AROUND,
        )
        done.append("kvpool5-agev")
    return done
