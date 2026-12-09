"""MKB-1/MKB-2 mkb_plugin (SGLang 1119 / 6b374a55): MK-B rung L1, early L2 prefetch of the post-side weights at TP8 verify.

RELEASE mkb_v3 (MKB-2 12-04): mkb_v2 behaviour unchanged when the env is set explicitly; only the defaults move to the
shipped PFq config (qkv-only, 4 KiB chunks, M >= 24, i.e. B3-8 at DFLASH 8) and the finalize hook target is one string
literal, so the launcher's static hook scan lists it. Shipped evidence: notes/kernels/mkb1.md s6 + mkb2.md s1.

Why (MKB-1 S8v3 decomposition, notes/kernels/mkb1.md): after the MoE finalize + AR of layer L, the served chain is
post GEMM (W_post(L) rank slice [1024, 4096]) -> AG-norm-residual (128 CTAs) -> qkv GEMM of layer L+1 (W_qkv [2304, 8192]).
The qkv kernel's CTAs need the whole SM's SMEM, so they cannot co-reside with the AG-norm CTAs, start only when AG-norm
exits and then stream 37.7 MB of weights from DRAM (8.2 us exposed after AG end at B4). HBM is idle during the
finalize AR (network / skew bound, ~7 us).

Mechanism: at layer L's fused finalize + AR call (FusedPostExpertNormWeightedSumTRTLLM.forward_cute_dsl with an AR
workspace) a side stream forks from the main stream (its dependency is the expert stage's last kernel, so the prefetch
runs under the finalize AR, after the expert weight stream) and issues sglang's l2_prefetch (cp.async.bulk.prefetch.L2,
`kernels/jit/csrc/speculative/l2_prefetch.cuh`) over W_post(L) slice + W_qkv(L+1). The side stream joins the main
stream once, after MuseSpark1xModel.forward. A prefetch is a hint with no data effect: Q1 (bitwise by construction).

  MKB_PLG=1        load (DEFAULT 1 in v3; 0 = register nothing): build per-layer prefetch tables at post_load_weights
  MKB_PF=1         engage (DEFAULT 1 in v3; read at call time, so mab twins A/B it in one server; 0 = off)
  MKB_PF_WHAT=qkv  which weights (DEFAULT qkv in v3, was post,qkv; read at call time)
  MKB_PF_MIN=17 / MKB_PF_MAX=64   rows M that engage (DEFAULT 17 in v3, was 9: B3-8 at DFLASH 8; read at call time)
  MKB_PF_CHUNKS=4096[,1024,16384]   (DEFAULT 4096) tables built at load, one per chunk size (bytes per prefetch instruction; the
                   prefetch kernel runs ceil(chunks / 256) CTAs, so smaller chunks = more issuing SMs)
  MKB_PF_CHUNK=<one of MKB_PF_CHUNKS>   table used (read at call time, default the first)
(v2, 12-04 01:4x: v1 had one table at MKB_PF_CHUNK; P1c showed the 4 KiB qkv table issues at ~3.7 TB/s on 36 CTAs
and lands in the AG-norm window.)
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("mkb_plugin")

RELEASE = "mkb_v3"
# shipped PFq config (MKB-1 gate (b) runs 1-3 + MKB-2 release replicate); every knob still reads the env first
_DEF = {"MKB_PLG": "1", "MKB_PF": "1", "MKB_PF_WHAT": "qkv", "MKB_PF_CHUNKS": "4096", "MKB_PF_MIN": "17",
        "MKB_PF_MAX": "64"}


def _env(name):
    return os.environ.get(name, _DEF.get(name, ""))


def _on(name):
    return _env(name) not in ("", "0")


class _State:
    def __init__(self):
        self.tabs = {}        # (moe layer_idx, what) -> int64 [n, 2] device table
        self.cur = None       # layer_idx of the MoE forward in flight (host)
        self.side = None      # side stream
        self.forked = False   # a fork happened in this model forward (join owed)
        self.eng = set()      # (layer, M, capturing) logged
        self.n_skip = 0
        self.chunk0 = 4096


_S = _State()


def _build(model):
    import torch
    from sglang.kernels.ops.speculative.l2_prefetch import build_l2_prefetch_table
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    world, rank = tp.world_size, tp.rank_in_group
    chunks = [int(c) for c in (os.environ.get("MKB_PF_CHUNKS") or os.environ.get("MKB_PF_CHUNK") or _DEF["MKB_PF_CHUNKS"]).split(",") if c]
    _S.chunk0 = chunks[0]
    layers = list(model.model.language_model.layers)
    nb = {"post": 0, "qkv": 0}
    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if not getattr(layer, "is_moe_layer", False) or getattr(mlp, "post_expert_proj", None) is None:
            continue
        idx = getattr(mlp, "layer_idx", layer.layer_idx)
        wp = mlp.post_expert_proj.weight
        n_local = wp.shape[0] // world
        wps = wp[rank * n_local:(rank + 1) * n_local]
        if not wps.is_contiguous():
            logger.warning("mkb: layer %s post slice not contiguous: skipped", idx)
            continue
        for chunk in chunks:
            _S.tabs[(idx, "post", chunk)] = build_l2_prefetch_table([wps], chunk_bytes=chunk)
        nb["post"] += wps.numel() * wps.element_size()
        if i + 1 < len(layers):
            wq = layers[i + 1].self_attn.qkv_proj.weight
            for chunk in chunks:
                _S.tabs[(idx, "qkv", chunk)] = build_l2_prefetch_table([wq], chunk_bytes=chunk)
            nb["qkv"] += wq.numel() * wq.element_size()
    _S.side = torch.cuda.Stream()
    logger.warning("mkb plugin: %d post / %d qkv prefetch tables (%.1f / %.1f MB per step), chunks %s, rank %d/%d",
                   sum(1 for k in _S.tabs if k[1] == "post" and k[2] == chunks[0]),
                   sum(1 for k in _S.tabs if k[1] == "qkv" and k[2] == chunks[0]),
                   nb["post"] / 1e6, nb["qkv"] / 1e6, ",".join(map(str, chunks)), rank, world)


def _post_load_after(result, self, *args, **kwargs):
    try:
        _build(self)
    except Exception:
        logger.exception("mkb: build failed; prefetch disabled")
        _S.tabs.clear()
    return result


def _moe_forward_around(original, self, hidden_states, *args, **kwargs):
    prev = _S.cur
    _S.cur = getattr(self, "layer_idx", None)
    try:
        return original(self, hidden_states, *args, **kwargs)
    finally:
        _S.cur = prev


def _finalize_around(original, self, gemm2_output, *args, **kwargs):
    if _S.tabs and _on("MKB_PF") and kwargs.get("ar_workspace") is not None and _S.cur is not None:
        out = args[3] if len(args) > 3 else kwargs.get("output")
        M = int(out.shape[0]) if out is not None else -1
        if int(_env("MKB_PF_MIN")) <= M <= int(_env("MKB_PF_MAX")):
            import torch
            from sglang.kernels.ops.speculative.l2_prefetch import l2_prefetch

            what = [w for w in _env("MKB_PF_WHAT").split(",") if w]
            ch = int(os.environ.get("MKB_PF_CHUNK", "0") or 0) or _S.chunk0
            tabs = [_S.tabs[(_S.cur, w, ch)] for w in what if (_S.cur, w, ch) in _S.tabs]
            if tabs:
                main = torch.cuda.current_stream()
                _S.side.wait_stream(main)
                with torch.cuda.stream(_S.side):
                    for t in tabs:
                        l2_prefetch(t)
                _S.forked = True
                key = (M, torch.cuda.is_current_stream_capturing(), ch, tuple(what))
                if key not in _S.eng:
                    _S.eng.add(key)
                    logger.warning("mkb: prefetch engaged at M=%d (capture=%s) layer %s what %s chunk %d (%d CTAs)", M,
                                   key[1], _S.cur, ",".join(what), ch, sum((t.shape[0] + 255) // 256 for t in tabs))
    return original(self, gemm2_output, *args, **kwargs)


def _model_forward_around(original, self, *args, **kwargs):
    _S.forked = False
    try:
        return original(self, *args, **kwargs)
    finally:
        if _S.forked:
            import torch

            torch.cuda.current_stream().wait_stream(_S.side)
            _S.forked = False


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if not _on("MKB_PLG"):
        logger.warning("mkb plugin loaded: nothing (MKB_PLG unset)")
        return
    HookRegistry.register("sglang.srt.models.muse_spark.MuseSparkTextForCausalLM.post_load_weights", _post_load_after,
                          HookType.AFTER)
    HookRegistry.register("sglang.srt.models.muse_spark.MuseSpark1xMoE.forward", _moe_forward_around, HookType.AROUND)
    HookRegistry.register("sglang.kernels.ops.communication.muse_spark_moe_finalize_all_reduce.FusedPostExpertNormWeightedSumTRTLLM.forward_cute_dsl", _finalize_around, HookType.AROUND)  # noqa: E501 one literal: launcher static hook scan
    HookRegistry.register("sglang.srt.models.muse_spark.MuseSpark1xModel.forward", _model_forward_around,
                          HookType.AROUND)
    logger.warning("mkb plugin loaded: post-side L2 prefetch (MKB_PF=%s WHAT=%s M %s..%s chunks %s at load) rel %s",
                   _env("MKB_PF"), _env("MKB_PF_WHAT"), _env("MKB_PF_MIN"), _env("MKB_PF_MAX"),
                   os.environ.get("MKB_PF_CHUNKS") or os.environ.get("MKB_PF_CHUNK") or _DEF["MKB_PF_CHUNKS"], RELEASE)
