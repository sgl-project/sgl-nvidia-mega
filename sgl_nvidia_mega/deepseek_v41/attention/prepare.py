# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/models/deepseek_v4.py (MQALayer.forward).
"""The query and cache-write half of SGLang's DeepSeek-V4.1 decode attention on CUDA:
the three prepare paths ``MQALayer`` picks between, with their stream order.

- ``multi_stream`` (``_forward_prepare_multi_stream``): the window-only layers under
  CUDA-graph capture; the KV store on a side stream.
- ``low_ratio`` (``_forward_prepare_low_ratio_multi_stream``): the ratio-1 / -2 layers;
  the compressor and the indexer through the backend on a side stream, the KV store
  on another.
- ``eager`` (``_forward_prepare``): everything else, on one stream.

Each returns the query (written into ``q_out`` when given); every side stream is
joined before it returns. ``q_ops`` runs the query and KV-store ops: ``ops`` (SGLang's
own) or the attention chain's."""

from __future__ import annotations

import torch

from sgl_nvidia_mega.deepseek_v41 import arch
from sgl_nvidia_mega.deepseek_v41.attention import attnE, indexer, ops


def multi_stream(attn, x, positions, fb, view, q_out, x_quant, q_ops=ops):
    current = torch.cuda.current_stream()
    stream_kv, stream_compressor, stream_indexer = attn.alt_streams[:3]
    stream_kv.wait_stream(current)
    stream_compressor.wait_stream(current)
    stream_indexer.wait_stream(current)

    x_linear = x_quant if x_quant is not None else x
    qkv_a, qkv_a_ready = None, None
    if attn.fuse_wqa_wkv:
        qkv_a = q_ops.qkv_a(attn, x_linear)
        qkv_a_ready = current.record_event()
    # QNORM_DEFER / slots attn_q_norm_gemm / attn_q_cluster: no indexer reads q_lora,
    # so the query's launches may norm it themselves
    if attn.indexer is None and _defers_norm(q_ops, attn, x.shape[0]):
        q_lora, q_for_wqb = q_ops.compute_q_a(attn, x_linear, qkv_a, defer=True)
    else:
        q_lora, q_for_wqb = q_ops.compute_q_a(attn, x_linear, qkv_a)
    q_lora_ready = current.record_event()
    if attn.indexer is not None:
        with torch.cuda.stream(stream_indexer):
            attn.indexer(
                x=x,
                q_lora=q_lora,
                forward_batch=fb,
                view=view,
                enable_multi_stream=True,
                q_lora_ready=q_lora_ready,
            )
    with torch.cuda.stream(stream_kv):
        if qkv_a_ready is not None:
            stream_kv.wait_event(qkv_a_ready)
        q_ops.kv_to_cache(attn, x_linear, positions, fb, view, qkv_a)
    if attn.compressor is not None:
        with torch.cuda.stream(stream_compressor):
            view.core_compressor(x, fb, attn.layer_id, attn.compressor)
    q = q_ops.compute_q_b(attn, q_for_wqb, positions, q_out)
    current.wait_stream(stream_kv)
    current.wait_stream(stream_compressor)
    current.wait_stream(stream_indexer)
    del qkv_a
    return q


def compressor_leads() -> bool:
    """The low-ratio prepare's sm103 (GB300) order: the compressor launches ahead of the
    index head weights and the fused wqkv_a, the window KV store ahead of the top-k,
    and, when the index query runs first (slot attn_index_q_first), the top-k stays on
    the compressor's stream (with a compressor) or this stream (without one) in place of
    the sources stream. sm107 keeps the order its attention TP8 decode was measured
    with: the compressor after wqkv_a, the top-k on the sources stream ahead of the
    store."""
    return arch.directory() == "sm103"


def low_ratio(attn, x, positions, fb, view, q_out, x_quant, q_ops=ops):
    current = torch.cuda.current_stream()
    stream_kv = attn.alt_streams[0]
    stream_sources = attn.alt_streams[-1]
    x_linear = x_quant if x_quant is not None else x
    leads = compressor_leads()
    # slot attn_compressor_priority: the compressor on the plugin's high-priority stream,
    # so its CTAs are dispatched ahead of the query chain's (captured as node priority);
    # the indexer (which reads its index keys) joins it on the sources stream
    stream_compressor = stream_sources
    # slot attn_indexer: the index head weights read only x, so the second stream forks
    # here; the index query joins it once q_lora is quantized
    plugin_index = _plugin_index(attn, q_ops, x, fb, view)
    # slot attn_index_q_first: the index query's wq_b ahead of wq_b on this stream, so
    # it never waits for the SMs wq_b and the attention hold
    first = plugin_index is not None and getattr(q_ops, "index_q_first", False)

    def compress():
        with torch.cuda.stream(stream_compressor):
            # slot attn_compressor_fast (sm103): SGLang's sources call takes its ops
            fast_compressor = getattr(q_ops, "compressor", None)
            kw = (
                {"compressor_ops": fast_compressor}
                if fast_compressor is not None
                else {}
            )
            view.low_ratio_sources(
                layer=attn,
                x=x,
                q_lora=None,
                positions=positions,
                forward_batch=fb,
                run_indexer=False,
                **kw,
            )
        if not (leads and first) and stream_compressor is not stream_sources:
            stream_sources.wait_stream(stream_compressor)

    if attn.compressor is not None:
        stream_compressor = getattr(q_ops, "compressor_stream", None) or stream_sources
        stream_compressor.wait_stream(current)
        if leads:
            compress()
    weights_bf16 = None
    if plugin_index is not None:
        stream_query = attn.alt_streams[1]
        stream_query.wait_stream(current)
        with torch.cuda.stream(stream_query):
            head_weights = plugin_index.head_weights(attn, x)
            if getattr(q_ops, "index_weights_bf16", False):
                weights_bf16 = plugin_index.weights_bf16(attn, head_weights)
    qkv_a = None
    if attn.fuse_wqa_wkv:
        qkv_a = q_ops.qkv_a(attn, x_linear)
    if attn.compressor is not None and not leads:
        compress()
    stream_kv.wait_stream(current)
    index_wq_b = attn.indexer.wq_b if first else None
    # slot attn_q_norm_gemm: only where no indexer reads q_lora (fused into the index
    # query's wq_b instead, the norm delays the index chain: slower per step)
    defer = attn.indexer is None and _defers_norm(q_ops, attn, x.shape[0])
    # QKV_NORM_STORE: the norm's launch also stores this step's window KV rows; it
    # releases its dependents at entry, so swap-AB, which gathers the window before
    # its PDL wait (slot kv_before_wait), takes the window's newest tile after it
    # (chain.stores_window_early)
    stored = None if defer else _norm_and_store(q_ops, attn, qkv_a, positions, fb, view)
    if stored is not None:
        q_lora, q_for_wqb = stored
        # the attnE mirror below follows the store
        stream_kv.wait_stream(current)
    elif defer:
        q_lora, q_for_wqb = q_ops.compute_q_a(attn, x_linear, qkv_a, defer=True)
    else:
        q_lora, q_for_wqb = q_ops.compute_q_a(attn, x_linear, qkv_a)
    # the top-k's stream (compressor_leads): with the index query first on sm103, the
    # compressor's stream (high priority, the index-K store's stream: no
    # compressor->sources event bubble) or, without a compressor, this stream (no
    # current->sources->current bubbles; PDL index_q -> reindex_select -> core_lean);
    # the sources stream otherwise
    if leads and first:
        stream_indexer = stream_compressor if attn.compressor is not None else current
    else:
        stream_indexer = stream_sources
    # the index query on the second stream, beside the query chain
    if plugin_index is not None:
        req, pos = indexer.request_rows(view, fb, x.shape[0])
        pos = indexer.positions_for(pos, positions)
        # INDEX_Q_EARLY_TRIGGER: the pack releases the fused consumer at its entry
        early = plugin_index.query_early(attn, view, x.shape[0])
        if first:
            # the index chain stays on this stream (PDL launches overlap each hop); wq_b
            # moves to the second stream, off it. Each hop reads after its PDL wait.
            index_raw, q_for_wqb = q_ops.index_q_b(
                attn, q_for_wqb, index_wq_b.weight, index_wq_b.weight_scale_inv_swizzled
            )
            quant_ready = current.record_event()
            current.wait_stream(stream_query)  # the head weights
            index_q = plugin_index.pack(
                attn, index_raw, head_weights, pos, weights_bf16, early
            )
            stream_query.wait_event(quant_ready)
            with torch.cuda.stream(stream_query):
                q = q_ops.compute_q_b(attn, q_for_wqb, positions, q_out)
            q.record_stream(current)
        else:
            stream_query.wait_stream(current)
            with torch.cuda.stream(stream_query):
                index_q = plugin_index.query(
                    attn, q_for_wqb, head_weights, pos, weights_bf16, early
                )
        if stream_indexer is not current:
            for t in index_q:
                if isinstance(t, torch.Tensor):
                    t.record_stream(stream_indexer)
    if attn.indexer is not None and stream_indexer is not current:
        stream_indexer.wait_stream(current)
    if not first:
        q = q_ops.compute_q_b(attn, q_for_wqb, positions, q_out)

    def sglang_index():
        view.low_ratio_sources(
            layer=attn,
            x=x,
            q_lora=q_ops.index_q_input(attn, q_lora, q_for_wqb),
            positions=positions,
            forward_batch=fb,
            run_compressor=False,
        )

    def topk():
        if stream_indexer is current:
            plugin_index.topk(attn, index_q, req, view)
            if plugin_index.check:
                plugin_index.compare(attn, view, sglang_index)
            return
        # forked above, right after q_lora; recorded here, after the query chain
        with torch.cuda.stream(stream_indexer):
            if plugin_index is None:
                sglang_index()
            else:
                if not first:
                    stream_indexer.wait_stream(stream_query)
                plugin_index.topk(attn, index_q, req, view)
                if plugin_index.check:
                    plugin_index.compare(attn, view, sglang_index)

    if attn.indexer is not None and not leads:
        topk()
    with torch.cuda.stream(stream_kv):
        if stored is None:
            q_ops.kv_to_cache(attn, x_linear, positions, fb, view, qkv_a)
        attnE.after_kv_store(attn, x.shape[0], fb, view)
    if attn.indexer is not None and leads:
        topk()
    if attn.compressor is not None or attn.indexer is not None:
        # after the compressor (its stream joined above) and the top-k
        with torch.cuda.stream(stream_sources):
            attnE.after_sources(attn, x.shape[0], fb, view)
    current.wait_stream(stream_kv)
    if attn.compressor is not None or attn.indexer is not None:
        if stream_indexer is not current:
            current.wait_stream(stream_indexer)
        elif attn.compressor is not None:
            current.wait_stream(stream_compressor)
    if plugin_index is not None:
        current.wait_stream(stream_query)
    return q


def _defers_norm(q_ops, attn, rows: int) -> bool:
    """The chain's query launches norm q_lora themselves this step (QNORM_DEFER, slot
    attn_q_cluster or attn_q_norm_gemm); never SGLang's ``ops``."""
    return any(
        getattr(q_ops, name, False)
        for name in ("qnorm_defer", "q_norm_gemm", "q_cluster")
    ) and q_ops.defers_norm(attn, rows)


def _norm_and_store(q_ops, attn, qkv_a, positions, fb, view):
    """QKV_NORM_STORE (``ChainOps.norm_and_store``): (q_lora, wq_b's input) with this
    step's window KV rows stored, or None (never SGLang's ``ops``)."""
    norm_and_store = getattr(q_ops, "norm_and_store", None)
    if norm_and_store is None:
        return None
    return norm_and_store(attn, qkv_a, positions, fb, view)


def _plugin_index(attn, q_ops, x, fb, view):
    """The process's plugin indexer when it takes this layer's step, else None: the
    layer is one it took at build, the chain quantizes q_lora (``wq_b_ll``: its norm
    returns ``Mxfp8Rows``), and the step's metadata is one it scores
    (``StepIndexer.serves``)."""
    plugin = getattr(q_ops, "indexer", None)
    if (
        plugin is None
        or attn.indexer is None
        or not getattr(q_ops, "wq_b_ll", False)
        or not plugin.serves(view, x.shape[0], fb)
    ):
        return None
    return plugin


def eager(attn, x, positions, fb, view, q_out, x_quant, q_ops=ops):
    x_linear = x_quant if x_quant is not None else x
    if attn.fuse_wqa_wkv:
        qkv_a = q_ops.qkv_a(attn, x_linear)
        q_lora = qkv_a[..., : attn.q_lora_rank]
    else:
        q_lora, _ = attn.wq_a(x_linear)
        qkv_a = None
    q_lora, q_for_wqb = q_ops.normalize_q_lora(attn, q_lora)
    q = q_ops.compute_q_b(attn, q_for_wqb, positions, q_out)
    q_ops.kv_to_cache(attn, x_linear, positions, fb, view, qkv_a)
    attnE.after_kv_store(attn, x.shape[0], fb, view)
    del qkv_a
    if attn.compress_ratio in (1, 2) and (
        attn.compressor is not None or attn.indexer is not None
    ):
        view.low_ratio_sources(
            layer=attn, x=x, q_lora=q_lora, positions=positions, forward_batch=fb
        )
        attnE.after_sources(attn, x.shape[0], fb, view)
        return q
    if attn.indexer is not None:
        attn.indexer(
            x=x,
            q_lora=q_lora,
            forward_batch=fb,
            view=view,
            q_lora_quant=None,
        )
    if attn.compressor is not None:
        view.core_compressor(x, fb, attn.layer_id, attn.compressor)
    return q
