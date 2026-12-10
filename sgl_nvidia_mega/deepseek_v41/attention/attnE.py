# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""attnE's shadow: the rows vLLM's SparseMlaDecodeCute (chain.attnE_decode) attends on.

Slot attn_e runs the attention of attention TP4's ratio-1/2 layers (16 local heads,
sm107) at MIN_ROWS-MAX_ROWS rows on a uniform-E4M3 copy of the V4 KV rows those layers
read (sm107/attention/attnE_shadow.py). The copy is rows this build keeps beside
SGLang's DeepSeek-V4 KV pool (SGLang's ``SupportsKvSideRows``): ``side_row_bytes``
declares them before the pools are sized, ``prepare`` allocates them from
``PreparationView.dsv4`` before capture, and every row stays the conversion of its V4
row:

- the step's own writes, on the stream that wrote them: the layer's window rows after
  its KV store (``after_kv_store``), its compressed rows after its compressor
  (``after_sources``); what no side stream mirrored, on the main stream right before
  the attention (``inputs``). Every row count of a covered step mirrors, so the copy
  is exact when a later step enters attnE's rows;
- rows written outside the build (a prefill joining decode, a PD transfer, a mixed
  chunk), converted when SGLang reports them (``SupportsPrefixReady``:
  ``prefix_ready``);
- rows an eager decode or verify step of SGLang's own forward wrote (an eager
  fallback): the build plans that step too and converts its rows right after SGLang's
  forward (``after_sglang_step``).

A decode graph SGLang captures with its own forward (a width the build does not cover)
would write rows the copy cannot see on every replay, so it turns attnE off for the
server (``stop``): SGLang captures its widest graphs first, before any graph that
attends on the copy; one captured after such a graph is refused. No step the copy
cannot see writes the V4 rows of a step attnE serves.

The index table vLLM's kernel reads is packed once per index run and step: on the
indexer layer after its top-k, on the layers reading that top-k after their KV store.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sgl_nvidia_mega.deepseek_v41 import arch

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/plugin_kernels/nvidia/spec.py": (
        "KvSideRowQuery",
        "pool",
        "kv_layout",
        "paged_swa",
        "compress_ratio",
    ),
    "srt/kernel_plugins/nvidia/binding.py": (
        "PreparationView",
        "dsv4",
        "Dsv4PoolView",
        "kv_layout",
        "paged_swa",
        "sliding_window",
        "swa_page_size",
        "swa_buffers",
        "compressed_page_size",
        "compressed_buffers",
        "layer_source",
        "compress_ratios",
        "translate_full_to_swa",
        "side_bytes_charged",
        "ForwardView",
        "metadata",
        "swa_out_cache_loc",
    ),
    "srt/layers/attention/deepseek_v4_backend.py": (
        "DSV4AttnMetadata",
        "core_attn_metadata",
        "swa_page_indices",
        "swa_topk_lengths",
        "sparse_page_indices",
        "sparse_topk_lengths",
        "c1_out_loc",
        "c2_out_loc",
    ),
    "srt/models/deepseek_v4.py": (
        "model",
        "layers",
        "self_attn",
        "layer_id",
        "compress_ratio",
        "indexer",
        "compressor",
        "freqs_cis",
        "softmax_scale",
    ),
    "srt/layers/attention/dsv4/dsv41_sparse.py": ("index_topk",),
}

# SGLang's KV side-row view (the DeepSeek-V4 pool view a target build allocates its
# rows beside): until SGLang main has it, the contract test skips these reads, naming
# the change.
SGLANG_REQUIRES = {
    "kernels/plugin_kernels/nvidia/spec.py:KvSideRowQuery": "sglang#TBD-KvSide",
    "kernels/plugin_kernels/nvidia/spec.py:pool": "sglang#TBD-KvSide",
    "kernels/plugin_kernels/nvidia/spec.py:kv_layout": "sglang#TBD-KvSide",
    "kernels/plugin_kernels/nvidia/spec.py:paged_swa": "sglang#TBD-KvSide",
    "kernels/plugin_kernels/nvidia/spec.py:compress_ratio": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:dsv4": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:Dsv4PoolView": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:kv_layout": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:paged_swa": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:sliding_window": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:swa_page_size": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:swa_buffers": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:compressed_page_size": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:compressed_buffers": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:layer_source": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:compress_ratios": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:translate_full_to_swa": "sglang#TBD-KvSide",
    "srt/kernel_plugins/nvidia/binding.py:side_bytes_charged": "sglang#TBD-KvSide",
}

# The query rows attnE serves (more: swap-AB, the kernel's measured crossover at
# attention TP4; fewer: swap-AB, faster there)
MIN_ROWS, MAX_ROWS = 13, 48
# The compress ratios whose layers attnE serves, and one shadow row's bytes (vLLM's
# 448 E4M3 nope + 64 E4M3 rope values at the scale 1.0)
RATIOS = (1, 2)
ROW_BYTES = 512
# vLLM's table: the window's 128 slot ids, then the layer's top-k; rows for MAX_ROWS
SWA_COLUMNS, TABLE_ROWS = 128, 64
# A joining request's window rows converted: the sliding window and the rows a verify
# step may have written past it
JOIN_WINDOW_EXTRA = 16
# The mirrors and table packs inside a step launch as PDL kernels that release their
# dependents at entry
PDL = True

# This process's shadow (None: attn_e off, not prepared, or the pool cannot keep it)
_shadow: Optional[Shadow] = None
# Why attnE was turned off for this server (``stop``), or None
_off: Optional[str] = None
# Whether a captured decode graph attends on the shadow
_captured_serving = False
# (path, rows) and join sizes already logged
_engaged: set = set()


def _log_engaged(kind: str, rows: int) -> None:
    if (kind, rows) not in _engaged:
        _engaged.add((kind, rows))
        logger.info("NVIDIA megakernel: attnE %s at %d rows", kind, rows)


def side_row_bytes(query) -> tuple[int, int]:
    """``SupportsKvSideRows.kv_side_row_bytes`` of a build that runs attnE: one
    ROW_BYTES row per window row and per compressed row of a ratio-1/2 layer, on the V4
    layout with paged window rows; (0, 0) for anything else."""
    if (
        query.pool == "dsv4"
        and query.kv_layout == "V4"
        and query.paged_swa
        and query.compress_ratio in RATIOS
    ):
        return ROW_BYTES, ROW_BYTES
    return 0, 0


def prepare(lm, view) -> None:
    """Allocate the shadow beside the pool ``view.dsv4`` describes (SGLang's prepare,
    before capture; again on a recapture, which keeps a shadow of the same buffers)."""
    global _shadow
    dsv4 = view.dsv4
    if dsv4 is None or not dsv4.side_bytes_charged:
        _shadow = None
        logger.info(
            "NVIDIA megakernel: attnE declines: the KV pool keeps no side rows (%s)",
            "not a DeepSeek-V4 pool"
            if dsv4 is None
            else f"layout {dsv4.kv_layout}, paged window rows {dsv4.paged_swa}",
        )
        return
    if _shadow is not None and _shadow.serves(dsv4):
        return
    _shadow = Shadow(lm, dsv4)
    if _shadow.bytes > dsv4.side_bytes_charged:
        raise RuntimeError(
            f"NVIDIA megakernel: attnE's shadow takes {_shadow.bytes} bytes, more than "
            f"the {dsv4.side_bytes_charged} SGLang charged for it"
        )


def allocated_bytes() -> int:
    """``SupportsKvSideRows.kv_side_bytes_allocated``."""
    return 0 if _shadow is None else _shadow.bytes


def _live() -> bool:
    return _shadow is not None and _off is None


def span() -> Optional[tuple[int, int]]:
    """The rows attnE serves, or None where it has no shadow or was turned off."""
    return (MIN_ROWS, MAX_ROWS) if _live() else None


def after_kv_store(attn, rows: int, fb, view) -> None:
    """On the stream that stored the layer's window rows, right after the store."""
    if _live():
        _shadow.after_kv_store(attn, rows, fb, view)


def after_sources(attn, rows: int, fb, view) -> None:
    """On the sources stream, right after the layer's compressor and top-k."""
    if _live():
        _shadow.after_sources(attn, rows, fb, view)


def inputs(attn, rows: int, fb, view):
    """The layer's ``AttnEInputs`` (main stream, after every side stream joined), or
    None where attnE does not take this call."""
    global _captured_serving
    if not _live():
        return None
    got = _shadow.inputs(attn, rows, fb, view)
    if got is not None and torch.cuda.is_available():
        _captured_serving |= torch.cuda.is_current_stream_capturing()
    return got


def prefix_ready(request_rows, kv_lens, req_to_token: torch.Tensor) -> None:
    """``SupportsPrefixReady.prefix_ready``: convert these requests' rows."""
    if _live() and len(request_rows):
        _shadow.convert_prefixes(request_rows, kv_lens, req_to_token)


def watches(forward_mode) -> bool:
    """Whether a target step of this mode that the build does not run writes rows the
    copy holds (a decode or verify step while attnE is on)."""
    return _live() and (forward_mode.is_decode() or forward_mode.is_target_verify())


def after_sglang_step(rows: int, fb, view) -> None:
    """Right after SGLang's own forward ran an eager decode or verify step of ``rows``
    rows (on its stream): convert every row it wrote."""
    if _live():
        _shadow.after_sglang_step(rows, fb, view)


def stop(batch_size: int, rows: int) -> None:
    """SGLang captures its own decode graph of ``batch_size`` (``rows`` rows): its
    replays would write rows the shadow cannot see, so attnE is off for this server
    from now on (the shadow stays allocated: SGLang charged it). Refused once a captured
    graph attends on the shadow."""
    global _off
    if _off is not None:
        return
    why = (
        f"SGLang captures its own decode graph of batch size {batch_size} ({rows} "
        "rows), whose KV writes the shadow would miss"
    )
    fix = (
        "set --cuda-graph-max-bs within the megakernel's build widths, or disable "
        "slot attn_e"
    )
    if _captured_serving:
        raise RuntimeError(
            f"NVIDIA megakernel: attnE: {why}, after decode graphs that attend on the "
            f"shadow were captured: {fix}"
        )
    _off = why
    logger.warning("NVIDIA megakernel: attnE off: %s (to keep attnE: %s)", why, fix)


class Shadow:
    """One (rows, ROW_BYTES) E4M3 copy per V4 buffer the ratio-1/2 attention reads: the
    window buffer of each ratio-1/2 layer and each ratio-1/2 compressed buffer, row =
    V4 slot id; vLLM's table; and the per-step bookkeeping of what was mirrored."""

    def __init__(self, lm, dsv4):
        ops = arch.kernel_module("attention.attnE_shadow")
        self.ratios = dict(dsv4.compress_ratios)
        self.layer_source = dict(dsv4.layer_source)
        self.swa_page_size = dsv4.swa_page_size
        self.compressed_page_size = dict(dsv4.compressed_page_size)
        self.sliding_window = dsv4.sliding_window
        self.translate_full_to_swa = dsv4.translate_full_to_swa
        self._buffers = self._key(dsv4)
        device = next(iter(dsv4.swa_buffers.values())).device

        def zeros(rows: int) -> torch.Tensor:
            return torch.zeros(
                (rows, ROW_BYTES), dtype=torch.float8_e4m3fn, device=device
            )

        # layer id -> (V4 window buffer, its copy)
        self.swa = {
            layer_id: (buf, zeros(buf.shape[0] * self.swa_page_size))
            for layer_id, buf in dsv4.swa_buffers.items()
            if self.ratios[layer_id] in RATIOS
        }
        # (compress ratio, compress layer index) -> (V4 compressed buffer, its copy)
        self.compressed = {
            (ratio, index): (
                buf,
                zeros(buf.shape[0] * self.compressed_page_size[ratio]),
            )
            for ratio in RATIOS
            for index, buf in enumerate(dsv4.compressed_buffers.get(ratio, ()))
        }
        copies = [c for _, c in (*self.swa.values(), *self.compressed.values())]
        self.bytes = sum(c.numel() * c.element_size() for c in copies)
        self.attn = {
            layer_id: lm.model.layers[layer_id].self_attn for layer_id in self.swa
        }
        # the layer whose indexer writes the top-k a layer reads: the nearest indexer
        # layer of its ratio at or before it
        self.index_source = {}
        for layer_id in self.swa:
            prior = [
                other
                for other in self.swa
                if other <= layer_id
                and self.ratios[other] == self.ratios[layer_id]
                and self.attn[other].indexer is not None
            ]
            self.index_source[layer_id] = max(prior) if prior else None
        topk = {
            a.indexer.index_topk for a in self.attn.values() if a.indexer is not None
        }
        self.topk = max(topk) if topk else 0
        # graph-captured, so persistent: the table and lengths of MAX_ROWS rows
        self.table = torch.full(
            (TABLE_ROWS, SWA_COLUMNS + self.topk), -1, dtype=torch.int32, device=device
        )
        self.lens = torch.zeros(TABLE_ROWS, dtype=torch.int32, device=device)
        self.q_scale_inv = torch.ones(1, dtype=torch.float32, device=device)
        # vLLM's QRope cos || sin table of each layer's freqs_cis, built here, eagerly
        self.cos_sin, by_content = {}, {}
        for a in self.attn.values():
            freqs = torch.view_as_real(a.freqs_cis).flatten(1)
            key = (
                tuple(freqs.shape),
                tuple(freqs[1].tolist()),
                tuple(freqs[-1].tolist()),
            )
            if key not in by_content:
                by_content[key] = ops.cos_sin_table(freqs)
            self.cos_sin[a.freqs_cis.data_ptr()] = by_content[key]
        self.reset()
        logger.info(
            "NVIDIA megakernel: attnE shadow: %d window layers x %d-row pages, "
            "compressed {ratio: layers} %s, %.2f GiB, %d-%d rows, layers %s, index "
            "sources %s",
            len(self.swa),
            self.swa_page_size,
            {r: sum(1 for k in self.compressed if k[0] == r) for r in RATIOS},
            self.bytes / (1 << 30),
            MIN_ROWS,
            MAX_ROWS,
            sorted(self.swa),
            sorted({s for s in self.index_source.values() if s is not None}),
        )

    @staticmethod
    def _key(dsv4) -> tuple:
        bufs = [*dsv4.swa_buffers.values()]
        bufs += [b for r in RATIOS for b in dsv4.compressed_buffers.get(r, ())]
        return tuple((b.data_ptr(), tuple(b.shape)) for b in bufs)

    def serves(self, dsv4) -> bool:
        """Whether this shadow copies the buffers of ``dsv4`` (a repeated prepare)."""
        return self._key(dsv4) == self._buffers

    # ---- the step's bookkeeping: layers run in order, so a lower layer id than the
    # last one starts a new forward (under capture too) ----

    def reset(self) -> None:
        self.last_layer, self.table_key = -1, None
        self.mirrored_swa, self.mirrored_compressed = set(), set()

    def _enter(self, attn, fb, view) -> bool:
        """Whether this step keeps the layer's copy (the build's ratio-1/2 layer, a
        decode or verify step on the V4 metadata); starts a new forward's bookkeeping."""
        from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata

        layer_id = attn.layer_id
        mode = fb.forward_mode
        if (
            self.attn.get(layer_id) is not attn
            or not (mode.is_decode() or mode.is_target_verify())
            or not isinstance(view.metadata.core_attn_metadata, DSV4AttnMetadata)
        ):
            return False
        if layer_id < self.last_layer:
            self.reset()
        self.last_layer = layer_id
        return True

    def _convert(self, buf, page_size, slots, copy, *, slot_div=1, pdl=False) -> None:
        arch.kernel_module("attention.attnE_shadow").convert_v4_rows(
            buf, page_size, slots, copy, slot_div=slot_div, pdl=pdl
        )

    def _mirror_window(self, attn, fb, view, *, pdl: bool) -> None:
        buf, copy = self.swa[attn.layer_id]
        self._convert(
            buf, self.swa_page_size, view.swa_out_cache_loc(fb), copy, pdl=pdl
        )
        self.mirrored_swa.add(attn.layer_id)

    def _mirror_compressed(self, attn, rows: int, view, *, pdl: bool) -> None:
        ratio, index = self.layer_source[attn.layer_id]
        core = view.metadata.core_attn_metadata
        out_loc = core.c1_out_loc if ratio == 1 else core.c2_out_loc
        buf, copy = self.compressed[(ratio, index)]
        self._convert(
            buf, self.compressed_page_size[ratio], out_loc[:rows], copy, pdl=pdl
        )
        self.mirrored_compressed.add(attn.layer_id)

    def _writes_compressed(self, attn) -> bool:
        # a ratio-1/2 layer has a compressor where it owns its compressed storage
        return (
            attn.compressor is not None and self.layer_source[attn.layer_id] is not None
        )

    def _table_inputs(self, attn, rows: int, view):
        """(key, window ids, window lengths, top-k ids, top-k lengths) of the layer's
        table, or None where they are not vLLM's 128 / top-k wide."""
        core = view.metadata.core_attn_metadata
        src = self.index_source[attn.layer_id]
        ratio = attn.compress_ratio
        swa, swa_len = core.swa_page_indices, core.swa_topk_lengths
        extra = core.sparse_page_indices(ratio)
        extra_len = core.sparse_topk_lengths(ratio)
        if (
            src is None
            or extra is None
            or extra_len is None
            or swa.dim() != 2
            or swa.shape[-1] != SWA_COLUMNS
            or extra.dim() != 2
            or extra.shape[-1] != self.topk
            or swa.stride(-1) != 1
            or extra.stride(-1) != 1
            or not (swa_len.is_contiguous() and extra_len.is_contiguous())
            or min(swa.shape[0], swa_len.shape[0], extra.shape[0], extra_len.shape[0])
            < rows
        ):
            return None
        return (src, rows), swa, swa_len, extra, extra_len

    def _pack(self, attn, rows: int, view, *, pdl: bool) -> Optional[bool]:
        """Pack the table of the layer's index run unless packed this step: True if
        packed now, False if already packed, None if it cannot be packed."""
        found = self._table_inputs(attn, rows, view)
        if found is None:
            return None
        key, swa, swa_len, extra, extra_len = found
        if self.table_key == key:
            return False
        arch.kernel_module("attention.attnE_shadow").pack_table(
            swa,
            swa_len,
            extra,
            extra_len,
            self.table[:rows],
            self.lens[:rows],
            pdl=pdl,
        )
        self.table_key = key
        return True

    def after_kv_store(self, attn, rows: int, fb, view) -> None:
        """Mirror the window rows; on a layer without an indexer at attnE's rows, pack
        its index run's table if not packed (the indexer's own top-k runs on the
        sources stream, unordered with this one)."""
        if not self._enter(attn, fb, view):
            return
        self._mirror_window(attn, fb, view, pdl=PDL)
        _log_engaged("mirrors the window rows", rows)
        if attn.indexer is None and MIN_ROWS <= rows <= MAX_ROWS:
            if self._pack(attn, rows, view, pdl=PDL):
                _log_engaged("packs the table after the KV store", rows)

    def after_sources(self, attn, rows: int, fb, view) -> None:
        """Mirror the compressed rows the layer's compressor wrote; on an indexer layer
        at attnE's rows, pack the table its index run reads."""
        if not self._enter(attn, fb, view):
            return
        if self._writes_compressed(attn):
            self._mirror_compressed(attn, rows, view, pdl=PDL)
            _log_engaged("mirrors the compressed rows", rows)
        if attn.indexer is not None and MIN_ROWS <= rows <= MAX_ROWS:
            if self._pack(attn, rows, view, pdl=PDL):
                _log_engaged("packs the table after the top-k", rows)

    def inputs(self, attn, rows: int, fb, view):
        """Mirror on this (main) stream what no side stream mirrored this step and pack
        the table if not packed, then the layer's inputs; None where the layer is not
        served, the rows are outside MIN_ROWS-MAX_ROWS or the table inputs are not
        vLLM's widths."""
        if not self._enter(attn, fb, view):
            return None
        if attn.layer_id not in self.mirrored_swa:
            self._mirror_window(attn, fb, view, pdl=False)
            _log_engaged("mirrors the window rows on the main stream", rows)
        if (
            self._writes_compressed(attn)
            and attn.layer_id not in self.mirrored_compressed
        ):
            self._mirror_compressed(attn, rows, view, pdl=False)
            _log_engaged("mirrors the compressed rows on the main stream", rows)
        if not MIN_ROWS <= rows <= MAX_ROWS:
            return None
        packed = self._pack(attn, rows, view, pdl=False)
        if packed is None:
            return None
        if packed:
            _log_engaged("packs the table on the main stream", rows)
        source = self.layer_source[attn.layer_id]
        if source is None:
            return None
        ops = arch.kernel_module("attention.attnE_shadow")
        return ops.AttnEInputs(
            table=self.table[:rows],
            lens=self.lens[:rows],
            swa_shadow=self.swa[attn.layer_id][1],
            comp_shadow=self.compressed[source][1],
            cos_sin=self.cos_sin[attn.freqs_cis.data_ptr()],
            q_scale_inv=self.q_scale_inv,
            softmax_scale=attn.softmax_scale,
        )

    def after_sglang_step(self, rows: int, fb, view) -> None:
        """The conversions a covered step mirrors layer by layer, for a step SGLang's
        own forward ran: every ratio-1/2 layer's window rows, every kv source's
        compressed rows (on the current stream, after the forward)."""
        from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata

        mode = fb.forward_mode
        if not (mode.is_decode() or mode.is_target_verify()) or not isinstance(
            view.metadata.core_attn_metadata, DSV4AttnMetadata
        ):
            return
        for layer_id in sorted(self.attn):
            attn = self.attn[layer_id]
            self._mirror_window(attn, fb, view, pdl=False)
            if self._writes_compressed(attn):
                self._mirror_compressed(attn, rows, view, pdl=False)
        self.reset()
        _log_engaged("shadow sync only (eager)", rows)

    def convert_prefixes(self, request_rows, kv_lens, req_to_token) -> None:
        """Convert the requests' rows on the current (forward) stream: every complete
        compressed group of positions [0, kv_len) of each ratio-1/2 pool, and the
        window rows of the last sliding window + JOIN_WINDOW_EXTRA positions."""
        assert not (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        items = list(zip(map(int, request_rows), map(int, kv_lens)))
        converted = 0
        for ratio in RATIOS:
            copies = [(k[1], v) for k, v in self.compressed.items() if k[0] == ratio]
            if not copies:
                continue
            # the full loc of each group's last position // ratio = the compressed slot
            locs = torch.cat([req_to_token[r, ratio - 1 : n : ratio] for r, n in items])
            page_size = self.compressed_page_size[ratio]
            for _, (buf, copy) in copies:
                self._convert(buf, page_size, locs, copy, slot_div=ratio)
            converted += locs.numel() * len(copies)
        if self.swa:
            span_rows = self.sliding_window + JOIN_WINDOW_EXTRA
            full = torch.cat(
                [req_to_token[r, max(0, n - span_rows) : n] for r, n in items]
            )
            locs = self.translate_full_to_swa(full.long())
            for buf, copy in self.swa.values():
                self._convert(buf, self.swa_page_size, locs, copy)
            converted += locs.numel() * len(self.swa)
        if ("join", len(items)) not in _engaged:
            _engaged.add(("join", len(items)))
            logger.info(
                "NVIDIA megakernel: attnE converted the rows of %d requests written "
                "outside the build (%d shadow rows)",
                len(items),
                converted,
            )
