# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Engram prefetch (slot ``engram``): every Engram layer's lookup and WKV GEMM off
the critical path, with no collective on the side stream.

An Engram layer's table lookup, MXFP8 quantize and WKV GEMM read only the token
hashes, yet SGLang runs them on that layer's critical path. For a routed step of at
most ``MAX_ROWS`` rows:

- right after the hashes, a side stream looks up this rank's rows of every Engram
  layer's table (rank-local; the per-rank host table zeroes the rows it does not own);
- at ``reduce_at`` (the layer before the first Engram layer, before its MoE) the main
  stream reduces all layers' rows in one all-reduce, SGLang's ``_reduce_owned_rows``;
  the side stream then multiplies each layer's rows by this rank's quarter of the WKV
  output columns (views of the weight and of its 128-row scale tiles) into zeros;
- at ``gather_at`` (the first Engram layer) the main stream sums the zero-padded
  quarters in one all-reduce on SGLang's TP group.

Every cross-GPU wait is on the main stream, in the same order on every rank, as in
SGLang's inline path. Both all-reduces sum one owner's value with zeros and the WKV
runs the same CuTe DSL GEMM, so the rows equal SGLang's inline ones bit for bit;
build checks that at every width it serves, with the new buffers poisoned first.

With slot ``engram_publish`` (exchange.py; muLLM's Engram publish / gate collect) no
zero-padded rows and no second all-reduce: right after ``reduce`` the side stream runs
the first Engram layer's WKV columns and publishes them into every rank's mailbox; a
later Engram layer's columns follow when the main stream reaches the layer
``LATE_LEAD`` before it (muLLM's late-layer schedule), off the first layer's path and away
from layer 0's MoE; at each Engram layer the main stream collects the layer's rows
from its own mailbox (the only waiting kernel). The rows are SGLang's whole WKV GEMM
bit for bit (no sum with zeros turns a -0.0 into +0.0); build checks every width.

With slot ``engram_tail`` (tail.py) the layer's collect, gate and attention-input combine
are one launch after hop B: ``at_layer`` then only joins the publish, and ``tail`` reads
the rows from the mailbox itself; build checks the tail against SGLang's gate and combine
at every width it serves.
"""

from __future__ import annotations

import torch

from sgl_nvidia_mega.deepseek_v41 import plan

# The SGLang names this module reads, by file under the sglang package (``f(p)``: a
# parameter, ``"x"``: a string literal); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "srt/layers/engram.py": (
        "engram_gate",
        "embed",
        "wkv",
        "q_weight",
        "k_weight",
        "eps",
        "clamp_value",
        "layer_hash_index",
        "row_start",
        "_owned_rows",
        "_reduce_owned_rows",
        "replication|layout",
        "rows",
        "dim",
    ),
    "srt/kernel_plugins/nvidia/binding.py|srt/megakernels/binding.py": (
        "engram_host_table",
    ),
    "srt/models/deepseek_v4.py": (
        "model",
        "layers",
        "start_layer",
        "end_layer",
        "engram",
        # slot engram_tail
        "input_layernorm",
        "self_attn",
        "attn_hc",
        "accepts_mxfp8_swizzled_input",
    ),
    "srt/layers/quantization/fp8.py": (
        "Fp8LinearMethod",
        "use_mxfp8",
        "block_fp8_as_mxfp8",
        "block_fp8_mxfp8_ready",
        "mxfp8_dense_backend",
        "weight_scale_inv_swizzled",
    ),
    "srt/layers/quantization/fp8_utils.py": (
        "flashinfer_mxfp8_blockscaled_linear",
        "flashinfer_mxfp8_blockscaled_linear(backend)",
        "flashinfer_mxfp8_blockscaled_linear(pin_tactic)",
        '"cute-dsl"',
        "is_flashinfer_cutlass",
        "is_flashinfer_cutedsl",
    ),
    "srt/distributed/parallel_state.py": (
        "all_reduce",
        "world_size",
        "rank_in_group",
        "cpu_group",
    ),
    # slot engram_tail: the attention input SGLang's boundary builds at an Engram layer
    "srt/models/deepseek_v4_mhc.py": ("HcState", "combine"),
}

MAX_ROWS = plan.ENGRAM_PREFETCH_MAX_ROWS
# slot engram_publish: a later Engram layer's WKV columns start at the start of the layer
# this many before it (muLLM's late-layer lead: its projection waits for layer L - 4)
LATE_LEAD = 4
# The WKV slice of each rank is whole 128-row scale tiles
SCALE_TILE_ROWS = 128


def project_points(layer_ids, first_layer: int) -> dict:
    """Slot engram_publish: each Engram layer's start point for its WKV columns, the
    main-stream layer at whose start they start, or None for right after ``reduce``
    (the first layer, and any layer within ``LATE_LEAD`` of it)."""
    return {
        i: (i - LATE_LEAD if i - LATE_LEAD > first_layer else None)
        for i in sorted(layer_ids)
    }


def _per_rank_host_table(table) -> bool:
    """Accept current replication or legacy layout, rejecting unknown tables."""
    if table is None:
        return False
    try:
        replication = table.replication
    except AttributeError:
        try:
            return table.layout == "per_rank"
        except AttributeError:
            return False
    return replication == "none"


def reason(engram, tp_size: int, table) -> str:
    """Why this Engram layer cannot prefetch, or "": the per-rank host ``table`` (the
    binding's; each rank looks up only its own rows) and an MXFP8 WKV with swizzled
    scales."""
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    if not _per_rank_host_table(table):
        return (
            "needs the per-rank host Engram table "
            """(--engram-config '{"placement": "cpu"}')"""
        )
    wkv = engram.wkv
    method = wkv.quant_method
    if not isinstance(method, Fp8LinearMethod):
        return f"the WKV is on {type(method).__name__}"
    backend = method.mxfp8_dense_backend
    mxfp8 = method.use_mxfp8 or (
        method.block_fp8_as_mxfp8 and getattr(wkv, "block_fp8_mxfp8_ready", False)
    )
    if not (
        mxfp8
        and backend is not None
        and (backend.is_flashinfer_cutlass() or backend.is_flashinfer_cutedsl())
    ):
        return "the WKV is not a FlashInfer MXFP8 GEMM"
    if wkv.weight.size(0) % (tp_size * SCALE_TILE_ROWS):
        return f"{wkv.weight.size(0)} WKV columns do not split into scale tiles"
    return ""


class _Layer:
    """One Engram layer's WKV quarter: this rank's output columns (``whole``: all of
    them, on SGLang's own weight and scale tensors)."""

    def __init__(
        self, engram, rank: int, tp_size: int, whole: bool = False, *, wkv_ll=False
    ):
        wkv = engram.wkv
        # detached: CuTe DSL's DLPack import refuses tensors that require grad
        weight = wkv.weight.detach()
        n = weight.size(0)
        self.engram = engram
        self.n = n
        # slot engram_wkv_ll (sm103): the quarter on the low-latency MXFP8 GEMM (never
        # with ``whole``)
        self.wkv_ll = False
        self._out = None
        if whole:
            self.weight = weight
            self.scale = wkv.weight_scale_inv_swizzled
            self.cols = slice(0, n)
            return
        cols = n // tp_size
        start = rank * cols
        tiles = wkv.weight_scale_inv_swizzled.reshape(n // SCALE_TILE_ROWS, -1)
        self.weight = weight[start : start + cols]
        self.scale = tiles[
            start // SCALE_TILE_ROWS : (start + cols) // SCALE_TILE_ROWS
        ].reshape(-1)
        self.cols = slice(start, start + cols)
        self.wkv_ll = bool(wkv_ll)
        self._out = (
            torch.empty((MAX_ROWS, cols), dtype=torch.bfloat16, device=weight.device)
            if self.wkv_ll
            else None
        )
        if self.wkv_ll:
            self._check_wkv_ll()

    def _check_wkv_ll(self) -> None:
        """Verify slot engram_wkv_ll bit for bit against SGLang's CuTe-DSL WKV GEMM."""
        from sglang.srt.layers.quantization.fp8_utils import (
            flashinfer_mxfp8_blockscaled_linear,
        )

        device = self.weight.device
        gen = torch.Generator(device=device).manual_seed(53)
        k = self.weight.size(1)
        for rows in (1, 6, MAX_ROWS):
            emb = torch.randn((rows, 1, k), device=device, generator=gen).bfloat16()
            want = flashinfer_mxfp8_blockscaled_linear(
                input=emb.flatten(-2),
                weight=self.weight,
                weight_scale=self.scale,
                backend="cute-dsl",
                pin_tactic=True,
            )
            got = self.quarter(emb)
            torch.cuda.synchronize(device)
            if not torch.equal(got.view(torch.int16), want.view(torch.int16)):
                raise RuntimeError(
                    f"slot engram_wkv_ll differs from SGLang WKV at {rows} rows"
                )

    def quarter(self, emb: torch.Tensor) -> torch.Tensor:
        """This rank's columns of SGLang's ``wkv(emb)`` [rows, n / tp] (``whole``:
        [rows, n])."""
        if self.wkv_ll:
            from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll
            from sgl_nvidia_mega.deepseek_v41.sm103.attention.q_norm_quant import (
                mxfp8_row_tiles,
            )

            x = emb.flatten(-2)
            q, sf = mxfp8_row_tiles(x)
            return mxfp8_ll.linear(
                q, sf, self.weight, self.scale, out=self._out[: x.size(0)]
            )

        from sglang.srt.layers.quantization.fp8_utils import (
            flashinfer_mxfp8_blockscaled_linear,
        )

        # CUTLASS's MXFP8 GEMM keeps one process-wide workspace; CuTe DSL keeps none
        return flashinfer_mxfp8_blockscaled_linear(
            input=emb.flatten(-2),
            weight=self.weight,
            weight_scale=self.scale,
            backend="cute-dsl",
            pin_tactic=True,
        )


class EngramPrefetch:
    """The side stream, its persistent buffers and the two main-stream points."""

    exchange = None  # slot engram_publish: the mailbox exchange
    # slot engram_tail: the one-launch collect + gate + attention input (tail.EngramTail)
    tail = None
    tail_reason = "stock (slot off)"
    whole = False  # every rank runs all the WKV columns
    split_wkv = False  # slot engram_split_wkv taken (the quarters within tolerance)
    # why every rank runs all the WKV columns ("": the quarters), for the summary
    whole_reason = ""
    wkv_ll = False  # slot engram_wkv_ll: low-latency MXFP8 GEMM with PDL quant
    fused_gate = (
        False  # slot engram_gate_fuse: fused collect + gate + hc_combine_norm_mxfp8
    )

    def __init__(
        self,
        engrams: dict,
        group,
        first_layer: int,
        deadline_s: float = 0.0,
        whole: bool = False,
        *,
        wkv_ll: bool = False,
        fused_gate: bool = False,
    ):
        """``deadline_s`` > 0: slot engram_publish, the exchange with that wait deadline.
        ``whole``: every rank runs all the WKV columns (no exchange, no gather sum)."""
        if whole and deadline_s > 0:
            raise ValueError("the mailbox exchange publishes column quarters")
        rank, tp_size = group.rank_in_group, group.world_size
        self.group = group
        self.whole = whole
        self.stream = torch.cuda.Stream()
        self.wkv_ll = bool(wkv_ll) and not whole
        self.layers = {
            i: _Layer(e, rank, tp_size, whole, wkv_ll=self.wkv_ll)
            for i, e in sorted(engrams.items())
        }
        self.index = {i: j for j, i in enumerate(self.layers)}
        self.reduce_at, self.gather_at = first_layer - 1, first_layer
        first = next(iter(self.layers.values()))
        self.dim = first.engram.embed.dim
        self.hash_cols = first.engram.wkv.weight.size(1) // self.dim
        device = first.weight.device
        n = len(self.layers)
        # persistent and flat: every width's views start at one address
        self.looked = torch.empty(
            n * MAX_ROWS * self.hash_cols * self.dim,
            dtype=torch.bfloat16,
            device=device,
        )
        self.parts = torch.empty(
            n * MAX_ROWS * first.n, dtype=torch.bfloat16, device=device
        )
        self.looked_up = torch.cuda.Event()
        self.reduced = torch.cuda.Event()
        self.wkv_done = torch.cuda.Event()
        self.rows = 0
        self.kv = None  # this step's rows [layers, rows, n], from ``gather``
        self._emb = None  # ``reduce``'s all-reduced rows, read by the side stream
        if deadline_s > 0:
            from sgl_nvidia_mega.deepseek_v41.engram.exchange import (
                FUSED_WIDTH,
                EngramExchange,
            )

            self.exchange = EngramExchange(
                group,
                list(self.layers),
                n=first.n,
                max_rows=MAX_ROWS,
                deadline_s=deadline_s,
                device=device,
            )
            self.fused_gate = bool(fused_gate) and first.n == FUSED_WIDTH
            # each layer's collected rows, persistent: [layers, MAX_ROWS, n]
            self.rows_out = torch.empty(
                n * MAX_ROWS * first.n, dtype=torch.bfloat16, device=device
            )
            self.published = {i: torch.cuda.Event() for i in self.layers}
            # the main-stream layer at whose start a layer's columns start (None: reduce)
            self.project_at = project_points(self.layers, first_layer)
            self.last_layer = max(self.layers)
            self._columns = {}  # this step's published columns, held until the join

    def _rows_of(self, layer_id: int, rows: int) -> torch.Tensor:
        """Slot engram_publish: layer ``layer_id``'s collected rows [rows, n]."""
        width = next(iter(self.layers.values())).n
        start = self.index[layer_id] * MAX_ROWS * width
        return self.rows_out[start : start + rows * width].view(rows, width)

    def _looked(self, rows: int) -> torch.Tensor:
        n = len(self.layers)
        return self.looked[: n * rows * self.hash_cols * self.dim].view(
            n, rows, self.hash_cols, self.dim
        )

    def _parts(self, rows: int) -> torch.Tensor:
        n, width = len(self.layers), next(iter(self.layers.values())).n
        return self.parts[: n * rows * width].view(n, rows, width)

    def issue(self, hash_ids: torch.Tensor) -> None:
        """Every Engram layer's own rows for ``hash_ids`` [rows, layers, hash columns],
        on the side stream (rank-local)."""
        if not 0 < hash_ids.size(0) <= MAX_ROWS:
            raise ValueError(f"the Engram prefetch takes 1-{MAX_ROWS} rows")
        self.rows = hash_ids.size(0)
        looked = self._looked(self.rows)
        self.stream.wait_stream(torch.cuda.current_stream())
        hash_ids.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            for j, layer in enumerate(self.layers.values()):
                e = layer.engram
                looked[j].copy_(e.embed._owned_rows(hash_ids[:, e.layer_hash_index]))
            self.looked_up.record(self.stream)

    def reduce(self, *, on_side_stream: bool = False) -> None:
        """Reduce every Engram layer's rows in one all-reduce, then run the WKV
        quarters on the side stream.

        When ``on_side_stream`` is True (caller guarantees no overlapping TP
        collective on the main stream), the all-reduce runs on ``self.stream`` after
        a fan-out wait on ``main`` so the main stream keeps its PDL edge."""
        main = torch.cuda.current_stream()
        first = next(iter(self.layers.values())).engram
        if on_side_stream:
            self.stream.wait_stream(main)
            with torch.cuda.stream(self.stream):
                emb = first.embed._reduce_owned_rows(self._looked(self.rows))
                emb.record_stream(self.stream)
                self._emb = emb
                if self.exchange is not None:
                    for i, at in self.project_at.items():
                        if at is None:
                            self._project(i)
                    return
                parts = self._parts(self.rows)
                parts.zero_()
                for j, layer in enumerate(self.layers.values()):
                    parts[j, :, layer.cols] = layer.quarter(emb[j])
                self.wkv_done.record(self.stream)
            return
        main.wait_event(self.looked_up)
        emb = first.embed._reduce_owned_rows(self._looked(self.rows))
        # An out-of-place all-reduce returns a DLPack tensor, whose record_stream the
        # caching allocator ignores: hold it until ``gather`` joins the side stream.
        emb.record_stream(self.stream)
        self._emb = emb
        self.reduced.record(main)
        if self.exchange is not None:
            with torch.cuda.stream(self.stream):
                self.stream.wait_event(self.reduced)
                for i, at in self.project_at.items():
                    if at is None:
                        self._project(i)
            return
        parts = self._parts(self.rows)
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(self.reduced)
            if not self.whole:
                parts.zero_()
            for j, layer in enumerate(self.layers.values()):
                parts[j, :, layer.cols] = layer.quarter(emb[j])
            self.wkv_done.record(self.stream)

    def _project(self, layer_id: int) -> None:
        """Slot engram_publish, on the side stream: this rank's WKV columns of
        ``layer_id`` into every rank's mailbox."""
        layer = self.layers[layer_id]
        columns = layer.quarter(self._emb[self.index[layer_id]]).contiguous()
        self._columns[layer_id] = columns  # held until the main stream joins
        self.exchange.publish(layer_id, columns)
        self.published[layer_id].record(self.stream)

    def start_late_project(self, i: int) -> None:
        """Slot engram_publish, main stream at the start of layer ``i``: start any
        later Engram layer's WKV columns scheduled for ``i`` on the side stream."""
        main = torch.cuda.current_stream()
        for layer_id, at in self.project_at.items():
            if at == i:
                self.stream.wait_stream(main)
                with torch.cuda.stream(self.stream):
                    self._project(layer_id)

    def join_published(self, i: int) -> None:
        """Slot engram_publish: join layer ``i``'s side-stream publish event on the
        main stream and release side-stream buffers at the last Engram layer."""
        torch.cuda.current_stream().wait_event(self.published[i])
        if i == self.last_layer:
            # every side-stream read of these is now ordered before main
            self._emb = None
            self._columns.clear()

    def at_layer(self, i: int, collect: bool = True) -> None:
        """Slot engram_publish, main stream at the start of layer ``i``: a later Engram
        layer's columns start on the side stream; at an Engram layer its rows are
        collected (the last one also joins the side stream). Without ``collect`` (slot
        engram_tail) the main stream only joins the layer's publish: the tail, or
        ``collect``, reads the rows."""
        self.start_late_project(i)
        if i in self.layers:
            self.join_published(i)
            if collect:
                self.collect(i)

    def collect_gate_combine_norm_mxfp8(
        self,
        layer_id: int,
        x: torch.Tensor,
        pre: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Slot engram_gate_fuse: collect ``layer_id``'s WKV rows, apply the Engram
        gate, combine with ``pre``, and run RMSNorm + MXFP8 in one PDL launch."""
        e = self.layers[layer_id].engram
        return self.exchange.collect_gate_combine_norm_mxfp8(
            layer_id,
            x,
            pre,
            e.q_weight,
            e.k_weight,
            norm_weight,
            gate_eps=e.eps,
            clamp_value=e.clamp_value,
            norm_eps=norm_eps,
        )

    def collect(self, layer_id: int) -> None:
        """Slot engram_publish: layer ``layer_id``'s rows from the mailbox, on the main
        stream after its publish joined (``at_layer``)."""
        self.exchange.collect(layer_id, self._rows_of(layer_id, self.rows))

    def gather(self) -> None:
        """Main stream at ``gather_at``: the zero-padded quarters summed into every
        layer's rows (this also joins the side stream); ``whole``: the side stream's
        rows as they are (the next step's side stream writes them only after its
        ``reduce``, which the main stream reaches after this step's last gate)."""
        torch.cuda.current_stream().wait_event(self.wkv_done)
        self._emb = None  # the side stream's reads of it are now ordered before main
        parts = self._parts(self.rows)
        self.kv = parts if self.whole else self.group.all_reduce(parts)

    def gate(self, layer_id: int, x: torch.Tensor) -> torch.Tensor:
        """``Engram.forward(x, ...)`` of layer ``layer_id`` from its gathered rows."""
        from sglang.srt.layers.engram import engram_gate

        e = self.layers[layer_id].engram
        if self.exchange is not None:
            kv = self._rows_of(layer_id, self.rows)[: x.size(0)]
        else:
            kv = self.kv[self.index[layer_id]][: x.size(0)]
        return engram_gate(x, kv, e.q_weight, e.k_weight, e.eps, e.clamp_value)

    def poison(self, byte: int) -> None:
        """Fill the persistent buffers with ``byte`` (build's check)."""
        self.looked.view(torch.uint8).fill_(byte)
        self.parts.view(torch.uint8).fill_(byte)
        if self.exchange is not None:
            self.rows_out.view(torch.uint8).fill_(byte)
        for layer in self.layers.values():
            if layer._out is not None:
                layer._out.view(torch.uint8).fill_(byte)

    def run(self, hash_ids: torch.Tensor) -> dict:
        """A whole step's prefetch in layer order (build's check, tests): every Engram
        layer's rows {layer: [rows, n]}."""
        self.issue(hash_ids)
        self.reduce()
        if self.exchange is None:
            self.gather()
            return {i: self.kv[j] for i, j in self.index.items()}
        for i in range(self.gather_at, self.last_layer + 1):
            self.at_layer(i)
        return {i: self._rows_of(i, self.rows) for i in self.layers}


def _any_error(group, error: str) -> str:
    """Every rank's error, joined ("" when none failed): the same on every rank."""
    errors = [None] * group.world_size
    torch.distributed.all_gather_object(errors, error, group=group.cpu_group)
    return "; ".join(f"rank {r}: {e}" for r, e in enumerate(errors) if e)


def _hash_ids(w: int, cols: int, ranges: list) -> torch.Tensor:
    """[w, hash tables, cols] hash ids; element k of table h falls in rank k % tp's
    rows of h (``ranges[rank][h]`` = (row_start, rows))."""
    tp, tables = len(ranges), max(ranges[0]) + 1
    k = torch.arange(w * cols).view(w, cols)
    owner = k % tp
    out = torch.zeros((w, tables, cols), dtype=torch.int64)
    for h in ranges[0]:
        # a rank that holds no rows of table h lends its turn to the first that does
        first = next(r for r in range(tp) if ranges[r][h][1])
        held = [r if ranges[r][h][1] else first for r in range(tp)]
        start = torch.tensor([ranges[held[r]][h][0] for r in range(tp)])
        rows = torch.tensor([ranges[held[r]][h][1] for r in range(tp)])
        out[:, h] = start[owner] + (k * 7919) % rows[owner]
    return out


# slot engram_split_wkv: the rows' relative L2 error against SGLang's inline GEMM (a
# split-K sum of the same products rounds to BF16 within about one ULP, 2^-8)
SPLIT_WKV_TOLERANCE = 1e-2


def _quarter_mismatch(prefetch, ids: dict) -> str:
    """ "" when each layer's WKV quarter on this rank is the same columns of SGLang's
    whole GEMM bit for bit at every width, else the first that is not. SGLang's lookup
    is a collective: every rank runs every width and layer, in the same order."""
    mismatch = ""
    for w, hash_ids in ids.items():
        for i, layer in prefetch.layers.items():
            e = layer.engram
            emb = e.embed(hash_ids[:, e.layer_hash_index])
            want, _ = e.wkv(emb.flatten(-2))
            got = layer.quarter(emb)
            same = torch.equal(
                got.view(torch.int16),
                want[:, layer.cols].contiguous().view(torch.int16),
            )
            if not mismatch and not same:
                mismatch = f"layer {i} at {w} rows"
    return mismatch


def _mailbox_rows(exchange, layer: int, rows: int) -> torch.Tensor:
    """The BF16 rows [rows, n] of ``layer`` that its last collect (or tail) read: the
    stage of the epoch before this rank's current one, untagged."""
    payload, control = exchange.offsets[layer]
    epoch = int(exchange.buffer[control : control + 4].view(torch.int32).item())
    words = exchange.buffer[payload : payload + 2 * exchange.max_rows * exchange.n * 4]
    stage = words.view(torch.int32).view(2, exchange.max_rows, exchange.n)[
        (epoch - 1) & 1
    ]
    # little-endian (tag << 16) | BF16: the low halves
    low = stage[:rows].contiguous().view(torch.int16)[..., 0::2]
    return low.contiguous().view(torch.bfloat16)


def _build_tail(prefetch, model, ids: dict, group):
    """Slot engram_tail: (the tail, "") or (None, why not). Every Engram layer's tail is
    checked bit for bit at every width it serves against the path it replaces: SGLang's
    gate (``engram_gate``) of the rows the tail read from the mailbox (the collect's rows,
    which build compared with SGLang's lookup + WKV already: bit for bit, or within
    tolerance with slot engram_split_wkv) and SGLang's attention-input combine
    (``combine`` of the gated streams with the carried pre-mix); a failure or mismatch on
    any rank leaves the slot off on every rank. The mailbox waits run in the same order
    on every rank, as the executor's."""
    from sglang.srt.layers.engram import engram_gate
    from sglang.srt.models.deepseek_v4_mhc import HcState, combine

    from sgl_nvidia_mega.deepseek_v41.engram import tail as engram_tail

    m = model.model
    why, layers = "", {}
    for i, layer in prefetch.layers.items():
        decoder = m.layers[i]
        why = engram_tail.reason(layer.engram, decoder.input_layernorm)
        if not why and not decoder.self_attn.accepts_mxfp8_swizzled_input():
            why = "the attention takes no MXFP8 input"
        if why:
            why = f"layer {i}: {why}"
            break
        layers[i] = (layer.engram, decoder.input_layernorm)
    error = _any_error(group, why)
    if error:
        return None, error
    tail = None
    try:
        tail = engram_tail.EngramTail(prefetch.exchange, layers)
        error = ""
    except Exception as e:  # gathered: the slot is then off on every rank
        error = f"{type(e).__name__}: {e}"
    error = _any_error(group, error)
    if error:
        return None, error
    mismatch = ""
    device = prefetch.looked.device
    for w, hash_ids in ids.items():
        if w > tail.max_rows:
            continue
        gen = torch.Generator(device=device).manual_seed(1000 + w)
        inputs = {
            i: (
                torch.randn((w, 4, 5120), device=device, generator=gen).bfloat16(),
                torch.rand((w, 4), device=device, generator=gen),
            )
            for i in prefetch.layers
        }
        got, kv = {}, {}
        prefetch.issue(hash_ids)
        prefetch.reduce()
        for i in range(prefetch.gather_at, prefetch.last_layer + 1):
            prefetch.at_layer(i, collect=False)
            if i in prefetch.layers:
                got[i] = tail(i, *inputs[i])
                kv[i] = _mailbox_rows(prefetch.exchange, i, w)
        for i, layer in prefetch.layers.items():
            e = layer.engram
            streams, pre = inputs[i]
            gated = engram_gate(
                streams, kv[i], e.q_weight, e.k_weight, e.eps, e.clamp_value
            )
            quantized = []
            rows = combine(m.layers[i].attn_hc, HcState(gated, pre), quantized)
            if not quantized:
                mismatch = (
                    mismatch or f"layer {i} at {w} rows: SGLang's combine is not MXFP8"
                )
                continue
            q, sf = quantized[0]
            for name, a, b in zip(
                ("gated", "rows", "MXFP8", "scales"), got[i], (gated, rows, q, sf)
            ):
                same = a.shape == b.shape and torch.equal(
                    a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
                )
                if not mismatch and not same:
                    mismatch = f"layer {i} at {w} rows: the {name} are not SGLang's"
    error = _any_error(group, mismatch)
    return (None, error) if error else (tail, "")


def _supports_wkv_ll(engrams: dict) -> bool:
    """Whether slot engram_wkv_ll can serve these Engram WKV weights."""
    from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll

    return (
        MAX_ROWS <= mxfp8_ll.MAX_ROWS
        and mxfp8_ll.supported()
        and all(
            e.wkv.weight.size(1) % 128 == 0 and e.wkv.weight.is_contiguous()
            for e in engrams.values()
        )
    )


def build(
    model,
    ctx,
    group,
    publish: bool = False,
    split_wkv: bool = False,
    tail: bool = False,
    wkv_ll: bool = False,
    fused_gate: bool = False,
):
    """The Engram prefetch, or None, and the reason it is off (``publish``: slot
    engram_publish, the mailbox exchange; ``tail``: slot engram_tail, on that exchange;
    ``split_wkv``: slot engram_split_wkv, each rank
    takes its WKV column quarter even where FlashInfer runs the quarter's N with another
    K order than SGLang's whole GEMM, split-K at TP8; the rows are then compared with
    SGLang's by value, within SPLIT_WKV_TOLERANCE; ``wkv_ll``: slot engram_wkv_ll, the
    low-latency MXFP8 GEMM with PDL activation quant; ``fused_gate``: slot
    engram_gate_fuse, fusing mailbox collect + Engram gate + mHC combine-norm-MXFP8).
    Build runs it at every width it takes, with its buffers poisoned (0xFF: a NaN in
    BF16), and compares each layer's rows with SGLang's inline lookup + WKV bit for bit
    (which also compiles its GEMMs before capture)."""
    m = model.model
    engrams = {
        i: m.layers[i].engram
        for i in range(m.start_layer, m.end_layer)
        if m.layers[i].engram is not None
    }
    widths = [w for w in ctx.widths if w <= MAX_ROWS]
    if not engrams or not widths:
        return None, "no Engram layer" if not engrams else "no width it takes"
    first_layer = min(engrams)
    if first_layer == m.start_layer:
        return None, f"layer {first_layer} is the first layer: no layer to reduce in"
    binding = getattr(ctx, "binding", None)
    if binding is None:
        return None, "SGLang offers no megakernel binding (the Engram host tables)"
    reasons = (
        reason(e, group.world_size, binding.engram_host_table(e))
        for e in engrams.values()
    )
    error = _any_error(group, next((r for r in reasons if r), ""))
    if error:
        return None, error
    use_wkv_ll = bool(wkv_ll) and _supports_wkv_ll(engrams)
    # the same hash ids on every rank, inside every rank's own rows of each table
    # (SGLang shards the rows on hash-column boundaries, so the ranges differ)
    ranges = [None] * group.world_size
    torch.distributed.all_gather_object(
        ranges,
        {
            e.layer_hash_index: (e.embed.row_start, e.embed.rows)
            for e in engrams.values()
        },
        group=group.cpu_group,
    )
    # rank-local setup only: a failure here is gathered before any collective runs
    try:
        prefetch = EngramPrefetch(engrams, group, first_layer, wkv_ll=use_wkv_ll)
        device = prefetch.looked.device
        ids = {w: _hash_ids(w, prefetch.hash_cols, ranges).to(device) for w in widths}
        error = ""
    except Exception as e:  # gathered: the slot is then off on every rank
        error = f"{type(e).__name__}: {e}"
    error = _any_error(group, error)
    if error:
        return None, error
    # A rank's quarter sums K in SGLang's order only where FlashInfer runs the quarter's
    # N as it runs the whole N (module docstring); where any rank's does not, every
    # rank runs all the columns
    whole = "" if split_wkv else _any_error(group, _quarter_mismatch(prefetch, ids))
    if whole:
        try:
            prefetch = EngramPrefetch(engrams, group, first_layer, whole=True)
            prefetch.whole_reason = (
                "a WKV column quarter is not SGLang's GEMM bit for bit: "
                + whole.split(";")[0]
            )
            error = ""
        except Exception as e:  # gathered: the slot is then off on every rank
            error = f"{type(e).__name__}: {e}"
        error = _any_error(group, error)
        if error:
            return None, error
    elif publish:
        # collective (the mailboxes' rendezvous): every rank reaches it or none does
        prefetch = EngramPrefetch(
            engrams,
            group,
            first_layer,
            ctx.deadline_s,
            wkv_ll=use_wkv_ll,
            fused_gate=fused_gate,
        )
    # every collective below runs on the main stream, in the same order on every
    # rank; a mismatch is recorded, not raised, so no rank leaves them early
    mismatch = ""
    for w in widths:
        prefetch.poison(0xFF)
        rows = prefetch.run(ids[w])
        for i, layer in prefetch.layers.items():
            e = layer.engram
            want, _ = e.wkv(e.embed(ids[w][:, e.layer_hash_index]).flatten(-2))
            got = rows[i]
            # the exchange and the whole columns copy bits: compare them (the
            # all-reduce's sum with zeros turns a -0.0 into +0.0, so its rows compare
            # by value)
            if split_wkv:
                # another K order (split-K): SGLang's rows within rounding
                err = (
                    got.float() - want.float()
                ).norm() / want.float().norm().clamp_min(1e-30)
                same = (
                    bool(torch.isfinite(got).all())
                    and float(err) <= SPLIT_WKV_TOLERANCE
                )
            else:
                same = (
                    torch.equal(got.view(torch.int16), want.view(torch.int16))
                    if prefetch.exchange is not None or prefetch.whole
                    else torch.equal(got, want)
                )
            if not mismatch and not same:
                mismatch = f"layer {i} at {w} rows: not SGLang's rows"
    prefetch.kv = None
    error = _any_error(group, mismatch)
    if error:
        return None, error
    if tail and prefetch.exchange is not None:
        prefetch.tail, why = _build_tail(prefetch, model, ids, group)
        prefetch.tail_reason = why or "built, checked bit for bit"
    elif tail:
        prefetch.tail_reason = "needs the mailbox exchange (slot engram_publish)"
    return prefetch, ""
