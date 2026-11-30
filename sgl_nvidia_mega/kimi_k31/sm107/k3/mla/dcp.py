# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The tail of a sparse-verify MLA layer under decode context parallelism (DCP = TP, rank d owns head block d),
without collectives. Each rank's KV cache holds 1 / DCP of every context, and the sparse core (kimi_k31
dsa/verify.py) leaves every rank BF16 rows and an LSE (log2) for all DCP x H heads over its own shard.
``DcpValue`` pushes those rows to their head owner's Lamport mailbox (``DcpPartialBox``, peer stores); the
owner LSE-merges its H heads over the DCP sources, then applies W_UV and the gate.
"""

from functools import cache
from typing import Any, NamedTuple

import cutlass
import cutlass.cute as cute
import torch
import torch.distributed._symmetric_memory as symm_mem
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream

from ..common.host import fake
from ..common.mailbox import poll_at, rearm_fence_end
from ..common.primitives import (
    alloc,
    at,
    bf16x2,
    bits_float,
    div_rn,
    float_bits,
    launch,
    load_volatile,
    load_words,
    mma_into,
    no_neg_zero,
    pack_pair,
    sigmoid,
    store_relaxed,
    store_shared_words,
    store_words,
    unpack_bf16,
    wait_deadline_check,
    wait_deadline_start,
    zeros,
)

LSE_SENT = 0xFFFFFFFF  # a NaN pattern the merge never sends
# The LSE of an empty or invalid source: finite, so the merge never forms inf - inf.
EMPTY_LSE = -3.0e38
PAIR_SENT = 0x80000000  # BF16 pair (+0, -0); sent pairs have no negative zero

# Planes of CTAs (grid z) of DcpValue, where one wave of the device's SMs holds that many.
SPARSE_PLANES = 9


class Operands(NamedTuple):
    """DcpValue's launch arguments, in order (the stream follows them)."""

    rows: Any  # the core's rows [B, 1, DCP x H, 512] BF16, at the core's own head pitch
    rows_lse: Any  # their LSE [B, 1, DCP x H] FP32 (log2)
    lens: Any  # [B] the selection's key count of every row on this rank
    box: Any  # this parity's partials mailbox [DCP, CAP, H, 512]
    lbox: Any  # this parity's LSE mailbox [DCP, CAP, H]
    peers: Any  # [DCP] every rank's partials mailbox address
    lpeers: Any  # [DCP] every rank's LSE mailbox address
    unread: Any  # a slot of the launch signature the kernel does not read
    w_uv: Any  # [H, 512, 128]
    gate: Any  # [B, H x 128] at the projected rows' pitch
    totals: Any  # [B / q] the requests' full lengths
    output: Any  # [B, H x 128]
    parity: Any
    rank: Any


class DcpPartialBox:
    """DcpValue's two Lamport mailboxes: partials [P, DCP, CAP, H, 512] BF16 and LSE
    [P, DCP, CAP, H] FP32 over ``group`` (peer stores), sentinel-filled, re-armed by
    their reader. Every served row count owns a row range of its own (``row0``), so no
    slot is shared between two row counts; the two parities alternate by layer within a
    row range."""

    def __init__(self, group, device, size, rank, heads, widths):
        self.size, self.rank, self.heads = size, rank, heads
        self.parities, self.row0, self.cap = 2, {}, 0
        for rows in sorted(set(widths)):
            self.row0[rows], self.cap = self.cap, self.cap + rows
        shape = (self.parities, size, self.cap, heads)
        self.partial = symm_mem.empty(
            (*shape, 512), dtype=torch.bfloat16, device=device
        )
        self.lse = symm_mem.empty(shape, dtype=torch.float32, device=device)
        handles = [symm_mem.rendezvous(t, group) for t in (self.partial, self.lse)]
        for handle in handles:
            pointers = handle.buffer_ptrs
            if len(pointers) != size or any(int(p) <= 0 for p in pointers):
                raise RuntimeError(
                    "Kimi K3.1 DcpValue: the symmetric mailbox has no address "
                    f"on every one of the {size} DCP ranks"
                )
        i64 = dict(dtype=torch.int64, device=device)
        self.peers = torch.tensor(handles[0].buffer_ptrs, **i64)
        self.lse_peers = torch.tensor(handles[1].buffer_ptrs, **i64)
        self.partial.view(torch.int32).fill_(-0x80000000)
        self.lse.view(torch.int32).fill_(-1)
        # No rank pushes into a peer's mailbox before the peer has armed it.
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=group)


class DcpValue:
    """The DCP tail of one sparse-verify MLA layer: 512-thread CTAs on a grid of
    (head, 16 rows, plane). Rows are tokens, ``q`` per request; ``row0``: the first
    mailbox row of this batch's slots; ``deadline_ns`` > 0: both remote waits fail-stop
    once a publication is that late. Every CTA releases the PDL dependent (the o-proj)
    at entry and then waits for the core.

    Pushers (planes z > 0) send every local row and its LSE to the head owner's
    mailbox and do not read W_UV. ``lens`` holds the selection's key count of every row:
    a row whose shard selected no key is the empty source (zeros, ``EMPTY_LSE``). A
    thread pushes its LSE words before its rows, and issues the loads of all its row
    chunks before their peer stores.

    Owners (plane 0) do not push. Warp r LSE-weights row t0 + r of this head over the
    DCP sources, waiting for all LSE words before any row; the CTA merges the polled
    rows in FP32 into shared memory, re-arming what it read and reloading every fragment
    that is still armed in each pass (``mailbox.poll_at``); W_UV (BF16 MMA, FP32
    accumulation) and the sigmoid gate follow as in MlaValue: warp w owns outputs
    32 (w // 4) + 8 (w % 4) .. + 7. The merge keeps the rounding points of the kernels
    it stands for: the sum over the sources in rank order of exp2(lse - max) x row,
    divided once by max(sum of the weights, 1) (SGLang's lse_combine), one BF16
    rounding, and the sigmoid gate rounded to BF16 (MlaValue). The re-arms are relaxed
    stores and each thread fences them at the end of the kernel (common.mailbox: the
    re-arm lands before the kernel completes, and a slot's next remote write follows
    that completion).

    The grid has ``SPARSE_PLANES`` planes, fewer where that many would not fit one wave
    of the device's SMs, at least two."""

    def __init__(self, heads, size, batch, sms, q, *, row0=0, deadline_ns=0):
        self.heads, self.size, self.batch = heads, size, batch
        self.q, self.row0, self.deadline_ns = q, row0, deadline_ns
        if not size < 32:
            raise ValueError("DcpValue keeps the divisor in lane DCP of a warp")
        owners = heads * ((batch + 15) // 16)
        planes = min(SPARSE_PLANES, max(1, sms // owners))
        if planes < 2:
            raise ValueError(
                f"DcpValue at {batch} rows: one plane of CTAs, none to push"
            )
        self.grid = (heads, (batch + 15) // 16, planes)
        # The planes that push, and the threads the pushed chunks are dealt to.
        self.push_planes = planes - 1
        self.push_threads = owners * self.push_planes * 512

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, 512)

    @cute.kernel
    def kernel(self, args):
        ops = Operands(*args)
        smem = cutlass.utils.SmemAllocator()
        latent = alloc(smem, BFloat16, (16, 544), 128)
        scales = alloc(smem, Float32, (16, self.size + 1))  # + the divisor
        tid, _, _ = cute.arch.thread_idx()
        _, _, plane = cute.arch.block_idx()
        if plane == 0:
            self.owner(ops, latent, scales, tid)
        else:
            self.pusher(ops, tid)

    @cute.jit
    def pusher(self, ops, tid):
        """A push-only CTA (plane z > 0): its threads' LSE words, then their rows."""
        head, tile, plane = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        cta = ((plane - 1) * self.grid[1] + tile) * self.heads + head
        me = cta * 512 + tid
        self.push_lse(ops, me)
        self.push_rows(ops, me)

    @cute.jit
    def slot(self, ops, b, gh):
        """The mailbox slot, on its owner, of this rank's row ``b`` of global head ``gh``."""
        source = ops.parity * self.size + ops.rank
        row = source * ops.box.shape[1] + self.row0 + b
        return row * self.heads + gh % self.heads

    @cute.jit
    def push_lse(self, ops, me):
        """Thread ``me``'s LSE words to their head owners (the empty-shard rule applied)."""
        H, D, B = self.heads, self.size, self.batch
        for i in range(me, B * D * H, self.push_threads):
            b, gh = i // (D * H), i % (D * H)
            value, n = ops.rows_lse[b, 0, gh], ops.lens[b]
            bad = (value != value) | (value <= Float32(EMPTY_LSE))  # NaN, -inf
            if (n <= 0) | bad | (value >= Float32(-EMPTY_LSE)):  # or +inf
                value = Float32(EMPTY_LSE)
            slot = self.slot(ops, b, gh)
            store_relaxed(ops.lpeers[gh // H] + Int64(slot) * 4, (float_bits(value),))

    @cute.jit
    def push_rows(self, ops, me):
        """Thread ``me``'s 16 B row chunks to their head owners: every load, then every store."""
        H, D, B = self.heads, self.size, self.batch
        total: cutlass.Constexpr = B * D * H * 64
        threads: cutlass.Constexpr = self.push_threads
        count: cutlass.Constexpr = -(-total // threads)
        loaded = []
        for j in cutlass.range_constexpr(count):
            i = me + j * threads
            r, k = i // 64, i % 64  # r = b * D * H + global head
            b, gh = r // (D * H), r % (D * H)
            keys = Int32(0)
            if i < total:
                keys = ops.lens[b]
            words = (Uint32(0),) * 4
            if keys > 0:
                words = load_words(at(ops.rows, b, 0, gh, 8 * k), count=4, mutable=True)
            loaded.append(tuple(no_neg_zero(w) for w in words))
        for j in cutlass.range_constexpr(count):
            i = me + j * threads
            r, k = i // 64, i % 64
            b, gh = r // (D * H), r % (D * H)
            slot = self.slot(ops, b, gh)
            if i < total:
                store_relaxed(
                    ops.peers[gh // H] + (Int64(slot) * 512 + 8 * k) * 2, loaded[j]
                )

    @cute.jit
    def owner(self, ops, latent, scales, tid):
        """An owner CTA (plane 0): the merge of rows t0.. of this head, W_UV and the gate."""
        head, _, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        v = 32 * (warp // 4) + 8 * (warp % 4) + group
        # W_UV as B fragments in registers: 8 latent values per 32-wide chunk; A uses the same permutation.
        wb = [
            load_words(at(ops.w_uv, head, 32 * c + 8 * quarter, v), count=4)
            for c in range(16)
        ]
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        self.merge(ops, latent, scales, wb, tid)
        rearm_fence_end()

    @cute.jit
    def merge(self, ops, latent, scales, wb, tid):
        """The owner's work behind the PDL wait: rows t0.. of this head merged over the DCP sources into
        ``latent``, then W_UV and the gate into the output."""
        head, tile, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        t0 = tile * 16
        col = head * 128 + 32 * (warp // 4) + 8 * (warp % 4) + 2 * quarter
        gates = []
        for r in cutlass.range_constexpr(2):
            word = Uint32(0)
            if t0 + group + 8 * r < self.batch:
                word = load_words(
                    at(ops.gate, t0 + group + 8 * r, col), count=1, mutable=True
                )[0]
            gates.append(unpack_bf16(word))
        self.source_weights(ops, scales, head, t0, tid)
        cute.arch.sync_threads()
        self.merge_rows(ops, latent, scales, head, t0, tid)
        cute.arch.sync_threads()
        self.project(ops, latent, wb, gates, t0, col, tid)

    @cute.jit
    def source_weights(self, ops, scales, head, t0, tid):
        """Warp r: the weights exp2(lse - max) of row t0 + r of this head over the DCP sources
        (``scales[r, source]``) and the divisor max(their sum in rank order, 1) (``scales[r, DCP]``)."""
        D = self.size
        lane, warp = tid % 32, tid // 32
        if t0 + warp < self.batch:
            lse = Float32(EMPTY_LSE)
            if lane < D:
                source = at(ops.lbox, lane, self.row0 + t0 + warp, head)
                word = load_volatile(source)[0]
                started, polls = Int64(0), Int32(0)
                if word == Uint32(LSE_SENT):
                    started = wait_deadline_start(self.deadline_ns)
                while word == Uint32(LSE_SENT):
                    polls = wait_deadline_check(started, polls, self.deadline_ns)
                    word = load_volatile(source)[0]
                store_relaxed(source, (Uint32(LSE_SENT),))
                lse = bits_float(word)
            top = lse
            for shift in cutlass.range_constexpr(4, -1, -1):
                top = max(top, cute.arch.shuffle_sync_bfly(top, 1 << shift))
            weight = Float32(0)
            if lse > Float32(EMPTY_LSE):
                weight = cute.math.exp2(lse - top, fastmath=False)
            total = Float32(0)
            for s in cutlass.range_constexpr(D):
                total += cute.arch.shuffle_sync(weight, s)
            if lane == D:
                scales[warp, D] = max(total, Float32(1))
            if lane < D:
                scales[warp, lane] = weight

    @cute.jit
    def merge_rows(self, ops, latent, scales, head, t0, tid):
        """Thread (rows r and r + 8, one 16 B chunk): the weighted sum of the polled sources in rank order,
        divided once, into ``latent`` as BF16. Every fragment read is re-armed."""
        D = self.size
        chunk = tid % 64
        for half in cutlass.range_constexpr(2):
            r = tid // 64 + 8 * half
            merged = zeros(8, Float32)
            if t0 + r < self.batch:
                for s0 in cutlass.range_constexpr(0, D, 8):  # 8 polls in flight
                    sources = [
                        at(ops.box, s, self.row0 + t0 + r, head, 8 * chunk)
                        for s in range(s0, min(D, s0 + 8))
                    ]
                    got = poll_at(sources, self.deadline_ns)
                    for i in cutlass.range_constexpr(len(sources)):
                        store_relaxed(sources[i], (Uint32(PAIR_SENT),) * 4)
                        w = scales[r, s0 + i]
                        for e in cutlass.range_constexpr(4):
                            lo, hi = unpack_bf16(got[i, e])
                            merged[2 * e] += w * lo
                            merged[2 * e + 1] += w * hi
                divisor = scales[r, D]
                for e in cutlass.range_constexpr(8):
                    merged[e] = div_rn(merged[e], divisor)
            pairs = tuple(
                pack_pair(merged[2 * e], merged[2 * e + 1], policy=None)
                for e in range(4)
            )
            store_shared_words(latent.iterator + r * 544 + 8 * chunk, pairs)

    @cute.jit
    def project(self, ops, latent, wb, gates, t0, col, tid):
        """W_UV over the merged rows and the gate, into the output."""
        lane = tid % 32
        group, quarter = lane // 4, lane % 4
        parts = zeros((2, 4), Float32)  # two accumulation chains
        for c in cutlass.range_constexpr(16):
            x, y = (
                load_words(
                    latent.iterator + r * 544 + 32 * c + 8 * quarter,
                    count=4,
                    shared=True,
                )
                for r in (group, group + 8)
            )
            for s in cutlass.range_constexpr(2):
                a = (x[2 * s], y[2 * s], x[2 * s + 1], y[2 * s + 1])
                b = (wb[c][2 * s], wb[c][2 * s + 1])
                mma_into(parts[s, None], a, b, bf16=True)
        acc = [parts[0, k] + parts[1, k] for k in range(4)]
        for r in cutlass.range_constexpr(2):
            t = t0 + group + 8 * r
            if t < self.batch:
                # Padded rows may hold a NaN gate; keep inactive rows zero.
                lo, hi = Float32(0), Float32(0)
                if ops.totals[t // self.q] > 0:
                    lo, hi = (
                        Float32(BFloat16(acc[2 * r + e]))
                        * Float32(BFloat16(sigmoid(gates[r][e])))
                        for e in range(2)
                    )
                store_words(at(ops.output, t, col), (bf16x2(lo, hi),))


@cache
def compile_sparse_value(
    heads,
    size,
    batch,
    cap,
    row0,
    uv,
    pitch,
    device,
    sms,
    q,
    core,
    deadline_ns,
):
    """DcpValue of one batch of rows (``q`` per request) over a ``DcpPartialBox`` of
    ``cap`` rows, this batch's slots from row ``row0``. ``core``: the (shape, stride)
    of the sparse core's rows [B, 1, DCP x H, 512] and of their LSE [B, 1, DCP x H],
    both at the core's own head pitch. ``uv``: the (shape, stride, dtype) of W_UV;
    ``pitch``: the projected rows' (the gate follows the 2112 query / KV columns)."""
    f32, i32 = torch.float32, torch.int32
    (rows_shape, rows_stride), (lse_shape, lse_stride) = core
    if rows_shape != (batch, 1, size * heads, 512) or lse_shape != rows_shape[:3]:
        raise ValueError(
            f"DcpValue: the core's rows {rows_shape} / LSE {lse_shape} are not "
            f"[{batch}, 1, {size * heads}, 512] / [{batch}, 1, {size * heads}]"
        )
    w_uv, gate = fake(*uv), fake((batch, heads * 128), (pitch, 1))
    rows = fake(rows_shape, rows_stride)
    rows_lse = fake(lse_shape, lse_stride, f32, 4)
    lens = fake((batch,), None, i32, 4)  # the selection's key count of every row
    totals = fake((batch // q,), None, i32, 4)
    box = fake((size, cap, heads, 512))
    lbox = fake((size, cap, heads), None, f32, 4)
    peers = fake((size,), None, torch.int64, 8)  # the partials' and the LSE's alike
    output = fake((batch, heads * 128), (heads * 128, 1))
    kernel = DcpValue(heads, size, batch, sms, q, row0=row0, deadline_ns=deadline_ns)
    args = Operands(
        rows, rows_lse, lens, box, lbox, peers, peers, lens, w_uv, gate, totals, output,
        parity=Int32(0), rank=Int32(0),
    )  # fmt: skip
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args, make_fake_stream())
