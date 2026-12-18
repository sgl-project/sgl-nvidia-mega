# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 DCP sparse verify top-k exchange (dsa/exchange.py, sm103/dsa/topk_exchange.cuh).

CPU cases: the setups the exchange refuses (every reason), and how the verify selection
routes a DCP step to it or to SGLang's chain.

GPU case (needs the DCP ranks, one process per GPU; not run by pytest): run this file
under a launcher that sets RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR and MASTER_PORT,
for example ``srun -N2 --ntasks-per-node=4 python test_kimi_k31_dcp_topk_exchange.py``
on two GB300 nodes of one NVLink domain. Every rank builds the exchange with
``DcpTopKExchange.create`` and SGLang's chain (top-k mode 2 candidates,
``dcp_topk_merge``, then the localize step), feeds both the same shard of the same
rows, and checks that every row selects the same set of local KV rows with the same
count, for random, tie-heavy, signed-zero, short, causal and rank-skewed rows (the
last ones fail the certificate and take the exact fallback), over more than 255 calls
(the tag wraps).
"""

import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _exchange_module():
    from sgl_nvidia_mega.kimi_k31.dsa import exchange

    return exchange


def _kernel_stub():
    """sm103.dsa.topk_exchange without importing sglang's JIT (CPU)."""
    stub = types.ModuleType("sgl_nvidia_mega.kimi_k31.sm103.dsa.topk_exchange")
    stub.RANKS, stub.TOPK, stub.MAX_POSITIONS = (8, 16), 2048, 0xFFFFFF
    stub.calls = []
    stub.dcp_topk_exchange = lambda *a, **k: stub.calls.append((a, k))
    stub.buffer_numel = lambda w, r, k, c: 2 * r * (w * (c + 2) + k)
    stub.compile_exchange = lambda *a: None
    return stub


class ExchangeReasons(unittest.TestCase):
    def reasons(self, *args):
        stub = _kernel_stub()
        with patch.dict(sys.modules, {stub.__name__: stub}):
            return _exchange_module().exchange_reasons(*args)

    def test_served_setups(self):
        for world in (8, 16):
            self.assertEqual(self.reasons(world, 2048, 64, 1040384, 64), [])

    def test_every_reason_is_listed(self):
        reasons = self.reasons(4, 1024, 0, 1 << 25, 0)
        self.assertEqual(len(reasons), 5, reasons)
        joined = "; ".join(reasons)
        for text in (
            "DCP size 4",
            "top-k 1024",
            "page size 0",
            "context length",
            "0 rows",
        ):
            self.assertIn(text, joined)

    def test_context_bound_is_the_24_bit_position(self):
        self.assertEqual(self.reasons(8, 2048, 64, 0xFFFFFF, 8), [])
        self.assertEqual(len(self.reasons(8, 2048, 64, 0xFFFFFF + 1, 8)), 1)


class SelectionRouting(unittest.TestCase):
    """A DCP step goes to the exchange when one serves its rows, else to SGLang's chain."""

    def selection(self, exchange):
        # VerifySelection only, without importing verify.py's CUDA/SGLang dependencies
        import ast

        from sgl_nvidia_mega.kimi_k31.dsa.scratch import RowScratch

        src = (ROOT / "sgl_nvidia_mega/kimi_k31/dsa/verify.py").read_text()
        node = next(
            n
            for n in ast.parse(src).body
            if isinstance(n, ast.ClassDef) and n.name == "VerifySelection"
        )
        from sgl_nvidia_mega.kimi_k31.dsa.scratch import row_buffer

        scope = {"torch": torch, "row_buffer": row_buffer}
        exec(
            compile(ast.Module(body=[node], type_ignores=[]), "verify.py", "exec"),
            scope,
        )
        scratch = RowScratch(torch.device("cpu"), 8)
        return scope["VerifySelection"](
            torch.device("cpu"), 5, topk=2048, scratch=scratch, exchange=exchange
        )

    def test_unusable_exchange_keeps_sglang_chain(self):
        exchange = types.SimpleNamespace(usable=lambda rows: rows <= 4)
        sel = self.selection(exchange)
        self.assertIsNone(sel.exchange)
        self.assertIsNone(sel.exchange_out)

    def test_usable_exchange_gets_row_buffers(self):
        exchange = types.SimpleNamespace(usable=lambda rows: rows <= 8)
        sel = self.selection(exchange)
        self.assertIs(sel.exchange, exchange)
        slots, local, counts = sel.exchange_out
        self.assertEqual(tuple(slots.shape), (5, 2048))
        self.assertEqual(tuple(local.shape), (5, 2048))
        self.assertEqual(tuple(counts.shape), (5,))
        self.assertEqual(slots.dtype, torch.int32)


class ExchangeCall(unittest.TestCase):
    def test_call_passes_the_request_table_and_deadline(self):
        stub = _kernel_stub()
        with patch.dict(sys.modules, {stub.__name__: stub}):
            ex = _exchange_module()
            obj = ex.DcpTopKExchange.__new__(ex.DcpTopKExchange)
            obj.world, obj.rank, obj.max_rows, obj.page_size = 8, 3, 40, 64
            obj.deadline_ns = 123
            obj.buffer, obj.multicast_ptr = torch.zeros(4, dtype=torch.int64), 7
            obj.peer_ptrs = torch.arange(8)
            obj.counters = torch.zeros(40, dtype=torch.int64)
            obj.fallback = torch.zeros(40, dtype=torch.int32)
            obj.union_scratch = torch.empty(40, 8 * 2048, dtype=torch.int64)
            out = (
                torch.empty(10, 2048, dtype=torch.int32),
                torch.empty(10, 2048, dtype=torch.int32),
                torch.empty(10, dtype=torch.int32),
            )
            local, counts = obj("scores", "local", "global", "table", 5, out)
            self.assertIs(local, out[1])
            self.assertIs(counts, out[2])
            args, kwargs = stub.calls[0]
            self.assertEqual(args, ("scores", "local", "global", "table"))
            self.assertEqual(kwargs["rows_per_table_row"], 5)
            self.assertEqual(kwargs["deadline_ns"], 123)
            self.assertEqual(
                (kwargs["rank"], kwargs["page_size"], kwargs["max_rows"]), (3, 64, 40)
            )
            self.assertEqual(kwargs["cand_k"], ex.CAND_K)
            self.assertEqual(kwargs["out_fallback"].shape, (10,))


# ---------------------------------------------------------------- GPU, every DCP rank


def _group():
    import torch.distributed as dist

    device = torch.device("cuda", torch.cuda.current_device())
    ranks = list(range(dist.get_world_size()))
    nccl = dist.new_group(ranks, backend="nccl")
    gloo = dist.new_group(ranks, backend="gloo")
    return types.SimpleNamespace(
        world_size=dist.get_world_size(),
        rank_in_group=dist.get_rank(),
        device=device,
        cpu_group=gloo,
        device_group=nccl,
    )


class _Reference:
    """SGLang's chain as the MK ran it: top-k mode 2 candidates (deterministic), the
    one-shot dcp_topk_merge, then the localize (own slots // world)."""

    def __init__(self, group, max_rows):
        import torch.distributed._symmetric_memory as symm_mem
        from sglang.kernels.ops.attention.dsa.dcp_topk_merge import (
            dcp_topk_merge_buffer_numel,
        )

        w, dev = group.world_size, group.device
        self.world, self.rank = w, group.rank_in_group
        self.buffer = symm_mem.empty(
            dcp_topk_merge_buffer_numel(w, max_rows, 2048, 384),
            dtype=torch.int64,
            device=dev,
        )
        self.buffer.zero_()
        torch.cuda.synchronize()
        handle = symm_mem.rendezvous(self.buffer, group.device_group.group_name)
        self.mc = handle.multicast_ptr
        self.peers = torch.tensor(handle.buffer_ptrs, dtype=torch.int64, device=dev)
        self.counters = torch.zeros(max_rows, dtype=torch.int64, device=dev)
        self.fallback = torch.zeros(max_rows, dtype=torch.int32, device=dev)
        self.union = torch.empty((max_rows, w * 2048), dtype=torch.int64, device=dev)

    def __call__(self, logits, local_lens, global_lens, row_table, *, in_place=False):
        """``in_place``: the candidate top-k overwrites ``logits`` (as in the MK's chain)."""
        from sglang.kernels.ops.attention.dsa.dcp_topk_merge import dcp_topk_merge
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_candidates_v2
        from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
            _localize_compact_kernel,
        )

        rows = local_lens.shape[0]
        cand = torch.empty((rows, 2048, 2), dtype=torch.int32, device=logits.device)
        topk_transform_candidates_v2(
            logits if in_place else logits.clone(),
            local_lens,
            out_candidates=cand,
            dcp_size=self.world,
            dcp_rank=self.rank,
            deterministic=True,
        )
        slots = torch.empty((rows, 2048), dtype=torch.int32, device=logits.device)
        dcp_topk_merge(
            cand,
            global_lens,
            row_table,
            buffer=self.buffer,
            multicast_ptr=self.mc,
            peer_ptrs=self.peers,
            counters=self.counters,
            union_scratch=self.union,
            out_slots=slots,
            out_fallback=self.fallback[:rows],
            dcp_rank=self.rank,
            span=64 * self.world,
            cand_k=384,
        )
        local = torch.empty_like(slots)
        counts = torch.empty(rows, dtype=torch.int32, device=slots.device)
        _localize_compact_kernel[(rows,)](
            slots,
            slots.stride(0),
            local,
            local.stride(0),
            counts,
            self.world,
            self.rank,
            TOPK=2048,
        )
        return slots, local, counts


def _case(kind, seed, requests, q, base_len, world, rank, device):
    """Every rank draws the same global rows and keeps its shard (position p on rank
    p % world at local position p // world)."""
    g = torch.Generator().manual_seed(seed)
    rows = requests * q
    lens = []
    for r in range(requests):
        start = (
            base_len
            if kind != "short"
            else int(torch.randint(1, 3000, (1,), generator=g))
        )
        start = max(1, start - int(torch.randint(0, 64, (1,), generator=g)))
        lens += [start + j for j in range(q)]  # causal verify rows of one request
    global_lens = torch.tensor(lens, dtype=torch.int32)
    width = -(-max(lens) // world)
    width = -(-width // 64) * 64
    total = width * world
    if kind == "ties":
        scores = torch.randint(0, 24, (rows, total), generator=g).float()
    elif kind == "zeros":
        scores = torch.randint(-1, 2, (rows, total), generator=g).float() * 0.0
        scores = torch.where(
            torch.rand((rows, total), generator=g) < 0.5, scores, -scores
        )
        scores[:, ::97] = torch.rand((rows, (total + 96) // 97), generator=g)
    elif kind == "equal":
        scores = torch.ones((rows, total))
    elif kind == "skew":
        scores = torch.randn((rows, total), generator=g)
        hot = 3 % world
        scores.view(rows, -1, world)[:, :, hot] += 4.0  # most of the top-k on one rank
    else:
        scores = torch.randn((rows, total), generator=g)
    local = scores.view(rows, width, world)[:, :, rank].contiguous()
    local_lens = (
        ((global_lens - rank + world - 1) // world).clamp(min=0).to(torch.int32)
    )
    pages = width // 64
    table = torch.stack(
        [torch.randperm(4096, generator=g)[:pages] for _ in range(requests)]
    ).to(torch.int32)
    return (
        local.to(device),
        local_lens.to(device),
        global_lens.to(device),
        table.to(device),
    )


def run_ranks():
    import datetime

    import torch.distributed as dist

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=600))
    group = _group()
    w, rank, dev = group.world_size, group.rank_in_group, group.device
    from sgl_nvidia_mega.kimi_k31.dsa.exchange import DcpTopKExchange

    max_rows = 64
    ex = DcpTopKExchange.create(
        group,
        max_rows=max_rows,
        topk=2048,
        page_size=64,
        context_length=1040384,
        deadline_ns=60 * 10**9,
    )
    assert ex is not None, "the exchange declined on this setup"
    ref = _Reference(group, max_rows)
    out = (
        torch.empty((max_rows, 2048), dtype=torch.int32, device=dev),
        torch.empty((max_rows, 2048), dtype=torch.int32, device=dev),
        torch.empty((max_rows,), dtype=torch.int32, device=dev),
    )
    shapes = [(1, 5), (2, 5), (4, 5), (8, 5), (1, 8), (8, 8)]
    kinds = ["random", "ties", "zeros", "short", "skew", "equal"]
    lens = [100_000, 8_000, 3_000, 400_000]
    calls = mismatches = fallbacks = 0
    seed = 0
    for it in range(48):
        for requests, q in shapes:
            kind = kinds[(it + requests + q) % len(kinds)]
            base = lens[it % len(lens)]
            seed += 1
            logits, local_lens, global_lens, table = _case(
                kind, seed, requests, q, base, w, rank, dev
            )
            rows = requests * q
            o = tuple(t[:rows] for t in out)
            local, counts = ex(logits, local_lens, global_lens, table, q, o)
            row_table = table.repeat_interleave(q, dim=0).contiguous()
            ref_slots, ref_local, ref_counts = ref(
                logits, local_lens, global_lens, row_table
            )
            torch.cuda.synchronize()
            calls += 1
            fallbacks += int(ex.fallback[:rows].sum())
            same_count = torch.equal(counts, ref_counts)
            a = torch.sort(torch.where(local >= 0, local, 1 << 30), dim=1).values
            b = torch.sort(
                torch.where(ref_local >= 0, ref_local, 1 << 30), dim=1
            ).values
            sa = torch.sort(torch.where(o[0] >= 0, o[0], 1 << 30), dim=1).values
            sb = torch.sort(
                torch.where(ref_slots >= 0, ref_slots, 1 << 30), dim=1
            ).values
            if not (same_count and torch.equal(a, b) and torch.equal(sa, sb)):
                mismatches += 1
                if mismatches <= 5:
                    bad = (counts != ref_counts).nonzero().flatten().tolist()
                    print(
                        f"[rank {rank}] MISMATCH call {calls} kind={kind} rows={rows} q={q} "
                        f"len={base} count rows {bad[:4]}",
                        flush=True,
                    )
            # the global selection is the union of every rank's keys: 2048 or the row length
            total = counts.clone()
            dist.all_reduce(total, group=group.device_group)
            want = global_lens.clamp(max=2048)
            assert torch.equal(total, want), (total.tolist(), want.tolist())
    result = torch.tensor([calls, mismatches, fallbacks], device=dev)
    dist.all_reduce(result, group=group.device_group)
    if rank == 0:
        print(
            f"DCP{w} top-k exchange vs SGLang chain: {int(result[0]) // w} calls per rank, "
            f"{int(result[1])} mismatched (rank, call) pairs, {int(result[2])} fallback rows",
            flush=True,
        )
    ok = int(result[1]) == 0
    if rank == 0 and int(result[2]) == 0:
        print("NOTE: no row took the certificate fallback", flush=True)
    # timing: both chains on one 100k row set, CUDA events, after warm-up
    for requests, q in [(1, 5), (4, 5), (8, 5), (1, 8), (4, 8)]:
        logits, local_lens, global_lens, table = _case(
            "random", 999, requests, q, 100_000, w, rank, dev
        )
        rows = requests * q
        o = tuple(t[:rows] for t in out)
        row_tables = torch.empty((rows, table.shape[1]), dtype=torch.int32, device=dev)
        scratch = logits.clone()

        def sglang_chain():
            # the MK's former chain: row-table copy (b > 1), candidates in place, merge, localize
            if requests > 1:
                row_tables.view(requests, q, -1).copy_(
                    table.unsqueeze(1).expand(requests, q, table.shape[1])
                )
                pt = row_tables
            else:
                pt = table.expand(q, table.shape[1])
            return ref(scratch, local_lens, global_lens, pt, in_place=True)

        times = {}
        for name, fn in (
            ("exchange", lambda: ex(logits, local_lens, global_lens, table, q, o)),
            ("sglang", sglang_chain),
        ):
            for _ in range(20):
                fn()
            torch.cuda.synchronize()
            dist.barrier(group=group.device_group)
            graph = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                fn()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            dist.barrier(group=group.device_group)
            with torch.cuda.graph(graph):
                for _ in range(24):
                    fn()
            dist.barrier(group=group.device_group)
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            dist.barrier(group=group.device_group)
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(20):
                graph.replay()
            end.record()
            torch.cuda.synchronize()
            times[name] = start.elapsed_time(end) / 20 / 24 * 1000
        t = torch.tensor([times["exchange"], times["sglang"]], device=dev)
        dist.all_reduce(t, group=group.device_group, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(
                f"rows={rows} (Breq {requests} x Q{q}, 100k ctx): per-layer selection after the "
                f"logits, graph replay, max over ranks: exchange {t[0]:.2f} us, "
                f"SGLang candidates+merge+localize {t[1]:.2f} us",
                flush=True,
            )
    dist.barrier()
    if rank == 0:
        print("RESULT", "PASS" if ok else "FAIL", flush=True)
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    if "RANK" in os.environ:
        sys.exit(run_ranks())
    unittest.main()
