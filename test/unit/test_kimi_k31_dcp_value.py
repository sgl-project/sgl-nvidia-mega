# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 sparse-verify DcpValue on CPU: the build-time decision, the launches of one DCP sparse layer with and
without it, and the mailbox's row ranges and parities."""

import ast
import contextlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sgl_nvidia_mega.kimi_k31 import targets
from sgl_nvidia_mega.kimi_k31.dsa import dcp_value

ROOT = Path(__file__).resolve().parents[2] / "sgl_nvidia_mega/kimi_k31/dsa"
ROWS, Q, HEADS, SIZE, PAD, PITCH = 5, 5, 12, 8, 128, 3648
WIDTHS = (5, 10, 15, 20, 25, 30, 35, 40)


def _run_method():
    """``PreparedSparseVerifyMla.run`` and the methods it calls, without verify.py's GPU imports."""
    names = ("run", "early_gather", "join_at_core")
    body = [
        n
        for c in ast.parse((ROOT / "verify.py").read_text()).body
        if isinstance(c, ast.ClassDef) and c.name == "PreparedSparseVerifyMla"
        for n in c.body
        if getattr(n, "name", "") in names
    ]
    return ast.Module(body=body, type_ignores=[])


class Lines:
    """A logger that keeps (level, formatted text)."""

    def __init__(self):
        self.lines = []

    def info(self, text, *args):
        self.lines.append(("info", text % args))

    def text(self, level=None):
        return [t for lv, t in self.lines if level in (None, lv)]


class Decision(unittest.TestCase):
    """The build-time decision reads the server's configuration, nothing a rank could hold alone."""

    def test_it_serves_rubin_at_dcp8_with_12_heads_a_rank(self):
        self.assertTrue(dcp_value.decide(8, 12, targets.RUBIN))
        for size, heads, target in (
            (1, 96, targets.RUBIN),
            (8, 12, targets.GB300),
            (16, 6, targets.RUBIN),
            (8, 6, targets.RUBIN),
        ):
            self.assertFalse(dcp_value.decide(size, heads, target))

    def build(self, *, group_rank=3, agree=None, target=targets.RUBIN):
        calls = []
        group = types.SimpleNamespace(
            world_size=8, rank_in_group=group_rank, device_group="device-group"
        )

        def box(*args, **kwargs):
            calls.append(("box", args, kwargs))
            return types.SimpleNamespace(size=8, rank=3, heads=12)

        def megakernel_agree(value, *, what, group=None):
            calls.append(("agree", value, what, group))
            if agree is not None:
                raise agree

        binding = types.ModuleType("sglang.srt.kernel_plugins.nvidia.binding")
        binding.megakernel_agree = megakernel_agree
        context = types.ModuleType("sglang.srt.runtime_context")
        context.get_parallel = lambda: types.SimpleNamespace(dcp_group=group)
        spec = types.ModuleType("sgl_nvidia_mega.kimi_k31.k3.spec")
        spec._deadline_ns = lambda seconds: int(seconds * 1e9)
        module = types.SimpleNamespace(DcpPartialBox=box)
        base = types.SimpleNamespace(heads=12, device=torch.device("cpu"))
        properties = types.SimpleNamespace(multi_processor_count=212)
        modules = {
            binding.__name__: binding,
            context.__name__: context,
            spec.__name__: spec,
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(targets, "current", lambda: target),
            patch.object(targets, "module", lambda suffix: module),
            patch.object(
                torch.cuda, "get_device_properties", lambda device: properties
            ),
        ):
            shared = dcp_value.build(base, WIDTHS, 5, 30.0, lambda: (8, 3))
        return shared, calls, group

    def test_a_server_it_does_not_serve_builds_nothing(self):
        shared, calls, _ = self.build(target=targets.GB300)
        self.assertIsNone(shared)
        self.assertEqual(calls, [])

    def test_the_ranks_agree_before_the_mailbox_is_made(self):
        shared, calls, group = self.build()
        self.assertEqual([c[0] for c in calls], ["agree", "box"])
        _, value, what, where = calls[0]
        self.assertEqual(value, (WIDTHS, 5, 30_000_000_000))
        self.assertIn("DcpValue", what)
        self.assertIs(where, group)
        _, args, kwargs = calls[1]
        self.assertEqual(args[0], "device-group")
        self.assertEqual(args[2:], (8, 3, 12, WIDTHS))
        self.assertEqual(kwargs, {})
        self.assertEqual((shared.sms, shared.deadline_ns), (212, 30_000_000_000))

    def test_a_disagreement_or_another_group_raises_before_anything_is_made(self):
        with self.assertRaisesRegex(RuntimeError, "ranks differ"):
            self.build(agree=RuntimeError("the ranks differ"))
        with self.assertRaisesRegex(RuntimeError, "is not the attention group"):
            self.build(group_rank=4)


def _shared(widths=(ROWS,)):
    row0, cap = {}, 0
    for rows in sorted(widths):
        row0[rows], cap = cap, cap + rows
    box = types.SimpleNamespace(
        size=SIZE, rank=3, heads=HEADS, cap=cap, row0=row0, parities=2
    )
    shared = dcp_value.DcpValueShared(
        box,
        types.SimpleNamespace(),
        torch.device("cpu"),
        widths,
        Q,
        30_000_000_000,
        212,
    )
    shared.views = (
        tuple((f"box{p}", f"lbox{p}", f"parity{p}") for p in range(box.parities)),
        ("peers", "lse_peers"),
        "rank3",
    )
    return shared


class Launches(unittest.TestCase):
    """One DCP sparse layer through ``PreparedSparseVerifyMla.run``: what is launched, in which order, with
    which arguments, with and without DcpValue."""

    def layer(self, shared, *, index=0, capturing=False, partial=None):
        order, launched = [], {}

        class Stream:
            def __init__(self, name):
                self.name = name

            def wait_stream(self, other):
                pass

        main = Stream("main")
        cuda = types.SimpleNamespace(
            current_stream=lambda device: main,
            stream=lambda stream: contextlib.nullcontext(),
            Event=object,
        )
        scope = {
            "torch": types.SimpleNamespace(cuda=cuda, uint8=torch.uint8),
            "to_cute": lambda tensor, *a: tensor,
            "stream": lambda device: "s",
            "_EARLY_QAG_LOGGED": [True],
            "DCP_SHARDED": types.SimpleNamespace(
                _TOPK_MERGE=types.SimpleNamespace(usable=lambda rows: True)
            ),
            "logger": Lines(),
            # DcpValue's target: the selection runs beside the direct query gather
            "targets": types.SimpleNamespace(current=lambda: targets.RUBIN),
        }
        exec(compile(_run_method(), "verify.py", "exec"), scope)

        core_partial = (
            torch.ones((ROWS, 1, PAD, 512), dtype=torch.bfloat16)
            if partial is None
            else partial
        )
        core_lse = torch.zeros((ROWS, PAD))
        counts = torch.ones(ROWS, dtype=torch.int32)

        def run_core(*args):
            order.append("core+fixup")
            return core_partial, core_lse

        def run_core_unfixed(*args):
            order.append("core")
            return core_partial, core_lse

        def merge_heads(partial, lse):
            order.append("merge")
            launched.setdefault("merge", []).append((partial, lse))
            return "latent"

        def value(*args):
            order.append("value")
            launched.setdefault("value", []).append(args)
            args[4].fill_(2.0)  # the default result

        def kernel(*args):
            order.append("dcp_value")
            launched.setdefault("dcp_value", []).append(args)
            args[11].fill_(2.0)

        base = types.SimpleNamespace(
            kernels={(ROWS, Q): (lambda *a: order.append("query"), 0, "q", 0)},
            views=(0, 1, 2, 3, "uv", 5, 6),
            eps=0,
            query_views=(),
            device="cuda:0",
            query_scratch=torch.zeros((ROWS, 4)),
            stock_scales=(1, 1),
            heads=HEADS,
        )
        event = types.SimpleNamespace(record=lambda: None)
        core = types.SimpleNamespace(
            base=base,
            step=types.SimpleNamespace(sparse=1, dcp_size=SIZE, local_slots=0),
            dcp_size=SIZE,
            index_stream=Stream("index"),
            gate_stream=Stream("gate"),
            fold_key=False,
            packed_index_gate=True,
            fused_index=True,
            hidden=0,
            index_cache=0,
            index_projection=types.SimpleNamespace(run=lambda h, p: ("iq", "gates")),
            selection=types.SimpleNamespace(
                run=lambda *a, **k: order.append("select") or ("rows", counts)
            ),
            direct_qag=object(),
            _q_gathered=event,
            gather_query=lambda query, n: order.append("gather"),
            cp_mla=types.SimpleNamespace(
                run_core=run_core, run_core_unfixed=run_core_unfixed
            ),
            merge_heads=merge_heads,
            cp_values={(ROWS, Q): value},
            cp_latent="stale",
            dcp_value=None,
        )
        for name in ("early_gather", "join_at_core"):
            setattr(core, name, types.MethodType(scope[name], core))
        if shared is not None:
            core.dcp_value = shared.layer(index)
            core.dcp_value.kernels[ROWS, Q] = kernel
        projected = torch.zeros((ROWS, PITCH))
        lengths = torch.ones(ROWS // Q, dtype=torch.int32)
        out = torch.zeros((ROWS, HEADS * 128))
        host = types.SimpleNamespace(to_cute=lambda tensor, *a: tensor)
        with (
            patch.object(dcp_value, "_host", lambda: host),
            patch.object(torch.cuda, "is_current_stream_capturing", lambda: capturing),
        ):
            result = scope["run"](
                core,
                projected,
                out,
                cache=torch.zeros(4, dtype=torch.uint8),
                slots=0,
                block_table=0,
                lengths=lengths,
                q=Q,
            )
        self.assertIs(result, out)
        inputs = dict(
            partial=core_partial,
            lse=core_lse,
            counts=counts,
            projected=projected,
            lengths=lengths,
            out=out,
        )
        return order, launched, core, inputs

    DEFAULT = ["query", "gather", "select", "core+fixup", "merge", "value"]

    def test_without_it_the_layer_launches_the_default_kernels(self):
        order, launched, core, inputs = self.layer(None)
        self.assertEqual(order, self.DEFAULT)
        latent, uv, gate, lengths, out, stream = launched["value"][0]
        self.assertEqual((latent, uv, stream), ("latent", "uv", "s"))
        self.assertEqual(gate.shape, (ROWS, HEADS * 128))
        self.assertIs(lengths, inputs["lengths"])
        self.assertIs(out, inputs["out"])
        self.assertEqual(core.cp_latent, "latent")

    def test_dcp_value_is_launched_in_their_place(self):
        shared = _shared()
        order, launched, core, inputs = self.layer(shared, index=7)
        self.assertEqual(order, ["query", "gather", "select", "core", "dcp_value"])
        (args,) = launched["dcp_value"]
        self.assertEqual(len(args), 15)
        rows, lse, keys, box, lbox, peers, lse_peers, unused, uv = args[:9]
        gate, totals, out, parity, rank, stream = args[9:]
        # the real heads of the core's rows and LSE, at the core's 128-head pitch
        self.assertEqual(
            (tuple(rows.shape), rows.stride()),
            ((5, 1, 96, 512), (65536, 65536, 512, 1)),
        )
        self.assertEqual((tuple(lse.shape), lse.stride()), ((5, 1, 96), (128, 128, 1)))
        self.assertEqual(rows.data_ptr(), inputs["partial"].data_ptr())
        self.assertEqual(lse.data_ptr(), inputs["lse"].data_ptr())
        # the selection's count of every row, not a per-request length
        self.assertIs(keys, inputs["counts"])
        self.assertIs(unused, keys)
        # layer 7: parity 1
        self.assertEqual((box, lbox, parity), ("box1", "lbox1", "parity1"))
        self.assertEqual((peers, lse_peers, rank), ("peers", "lse_peers", "rank3"))
        self.assertEqual((uv, stream), ("uv", "s"))
        self.assertEqual(gate.shape, (ROWS, HEADS * 128))
        self.assertEqual(gate.data_ptr(), inputs["projected"][:, 2112:].data_ptr())
        self.assertIs(totals, inputs["lengths"])
        self.assertIs(out, inputs["out"])
        self.assertIsNone(core.cp_latent)

    def test_it_is_the_same_inside_a_capture(self):
        order, _, _, _ = self.layer(_shared(), capturing=True)
        self.assertEqual(order, ["query", "gather", "select", "core", "dcp_value"])


class State(unittest.TestCase):
    """What the row counts and the layers share: one mailbox, a row range per row count, a parity per layer."""

    def load(self):
        try:
            from sgl_nvidia_mega.kimi_k31.sm107.k3.mla import dcp
        except ImportError as error:
            self.skipTest(f"the SM107 kernels are not importable: {error}")
        return dcp

    def box(self, dcp, widths, pointers=None):
        handle = types.SimpleNamespace(buffer_ptrs=pointers or list(range(1000, 1008)))
        symm = types.SimpleNamespace(
            empty=lambda shape, dtype, device: torch.zeros(shape, dtype=dtype),
            rendezvous=lambda tensor, group: handle,
        )
        with (
            patch.object(dcp, "symm_mem", symm),
            patch.object(torch.accelerator, "synchronize", lambda device: None),
            patch.object(torch.distributed, "barrier", lambda group: None),
        ):
            return dcp.DcpPartialBox("group", torch.device("cpu"), 8, 3, 12, widths)

    def test_every_row_count_has_rows_of_its_own(self):
        dcp = self.load()
        box = self.box(dcp, WIDTHS)
        self.assertEqual(box.cap, sum(WIDTHS))
        taken = []
        for rows in WIDTHS:
            taken += range(box.row0[rows], box.row0[rows] + rows)
        self.assertEqual(sorted(taken), list(range(box.cap)))  # disjoint, no gap
        self.assertEqual(tuple(box.partial.shape), (2, 8, 180, 12, 512))
        self.assertEqual(tuple(box.lse.shape), (2, 8, 180, 12))
        # armed: every BF16 pair (+0, -0), every LSE word all ones
        self.assertTrue(bool((box.partial.view(torch.int32) == -0x80000000).all()))
        self.assertTrue(bool((box.lse.view(torch.int32) == -1).all()))
        self.assertEqual(box.peers.tolist(), list(range(1000, 1008)))

    def test_a_rank_without_an_address_refuses(self):
        dcp = self.load()
        with self.assertRaisesRegex(RuntimeError, "no address on every one of the 8"):
            self.box(dcp, WIDTHS, pointers=[1, 2, 3, 0, 5, 6, 7, 8])
        with self.assertRaisesRegex(RuntimeError, "no address"):
            self.box(dcp, WIDTHS, pointers=[1, 2, 3])

    def test_the_grid_fits_the_device_at_every_served_row_count(self):
        dcp = self.load()
        grids = {rows: dcp.DcpValue(12, 8, rows, 212, 5).grid for rows in WIDTHS}
        self.assertEqual(grids[5], (12, 1, 9))
        self.assertEqual(grids[20], (12, 2, 8))
        self.assertEqual(grids[40], (12, 3, 5))
        for rows, (heads, tiles, planes) in grids.items():
            self.assertEqual((heads, tiles), (12, -(-rows // 16)))
            # every CTA of a launch is resident at once: at most one a multiprocessor
            self.assertLessEqual(heads * tiles * planes, 212)
            # the owner plane does not push: at least one plane does
            self.assertGreaterEqual(planes, 2)
        with self.assertRaisesRegex(ValueError, "one plane of CTAs"):
            dcp.DcpValue(12, 8, 5, 12, 5)
        with self.assertRaisesRegex(ValueError, "divisor in lane"):
            dcp.DcpValue(3, 32, 5, 212, 5)

    def test_the_layers_alternate_the_parity_and_an_odd_count_refuses(self):
        shared = _shared()
        layers = [shared.layer(i) for i in range(24)]
        self.assertEqual([layer.parity for layer in layers], [0, 1] * 12)
        shared.seal()
        shared.layer(24)
        with self.assertRaisesRegex(RuntimeError, "25 sparse layers.*even number"):
            shared.seal()

    def test_the_compiled_layout_is_the_view_that_is_launched(self):
        layout = dcp_value.core_layout(40, PAD, 96)
        partial = torch.empty((40, 1, PAD, 512), dtype=torch.bfloat16)
        lse = torch.empty((40, PAD))
        rows, row_lse = dcp_value.core_rows(partial, lse, 96)
        self.assertEqual(layout[0], (tuple(rows.shape), rows.stride()))
        self.assertEqual(layout[1], (tuple(row_lse.shape), row_lse.stride()))
        self.assertEqual(layout[0], ((40, 1, 96, 512), (65536, 65536, 512, 1)))
        self.assertEqual(layout[1], ((40, 1, 96), (128, 128, 1)))

    def test_prepare_builds_once_before_capture_and_a_failure_raises(self):
        built = []

        def compile_sparse_value(*args):
            built.append(args)
            if args[2] == 10:
                raise ValueError("nvvm: out of registers")
            return f"kernel{args[2]}"

        shared = _shared(widths=(5, 10))
        shared.module = types.SimpleNamespace(
            compile_sparse_value=compile_sparse_value,
            DcpValue=lambda *a: types.SimpleNamespace(grid=(12, 1, 2)),
        )
        residency = []
        host = types.SimpleNamespace(
            layout=lambda tensor: "uv-layout",
            check_residency=lambda *args: residency.append(args),
        )
        core = types.SimpleNamespace(
            base=types.SimpleNamespace(pitches={5: PITCH, 10: PITCH}, weights=[0] * 5),
            cp_mla=types.SimpleNamespace(
                query=torch.empty((5, 1, PAD, 576), device="meta")
            ),
        )
        first, second = shared.layer(0), shared.layer(1)
        with (
            patch.object(dcp_value, "_host", lambda: host),
            patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
        ):
            first.prepare(core, 5, Q)
            second.prepare(core, 5, Q)
            self.assertEqual(first.kernels, {(5, Q): "kernel5"})
            args = built[0]
            self.assertEqual(
                args[:5], (12, 8, 5, 15, 0)
            )  # heads, DCP, rows, mailbox rows, first row
            self.assertEqual(args[5:10], ("uv-layout", PITCH, None, 212, Q))
            self.assertEqual(args[10], dcp_value.core_layout(5, PAD, 96))
            self.assertEqual(args[11], 30_000_000_000)
            self.assertEqual(len(residency), 1)  # once a row count
            self.assertEqual(residency[0][2:4], (24, 512))
            with self.assertRaisesRegex(
                RuntimeError, "10 rows failed on DCP rank 3; there is no fallback"
            ):
                first.prepare(core, 10, Q)
            with patch.object(torch.cuda, "is_current_stream_capturing", lambda: True):
                with self.assertRaisesRegex(RuntimeError, "before graph capture"):
                    second.prepare(core, 5, Q)

    def test_every_layer_has_every_kernel_before_the_first_step(self):
        shared = _shared(widths=(5, 10))
        layers = [shared.layer(i) for i in range(2)]
        for layer in layers:
            layer.kernels[5, Q] = "kernel"
        with self.assertRaisesRegex(
            RuntimeError, r"\(layer, rows\) \[\(0, 10\), \(1, 10\)\]"
        ):
            shared.check_built()
        for layer in layers:
            layer.kernels[10, Q] = "kernel"
        shared.check_built()


class Wiring(unittest.TestCase):
    """verify.py's own lines: one shared state a server, a layer object a sparse layer in layer order, the
    kernels built with the layer's other kernels, and the check that every one of them was built."""

    def built(self, shared):
        tree = ast.parse((ROOT / "verify.py").read_text())
        node = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "BuiltSparseVerify"
        )
        events = []

        class Base:
            def __init__(self, weights, deadline_s):
                self.widths, self.query_width = WIDTHS, 5
                cores = (
                    types.SimpleNamespace(device="cuda:0", name=f"core{i}")
                    for i in range(6)
                )
                self.resources = types.SimpleNamespace(
                    attention={
                        i: types.SimpleNamespace(core=core)
                        for i, core in enumerate(cores)
                    }
                )
                self.indexers = {i: f"indexer{i}" for i in range(6)}

            def prepare(self, pools):
                events.append(("prepare", pools))

        def build(base, widths, query_width, deadline_s, dcp):
            events.append(("build", base, widths, query_width, deadline_s, dcp))
            return shared

        def multi(base, weights, widths, context, split, dcp_value=None):
            events.append(("core", base, dcp_value))
            return types.SimpleNamespace(base=base, dcp_value=dcp_value)

        layout = lambda: (8, 3)  # noqa: E731
        scope = {
            "BuiltK31Verify": Base,
            "dcp_value": types.SimpleNamespace(build=build),
            "folded_key": types.SimpleNamespace(build_options=lambda weights, size: {}),
            "dcp_layout": layout,
            "MultiSparseVerifyMla": multi,
            "MultiSparseVerifyIndexKey": lambda indexer, core: ("key", indexer, core),
            "IndexWeights": lambda *a: a,
            "logger": Lines(),
        }
        exec(
            compile(ast.Module(body=[node], type_ignores=[]), "verify.py", "exec"),
            scope,
        )
        cls = scope["BuiltSparseVerify"]
        cls._build_split = lambda self, device, context_length: {}
        record = lambda i, kind: types.SimpleNamespace(  # noqa: E731
            layer_id=i,
            attention_kind=kind,
            attention=tuple(range(12)),
            attention_scalars=(0,),
        )
        # layers 1, 2, 4, 5 are sparse MLA layers; 0 and 3 are not
        weights = types.SimpleNamespace(
            layers=[record(i, 0 if i in (1, 2, 4, 5) else 1) for i in range(6)],
            context_length=4096,
        )
        return cls(weights, 30.0), events, layout

    def test_a_server_without_it_gives_the_cores_no_layer_object(self):
        built, events, layout = self.built(None)
        self.assertEqual([e[0] for e in events], ["build"] + ["core"] * 4)
        _, base, widths, query_width, deadline_s, dcp = events[0]
        self.assertEqual(base.name, "core1")  # the first sparse layer's core
        self.assertEqual((widths, query_width, deadline_s), (WIDTHS, 5, 30.0))
        self.assertIs(dcp, layout)
        self.assertTrue(all(e[2] is None for e in events[1:]))
        self.assertIsNone(built.dcp_value)
        # the sparse layers' indexers are wrapped around their cores; the other layers keep theirs
        self.assertEqual(built.indexers[1][:2], ("key", "indexer1"))
        self.assertIs(built.indexers[1][2], built.sparse_cores[1])
        self.assertEqual(built.indexers[0], "indexer0")
        built.prepare("pools")
        self.assertEqual(events[-1], ("prepare", "pools"))

    def test_every_sparse_layer_gets_its_own_in_layer_order(self):
        calls = []
        shared = types.SimpleNamespace(
            layer=lambda index: calls.append(("layer", index)) or f"layer{index}",
            seal=lambda: calls.append("seal"),
            check_built=lambda: calls.append("check_built"),
        )
        built, events, _ = self.built(shared)
        self.assertEqual(
            [(e[1].name, e[2]) for e in events if e[0] == "core"],
            [
                ("core1", "layer0"),
                ("core2", "layer1"),
                ("core4", "layer2"),
                ("core5", "layer3"),
            ],
        )
        self.assertEqual(calls, [("layer", i) for i in range(4)] + ["seal"])
        self.assertEqual(sum(e[0] == "build" for e in events), 1)
        built.prepare("pools")
        self.assertEqual(events[-1], ("prepare", "pools"))
        self.assertEqual(
            calls[-1], "check_built"
        )  # after every layer's kernels are built

    def prepare_cache(self, dcp, layer):
        body = [
            n
            for c in ast.parse((ROOT / "verify.py").read_text()).body
            if isinstance(c, ast.ClassDef) and c.name == "PreparedSparseVerifyMla"
            for n in c.body
            if getattr(n, "name", "") == "prepare_cache"
        ]
        compiled = []
        scope = {
            "_padded_value": lambda *a, **k: compiled.append((a[0], k)) or "value",
            "layout": lambda tensor: "uv-layout",
        }
        exec(
            compile(ast.Module(body=body, type_ignores=[]), "verify.py", "exec"), scope
        )
        base = types.SimpleNamespace(
            kernels={(5, 5): 0, (10, 5): 0},
            heads=12,
            pitches={5: PITCH, 10: PITCH},
            weights=[0] * 5,
            device=types.SimpleNamespace(index=0),
            prepare_cache=lambda cache: None,
        )
        core = types.SimpleNamespace(
            base=base,
            selection=types.SimpleNamespace(rows=10),
            sparse_values={},
            cp_values={},
            cp_mla=object() if dcp else None,
            dcp_value=layer,
        )
        scope["prepare_cache"](core, "cache")
        return core, compiled

    def test_the_kernel_is_built_with_the_profiles_other_kernels(self):
        prepared = []
        layer = types.SimpleNamespace(
            prepare=lambda core, rows, q: prepared.append((core, rows, q))
        )
        core, compiled = self.prepare_cache(True, layer)
        self.assertEqual(prepared, [(core, 10, 5)])  # this profile's row count only
        self.assertEqual(sorted(core.cp_values), [(10, 5)])  # MlaValue is still built
        self.assertEqual(len(compiled), 2)
        core, compiled = self.prepare_cache(True, None)
        self.assertEqual(len(compiled), 2)
        self.assertEqual(sorted(core.cp_values), [(10, 5)])


class UnfixedCore(unittest.TestCase):
    """``CpSparseMla.run_core_unfixed`` is the decode launch of stock's ``dcp_trtllm_sparse_attention``
    (``run_core``) with its own key bound and without the zero-row fixup."""

    def test_it_launches_what_run_core_launches_but_the_key_bound_and_the_fixup(self):
        try:
            import flashinfer.decode  # noqa: F401
            from flashinfer.autotuner import autotune  # noqa: F401
        except ImportError as error:
            self.skipTest(f"FlashInfer is not importable: {error}")
        from sglang.srt.layers.attention.dsa import dsa_dcp

        from sgl_nvidia_mega.kimi_k31.dsa import mla

        rows, calls = 5, []
        output = torch.zeros((rows, 1, PAD, 512), dtype=torch.bfloat16)

        def decode(**kwargs):
            calls.append(("decode", kwargs))
            return output, None

        def fixup(*args):
            calls.append(("fixup", args))

        cp = object.__new__(mla.CpSparseMla)
        cp.max_context, cp.counter, cp.rows = 4096, torch.zeros(0), rows
        cp.workspace = torch.empty(
            mla._CP_WORKSPACE_BYTES, dtype=torch.int8, device="meta"
        )
        cp.query = torch.zeros(rows, 1, PAD, 576, dtype=torch.float8_e4m3fn)
        cp.query_starts = torch.arange(rows + 1, dtype=torch.int32)
        cache = torch.zeros(4, 64, 576, dtype=torch.uint8)
        selected = torch.zeros(rows, 2048, dtype=torch.int32)
        counts = torch.ones(rows, dtype=torch.int32)
        with (
            patch("flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla", decode),
            patch.object(dsa_dcp, "fixup_zero_kv_rows", fixup),
        ):
            stock, stock_lse = cp.run_core(cache, selected, counts, (0.5, 2.0))
            reference, calls[:] = list(calls), []
            partial, lse = cp.run_core_unfixed(cache, selected, counts, (0.5, 2.0))
        self.assertEqual([name for name, _ in calls], ["decode"])  # no fixup
        self.assertEqual([name for name, _ in reference], ["decode", "fixup"])

        def same(a, b):
            if isinstance(a, torch.Tensor):
                self.assertEqual(
                    (a.shape, a.dtype, a.stride()), (b.shape, b.dtype, b.stride())
                )
                if a.device.type != "meta" and a.numel():
                    self.assertTrue(
                        a.data_ptr() == b.data_ptr() or a.dtype == torch.float32
                    )  # the LSE is a new buffer a call
            else:
                self.assertEqual(a, b)

        self.assertEqual(set(calls[0][1]), set(reference[0][1]))
        # the pool's context bounds stock's call; the unfixed call's bound selects the build without a key split
        self.assertEqual(reference[0][1].pop("max_seq_len"), 4096)
        self.assertEqual(calls[0][1].pop("max_seq_len"), 256)
        for name, value in reference[0][1].items():
            with self.subTest(argument=name):
                same(calls[0][1][name], value)
        self.assertEqual((partial.shape, lse.shape), (stock.shape, stock_lse.shape))
        self.assertEqual(partial.data_ptr(), stock.data_ptr())


if __name__ == "__main__":
    unittest.main()
