# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 folded index key in DCP sparse verify on CPU: which servers take index-K from the MLA query, what the
provider build is handed for them, and a sparse layer's launches with their streams, waits and events, under the
folded key and with the layer's own index-key chain. No kernel runs here: the launches are stand-ins."""

import contextlib
import sys
import types
import unittest
from unittest.mock import patch

import torch

from sgl_nvidia_mega.kimi_k31 import targets
from sgl_nvidia_mega.kimi_k31.dsa import folded_key as fk

try:
    from sgl_nvidia_mega.kimi_k31 import verify_spec
    from sgl_nvidia_mega.kimi_k31.dsa import verify
except ImportError:  # the GPU-only kernel packages
    verify = None

NS = types.SimpleNamespace
BF16 = torch.bfloat16
Q5_ROWS = (5, 10, 15, 20, 25, 30, 35, 40)
Q8_ROWS = (8, 16, 24, 32, 40, 48, 56, 64)
needs_verify = unittest.skipIf(verify is None, "dsa/verify.py does not import here")


class Served(unittest.TestCase):
    def test_dcp_sparse_verify_where_the_folded_query_serves_every_row_count(self):
        self.assertTrue(fk.served(8, Q5_ROWS, targets.RUBIN))
        self.assertTrue(fk.served(2, (5,), targets.RUBIN))
        self.assertTrue(fk.served(8, Q8_ROWS[:5], targets.RUBIN))

    def test_everything_else_keeps_the_layers_own_chain(self):
        self.assertFalse(fk.served(1, Q5_ROWS, targets.RUBIN))  # no DCP
        self.assertFalse(fk.served(8, Q8_ROWS, targets.RUBIN))  # 48-64 rows
        self.assertFalse(fk.served(8, (5,), targets.GB300))


def _records():
    def record(layer, kind, rows):
        weight = torch.full((rows, 7168), float(layer), dtype=BF16)
        key = torch.full((128, 7168), 9.0, dtype=BF16)
        return NS(
            layer_id=layer, attention_kind=kind, attention=[weight] + [None] * 6 + [key]
        )

    return [record(0, 1, 6288), record(1, 0, 3648), record(2, 0, 3648)]


class Pack(unittest.TestCase):
    def test_a_sparse_layers_weight_is_a_copy_with_its_key_rows_appended(self):
        records = _records()
        packed = fk.pack(records)
        self.assertIs(packed[0], records[0].attention[0])  # a KDA layer's own weight
        for index in (1, 2):
            weight, record = packed[index], records[index]
            self.assertEqual((tuple(weight.shape), weight.dtype), ((3776, 7168), BF16))
            self.assertTrue(weight.is_contiguous())
            self.assertTrue(torch.equal(weight[:3648], record.attention[0]))
            self.assertTrue(torch.equal(weight[3648:], record.attention[7]))
            self.assertNotEqual(weight.data_ptr(), record.attention[0].data_ptr())


class BuildOptions(unittest.TestCase):
    def options(self, target=targets.RUBIN, dcp_size=8, q=5, batches=(1, 2, 8)):
        packed = []
        runtime_context = NS(get_parallel=lambda: NS(tp_size=8))
        weights = NS(layers="records", query_width=q, request_batches=batches)
        with (
            patch.dict(sys.modules, {"sglang.srt.runtime_context": runtime_context}),
            patch.object(targets, "current", lambda: target),
            patch.object(
                targets, "module", lambda name: NS(PreparedIndexMla=f"{name} MLA")
            ),
            patch.object(fk, "pack", lambda layers: packed.append(layers) or ("w",)),
        ):
            return fk.build_options(weights, dcp_size), packed

    def test_served_the_packed_weights_their_pitch_and_the_folded_mla(self):
        options, packed = self.options()
        self.assertEqual(
            options,
            dict(
                projection_weights=("w",),
                mla_pitch=3776,
                mla_factory="folded_index MLA",
            ),
        )
        self.assertEqual(packed, ["records"])
        self.assertTrue(self.options(q=8, batches=(1, 2, 3, 4, 5))[0])

    def test_not_served_nothing_and_no_copy(self):
        for kwargs in (
            dict(dcp_size=1),
            dict(q=8, batches=(1, 2, 3, 4, 5, 6)),
            dict(target=targets.GB300),
        ):
            self.assertEqual(self.options(**kwargs), ({}, []), kwargs)


@needs_verify
class Build(unittest.TestCase):
    """The verify build and the sparse verify build around the folded key."""

    def base(self, **options):
        asked = []

        def build_resources(model, **kwargs):
            asked.append(kwargs)
            return NS(layers=())

        weights = NS(query_width=5, request_batches=(1, 2), context_length=4096)
        with (
            patch(
                "sgl_nvidia_mega.kimi_k31.verify_weights.WeightModel",
                lambda weights: NS(packed=["a", "b"]),
            ),
            patch.object(verify_spec, "build_resources", build_resources),
            patch.object(verify_spec, "_cuda_memory", dict),
            patch.object(verify_spec, "K31VerifyExecutor", lambda *a, **k: "executor"),
        ):
            verify_spec.BuiltK31Verify(weights, 30.0, **options)
        return asked[0]

    def test_the_provider_build_gets_the_records_weights_and_no_option(self):
        asked = self.base()
        self.assertEqual(asked["packed_projection_weights"], ("a", "b"))
        self.assertEqual((asked["batches"], asked["query_widths"]), ((5, 10), (5,)))
        self.assertFalse({"mla_pitch", "mla_factory", "mla_storage"} & set(asked))

    def test_or_the_weights_and_options_it_is_handed(self):
        asked = self.base(
            projection_weights=("A", "b"), mla_pitch=3776, mla_factory="folded"
        )
        self.assertEqual(asked["packed_projection_weights"], ("A", "b"))
        self.assertEqual((asked["mla_pitch"], asked["mla_factory"]), (3776, "folded"))

    def sparse(self, options):
        log = []

        def init(self, weights, deadline_s, **handed):
            log.append(("base build", weights, deadline_s, handed))
            self.resources, self.indexers = NS(attention={}), {}
            self.request_batches, self.query_width = (1, 2), 5

        def build_options(weights, size):
            log.append(("options", weights, size))
            return options

        weights = NS(layers=())
        with (
            patch.object(verify_spec.BuiltK31Verify, "__init__", init),
            patch.object(verify, "dcp_layout", lambda: (8, 3)),
            patch.object(verify.folded_key, "build_options", build_options),
        ):
            built = verify.BuiltSparseVerify(weights, 30.0)
        self.assertEqual(log[0], ("options", weights, 8))
        self.assertEqual(log[1], ("base build", weights, 30.0, options))
        del log[:]

        def bind(layer):
            return lambda cache, page: log.append(("bind", layer, cache, page))

        built.sparse_cores = {
            layer: NS(base=NS(bind_index_cache=bind(layer))) for layer in (3, 7)
        }
        layers = [
            NS(layer_id=3, mla=("kv3", "index3")),
            NS(layer_id=4, mla=()),
            NS(layer_id=7, mla=("kv7", "index7")),
        ]
        with patch.object(
            verify_spec.BuiltK31Verify,
            "prepare",
            lambda self, pools: log.append("base prepare"),
        ):
            built.prepare(NS(layers=layers, page_size=64))
        return built, log

    def test_a_folded_server_binds_the_index_pages_before_the_cores_are_prepared(self):
        built, log = self.sparse(dict(mla_pitch=3776, mla_factory="folded"))
        self.assertEqual(
            log,
            [("bind", 3, "index3", 64), ("bind", 7, "index7", 64), "base prepare"],
        )
        self.assertIn("folded index-K", built.summary())

    def test_any_other_server_is_the_base_build_and_the_base_prepare(self):
        built, log = self.sparse({})
        self.assertEqual(log, ["base prepare"])
        self.assertNotIn("folded", built.summary())


class Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(("wait", self.name, other.name))

    def record_event(self):
        self.log.append(("event", self.name))
        return ("event of", self.name, len(self.log))

    def wait_event(self, event):
        self.log.append(("wait event", self.name, event[1]))


class Host:
    """The streams of one sparse layer and stand-ins of its launches, which record the stream they are issued on."""

    def __init__(self):
        self.log = []
        self.main, self.index, self.gate = (
            Stream(name, self.log) for name in ("main", "index", "gate")
        )
        self.current = [self.main]

    @contextlib.contextmanager
    def on(self, stream):
        self.current.append(stream)
        try:
            yield
        finally:
            self.current.pop()

    def launch(self, name, result=None):
        def call(*args, **kwargs):
            self.log.append((name, self.current[-1].name))
            call.args.append(args)
            return result

        call.args = []
        return call

    def patched(self):
        cuda = NS(current_stream=lambda device: self.main, stream=self.on)
        fake_torch = NS(
            cuda=cuda,
            cat=torch.cat,
            empty=torch.empty,
            bfloat16=BF16,
            uint8=torch.uint8,
            mm=self.launch("packed GEMM"),
        )
        modules = {
            "flashinfer.norm": NS(layernorm=self.launch("LayerNorm")),
            "sglang.kernels.ops.kvcache.dsa_fused_store_index_cache": NS(
                fused_store_index_k_cache=self.launch("store")
            ),
        }
        stack = contextlib.ExitStack()
        stack.enter_context(patch.dict(sys.modules, modules))
        # Rubin's order: the selection runs beside the direct query gather
        stack.enter_context(patch.object(targets, "current", lambda: targets.RUBIN))
        stack.enter_context(
            patch.multiple(
                verify,
                torch=fake_torch,
                to_cute=lambda tensor, *a: tensor,
                stream=lambda device: "s",
                dcp_store_args=lambda: (),
                DCP_SHARDED=NS(_TOPK_MERGE=NS(usable=lambda rows: True)),
                _EARLY_QAG_LOGGED=[True],
            )
        )
        return stack


@needs_verify
class IndexKey(unittest.TestCase):
    """``SparseVerifyIndexKey``: a sparse layer's index-K launches with their streams."""

    def writer(self, rows, fold=False, sparse=1):
        host = Host()
        base = NS(
            weights=NS(
                projection=torch.zeros((128, 8)), norm="norm", bias="bias", eps=1e-6
            ),
            cache="cache",
            run=host.launch("stock chain"),
        )
        core = NS(
            selection=NS(rows=rows),
            index_projection=NS(weights=NS(gate=torch.zeros((32, 8)))),
            fused_index=True,
            fold_key=fold,
            packed_index_gate=False,
            step=NS(sparse=sparse),
            index_stream=host.index,
            gate_stream=host.gate,
            hidden=None,
            prepare_gate=host.launch("gate"),
        )
        key, hidden = NS(), NS(device="cuda:0")
        with host.patched():
            verify.SparseVerifyIndexKey.__init__(key, base, core)
            verify.SparseVerifyIndexKey.run(key, hidden, "slots")
        return host.log, key, core, hidden

    WAITS = [("wait", "index", "main"), ("wait", "gate", "main")]
    # prepare_gate on the gate stream (a fused index query launches nothing there)
    GATE = [("gate", "gate")]

    def test_ten_rows_run_the_stock_chain_on_the_index_stream(self):
        log, key, core, hidden = self.writer(10)
        self.assertEqual(log, self.WAITS + [("stock chain", "index")] + self.GATE)
        self.assertIs(core.hidden, hidden)
        self.assertEqual(key.base.run.args, [(hidden, "slots")])

    def test_eight_rows_pack_the_gate_into_the_stock_gemm(self):
        log, key, core, _ = self.writer(8)
        self.assertEqual(key.packed_weight.shape, (160, 8))
        self.assertTrue(core.packed_index_gate)
        self.assertEqual(
            log,
            [
                ("wait", "index", "main"),
                ("packed GEMM", "index"),
                ("LayerNorm", "index"),
                ("store", "index"),
            ],
        )

    def test_fold_a_sparse_step_launches_no_writer(self):
        for rows in (5, 8, 10, 40):
            log, key, core, hidden = self.writer(rows, fold=True)
            # the index stream is not made to wait for the layer input here
            self.assertEqual(log, [("wait", "gate", "main")] + self.GATE)
            self.assertIs(core.hidden, hidden)
            # eight rows included: nothing is packed for a writer that never launches
            self.assertIsNone(key.packed_weight)
            self.assertFalse(core.packed_index_gate)

    def test_a_dense_step_writes_on_the_callers_stream(self):
        for rows in (5, 8):
            log, _, _, _ = self.writer(rows, sparse=0)
            self.assertEqual(log, [("stock chain", "main")])


@needs_verify
class Layer(unittest.TestCase):
    """One sparse layer through ``SparseVerifyIndexKey.run`` and ``PreparedSparseVerifyMla.run``: every launch with
    the stream it is issued on, every stream wait and event, in order."""

    def layer(self, fold=False, rows=5, fused_index=True, q=5, dcp=False):
        host = Host()
        launch = host.launch
        if fused_index:
            projection = NS(run=launch("index query", ("iq", "gates")))
        else:
            projection = NS(
                prepare_gate=launch("gate GEMM"),
                project_query=launch("index query (stock chain)", ("iq", "gates")),
            )
        base = NS(
            kernels={(rows, q): (launch("MLA query"), 0, "query", 0)},
            views=(0, 1, 2, 3, "uv", 5, 6),
            eps=0,
            query_views=("index-K", "gamma", "beta", "eps") if fold else (),
            device="cuda:0",
            query_scratch=torch.zeros((rows, 4)),
            stock_scales=(1, 1),
            heads=12,
        )
        step = NS(sparse=1, dcp_size=1, causal_lengths=0)
        if dcp:
            step = NS(sparse=1, dcp_size=8, local_slots="local slots")
        core = NS(
            base=base,
            step=step,
            dcp_size=step.dcp_size,
            index_stream=host.index,
            gate_stream=host.gate,
            fold_key=fold,
            packed_index_gate=False,
            fused_index=fused_index,
            hidden=None,
            index_cache="index pages",
            index_projection=projection,
            selection=NS(run=launch("selection", ("local rows", "counts"))),
            mla=NS(
                prepare_query=launch("MLA query copy"),
                run_core=launch("sparse core"),
                output=torch.zeros((rows, 1, 16, 4)),
            ),
            sparse_values={(rows, q): launch("value")},
            # DCP: the direct query gather, which the selection does not wait for, and DcpValue
            direct_qag=object(),
            gather_query=launch("query gather"),
            dcp_value=NS(run=launch("sparse core and DcpValue")) if dcp else None,
        )
        for name in ("prepare_gate", "early_gather", "join_at_core"):
            method = getattr(verify.PreparedSparseVerifyMla, name)
            setattr(core, name, types.MethodType(method, core))
        writer = NS(run=launch("index-K writer"))
        key = NS(core=core, base=writer, packed_weight=None)
        hidden = torch.zeros((rows, 7168))
        projected = torch.zeros((rows, 3776 if fold else 3648))
        out = torch.zeros((rows, 12 * 128))
        with host.patched():
            verify.SparseVerifyIndexKey.run(key, hidden, "slots")
            # the executor launches the input projection between the two calls
            host.log.append("projection")
            result = verify.PreparedSparseVerifyMla.run(
                core,
                projected,
                out,
                cache=torch.zeros(4, dtype=torch.uint8),
                slots="slots",
                block_table="table",
                lengths=torch.ones(rows // q, dtype=torch.int32),
                q=q,
            )
        self.assertIs(result, out)
        return host.log, core, writer, hidden, projected

    JOIN = [("wait", "index", "main"), ("wait", "index", "gate")]
    REST = [
        ("selection", "index"),
        ("MLA query copy", "main"),
        ("wait", "main", "index"),
        ("sparse core", "main"),
        ("value", "main"),
    ]
    QUERY, MLA = [("index query", "index")], [("MLA query", "main")]

    def test_the_writer_ahead_of_the_index_query_on_the_index_stream(self):
        log, core, writer, hidden, projected = self.layer()
        self.assertEqual(
            log,
            [("wait", "index", "main"), ("wait", "gate", "main"), ("index-K writer", "index"), "projection"]
            + self.JOIN + self.MLA + self.QUERY + self.REST,
        )  # fmt: skip
        self.assertEqual(writer.run.args, [(hidden, "slots")])
        self.assertEqual(len(core.index_projection.run.args), 1)
        self.assertIs(core.index_projection.run.args[0][0], hidden)
        self.assertIs(core.index_projection.run.args[0][1], projected)
        # no event: nothing but the writer stores index-K
        self.assertNotIn(("event", "main"), log)

    def test_fold_no_writer_and_the_scoring_waits_for_the_mla_query(self):
        log, core, writer, hidden, projected = self.layer(fold=True)
        self.assertEqual(
            log,
            [("wait", "gate", "main"), "projection"] + self.JOIN + self.MLA + [("event", "main")] + self.QUERY
            + [("wait event", "index", "main")] + self.REST,
        )  # fmt: skip
        self.assertEqual(writer.run.args, [])
        # the index query does not wait for the MLA query
        self.assertLess(log.index(("index query", "index")), log.index(("wait event", "index", "main")))  # fmt: skip
        self.assertIs(core.index_projection.run.args[0][0], hidden)
        self.assertIs(core.index_projection.run.args[0][1], projected)

    def test_fold_under_dcp_the_query_stores_at_the_ranks_local_slots(self):
        for rows, fused in ((5, True), (40, False)):
            log, core, writer, _, _ = self.layer(
                fold=True, rows=rows, fused_index=fused, dcp=True
            )
            gate = [] if fused else [("gate GEMM", "gate")]
            query = "index query" if fused else "index query (stock chain)"
            self.assertEqual(
                log,
                [("wait", "gate", "main")] + gate + ["projection"] + self.JOIN + self.MLA
                + [("event", "main"), ("query gather", "main"), (query, "index"), ("wait event", "index", "main"),
                   ("selection", "index"), ("wait", "main", "index"), ("sparse core and DcpValue", "main")],
            )  # fmt: skip
            self.assertEqual(writer.run.args, [])
            (args,) = core.base.kernels[rows, 5][0].args
            self.assertEqual(args[6], "local slots")
            # the index-K pages and the LayerNorm follow the plain query's arguments, ahead of the stream
            self.assertEqual(args[10:], ("query", "index-K", "gamma", "beta", "eps", "s"))  # fmt: skip
            # the scoring reads the pages the query stored into
            (selection,) = core.selection.run.args
            self.assertEqual(selection[:4], ("iq", "gates", "index pages", "table"))

    def test_fold_refuses_a_dense_step(self):
        ran = []
        base = NS(run=lambda *a, **k: ran.append(k) or "out")
        for fold_key, raises in ((True, True), (False, False)):
            core = NS(step=NS(sparse=0), fold_key=fold_key, base=base)

            def call():
                return verify.PreparedSparseVerifyMla.run(
                    core, "p", "o", cache=0, slots=1, block_table=2, lengths=3
                )

            if raises:
                with self.assertRaisesRegex(
                    RuntimeError,
                    "folded index key: a verify step under DCP must be sparse",
                ):
                    call()
            else:
                self.assertEqual(call(), "out")

    def test_every_stream_the_layer_forks_is_joined_into_main(self):
        for fold, dcp in ((False, False), (True, False), (True, True)):
            log = self.layer(fold, dcp=dcp)[0]
            joined = {"main"}
            for entry in reversed(log):
                if (
                    isinstance(entry, tuple)
                    and entry[0] == "wait"
                    and entry[1] in joined
                ):
                    joined.add(entry[2])
            used = {
                e[1]
                for e in log
                if isinstance(e, tuple) and len(e) == 2 and e[0] != "event"
            }
            self.assertLessEqual(used, joined, (fold, dcp))


if __name__ == "__main__":
    unittest.main()
