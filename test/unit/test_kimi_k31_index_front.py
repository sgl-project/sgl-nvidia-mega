# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 sparse verify's folded index front on CPU: the folded projection layout the plugin asks SGLang for
(verify_binding.folded_index_layout / FOLD_INDEX_PROJECTION), the build's check that the folded rows are the
indexer's own wk / weights_proj storage (verify_spec._projection_layout), the folded pitch's projection tactics
(the unfolded pitch's, so [qkv-a | gate] stays bitwise), and that a folded profile runs no separate index-K writer
or gate GEMM. The kernel (sm103/dsa/index_front.cuh) is checked on a GB300 against the stock chain it replaces and in
serving (declared tolerance: only FP32 summation orders and the GEMM producing key/gate differ)."""

import importlib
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

from sgl_nvidia_mega.kimi_k31 import verify_binding  # noqa: E402

try:
    from sgl_nvidia_mega.kimi_k31 import verify_spec
except ImportError as error:  # SGLang or CUDA-side imports missing on this runner
    verify_spec = None
    SPEC_SKIP = str(error)
else:
    SPEC_SKIP = ""

try:
    from sgl_nvidia_mega.kimi_k31.sm103.k3.gemm import projection
except ImportError as error:  # CuTe DSL missing on this runner
    projection = None
    PROJ_SKIP = str(error)
else:
    PROJ_SKIP = ""

try:
    from sgl_nvidia_mega.kimi_k31.dsa import verify as dsa_verify
except ImportError as error:
    dsa_verify = None
    DSA_SKIP = str(error)
else:
    DSA_SKIP = ""


class FoldedLayout(unittest.TestCase):
    def test_tp8_and_tp16_rows(self):
        self.assertEqual(verify_binding.folded_index_layout(3648), (3648, 3776, 3840))
        self.assertEqual(verify_binding.folded_index_layout(2880), (2880, 3008, 3072))

    def test_rows_are_whole_projection_tiles(self):
        for base in (3648, 2880):
            rows = verify_binding.folded_index_layout(base)[2]
            self.assertEqual(rows % verify_binding.FOLDED_ROW_ALIGN, 0)
            self.assertGreaterEqual(rows, base + 160)

    def test_switch(self):
        for value, expected, main in (
            ("0", False, False),
            ("1", True, False),
            ("2", True, True),
            (None, True, False),
        ):
            env = dict(os.environ)
            env.pop("SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT", None)
            if value is not None:
                env["SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT"] = value
            with patch.dict(os.environ, env, clear=True):
                module = importlib.reload(verify_binding)
                self.assertIs(module.FOLD_INDEX_PROJECTION, expected)
                self.assertIs(module.FRONT_ON_MAIN, main)
        importlib.reload(verify_binding)


class SmallFrontSwitches(unittest.TestCase):
    def test_front_on_main_small(self):
        for fold, small_main, expected in (
            ("1", None, True),
            ("1", "1", True),
            ("1", "0", False),
            ("0", None, False),
            ("2", "0", False),
        ):
            env = dict(os.environ)
            env.pop("SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_MAIN", None)
            env["SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT"] = fold
            if small_main is not None:
                env["SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_MAIN"] = small_main
            with patch.dict(os.environ, env, clear=True):
                module = importlib.reload(verify_binding)
                self.assertIs(module.FRONT_ON_MAIN_SMALL, expected)
        importlib.reload(verify_binding)

    def test_query_after_score_switch(self):
        for value, expected in ((None, True), ("1", True), ("0", False)):
            env = dict(os.environ)
            env.pop("SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_QUERY_LATE", None)
            if value is not None:
                env["SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_QUERY_LATE"] = value
            with patch.dict(os.environ, env, clear=True):
                self.assertIs(
                    importlib.reload(verify_binding).QUERY_AFTER_SCORE_SMALL, expected
                )
        importlib.reload(verify_binding)

    def test_small_front_tma_switch(self):
        try:
            from sgl_nvidia_mega.kimi_k31.sm103.dsa import index_front
        except ImportError as error:  # SGLang missing on this runner
            self.skipTest(str(error))
        for value, expected in ((None, 1), ("1", 1), ("0", 0)):
            env = dict(os.environ)
            env.pop("SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_TMA", None)
            if value is not None:
                env["SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_TMA"] = value
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(importlib.reload(index_front).SMALL_LAYOUT, expected)
        importlib.reload(index_front)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class SmallFrontTmaBitwise(unittest.TestCase):
    """The TMA-fed SmallIndexFront (layout 1) against the cp.async ring (layout 0): q8, head gates and the stored index
    keys are bit-identical at 1-32 rows (both run the same m16n8k16 sequence; only the weight feed differs)."""

    def test_layouts_bitwise(self):
        try:
            from sgl_nvidia_mega.kimi_k31.sm103.dsa.index_front_s import load
        except ImportError as error:
            self.skipTest(str(error))
        if torch.cuda.get_device_capability() < (10, 0):
            self.skipTest("SM100+ (TMA tiles, clusters)")
        mod, dev = load(), torch.device("cuda")
        for rows in (1, 5, 8, 9, 16, 17, 18, 23, 24, 25, 30, 32):
            g = torch.Generator(device=dev).manual_seed(rows)
            projected = (torch.randn(rows, 3840, generator=g, device=dev) * 1.5).to(
                torch.bfloat16
            )
            w_qa = (1 + 0.1 * torch.randn(1536, generator=g, device=dev)).to(
                torch.bfloat16
            )
            wq_b = (torch.randn(4096, 1536, generator=g, device=dev) / 39.0).to(
                torch.bfloat16
            )
            key_w = (1 + 0.1 * torch.randn(128, generator=g, device=dev)).float()
            key_b = (0.05 * torch.randn(128, generator=g, device=dev)).float()
            slots = torch.randperm(512, generator=g, device=dev)[:rows].to(torch.int64)
            slots[::3] = -1
            outs = []
            # (layout, poll): the TP-latent poll path (L14) of both layouts reads the same published rows
            for layout, poll in ((0, 0), (1, 0), (0, 1), (1, 1)):
                q8 = torch.full((rows, 32, 128), 0x5A, dtype=torch.uint8, device=dev)
                w = torch.full((rows, 32), float("nan"), device=dev)
                cache = torch.zeros(8, 64 * 132, dtype=torch.uint8, device=dev)
                mod.run(
                    projected,
                    w_qa,
                    wq_b,
                    q8,
                    w,
                    1e-6,
                    3488,
                    3616,
                    key_w,
                    key_b,
                    1e-6,
                    cache,
                    slots,
                    poll,
                    10**9 if poll else 0,
                    layout,
                )
                outs.append((q8, w.view(torch.int32), cache))
            torch.cuda.synchronize()
            for other in outs[1:]:
                for a, b in zip(outs[0], other):
                    self.assertTrue(torch.equal(a, b), f"rows={rows}")


def _records(packed_rows, *, fold, wk_view=True, gate_view=True, layers=2):
    records = []
    for i in range(layers):
        packed = torch.empty(packed_rows, 7168, dtype=torch.bfloat16)
        if fold:
            wk = (
                packed[3648:3776]
                if wk_view
                else torch.empty(128, 7168, dtype=torch.bfloat16)
            )
            gate = (
                packed[3776:3808]
                if gate_view
                else torch.empty(32, 7168, dtype=torch.bfloat16)
            )
        else:
            wk = torch.empty(128, 7168, dtype=torch.bfloat16)
            gate = torch.empty(32, 7168, dtype=torch.bfloat16)
        attention = (packed,) + (None,) * 6 + (wk, None, None, None, gate)
        records.append(
            types.SimpleNamespace(layer_id=i, attention_kind=0, attention=attention)
        )
    records.append(
        types.SimpleNamespace(layer_id=layers, attention_kind=1, attention=(None,))
    )
    return types.SimpleNamespace(layers=tuple(records))


@unittest.skipIf(verify_spec is None, f"verify_spec unavailable: {SPEC_SKIP}")
class ProjectionLayout(unittest.TestCase):
    def setUp(self):
        parallel = types.SimpleNamespace(tp_size=8)
        self.patch = patch(
            "sglang.srt.runtime_context.get_parallel", return_value=parallel
        )
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def test_unfolded(self):
        self.assertEqual(
            verify_spec._projection_layout(_records(3648, fold=False)), (3648, None)
        )

    def test_folded(self):
        rows, front = verify_spec._projection_layout(_records(3840, fold=True))
        self.assertEqual((rows, front), (3840, (3648, 3776)))

    def test_folded_rows_must_be_the_indexer_storage(self):
        with self.assertRaisesRegex(ValueError, "not the indexer's wk"):
            verify_spec._projection_layout(_records(3840, fold=True, wk_view=False))

    def test_unknown_width(self):
        with self.assertRaisesRegex(ValueError, "folded 3840"):
            verify_spec._projection_layout(_records(3808, fold=False))

    def test_layers_must_agree(self):
        weights = _records(3840, fold=True)
        other = _records(3648, fold=False)
        mixed = types.SimpleNamespace(layers=weights.layers[:1] + other.layers)
        with self.assertRaisesRegex(ValueError, "disagree"):
            verify_spec._projection_layout(mixed)

    def test_row_view(self):
        packed = torch.empty(3840, 7168, dtype=torch.bfloat16)
        self.assertTrue(
            verify_spec._row_view_of(packed[3776:3808], packed, 3776, (32, 7168))
        )
        self.assertFalse(
            verify_spec._row_view_of(packed[3775:3807], packed, 3776, (32, 7168))
        )
        self.assertFalse(
            verify_spec._row_view_of(
                packed[3776:3808].clone(), packed, 3776, (32, 7168)
            )
        )


@unittest.skipIf(verify_spec is None, f"verify_spec unavailable: {SPEC_SKIP}")
class WidthProjection(unittest.TestCase):
    def test_front_widths_run_the_folded_projection_others_the_unfolded_rows(self):
        calls = []
        folded = types.SimpleNamespace(
            run=lambda x, out: calls.append(
                ("folded", tuple(out.shape), out.stride(0))
            ),
            kernels={5: 0, 40: 0},
        )
        unfolded = types.SimpleNamespace(
            run=lambda x, out: calls.append(
                ("unfolded", tuple(out.shape), out.stride(0))
            )
        )
        projection = verify_spec._WidthProjection(
            folded, unfolded, 3648, frozenset({5})
        )
        out = torch.empty(40, 3840)
        projection.run(torch.empty(5, 7168), out[:5])
        projection.run(torch.empty(40, 7168), out)
        self.assertEqual(
            calls, [("folded", (5, 3840), 3840), ("unfolded", (40, 3648), 3840)]
        )
        self.assertEqual(projection.kernels, {5: 0, 40: 0})

    def test_row_cap_default(self):
        self.assertEqual(verify_binding.FRONT_MAX_ROWS, 32)

    def test_small_front_serves_17_to_32_rows_by_default(self):
        self.assertEqual(verify_binding.FRONT_SMALL_MODE, "2")
        small = [r for r in range(1, 65) if verify_binding.small_front(r)]
        self.assertEqual(small, list(range(17, 33)))


@unittest.skipIf(projection is None, f"projection unavailable: {PROJ_SKIP}")
class FoldedTactics(unittest.TestCase):
    def test_folded_pitch_takes_the_unfolded_tactic(self):
        widths = {5 * b for b in range(1, 9)} | {8 * b for b in range(1, 9)}
        with patch("torch.cuda.get_device_capability", return_value=(10, 3)):
            for base, folded in ((3648, 3840), (2880, 3072)):
                for batch in sorted(widths):
                    self.assertEqual(
                        projection.projection_tactic("mla", batch, None, rows=folded),
                        projection.projection_tactic("mla", batch, None, rows=base),
                        (base, folded, batch),
                    )


@unittest.skipIf(dsa_verify is None, f"dsa.verify unavailable: {DSA_SKIP}")
class FoldedProfiles(unittest.TestCase):
    def _writer(self, front):
        calls = []
        base = types.SimpleNamespace(
            run=lambda hidden, slots: calls.append("stock writer")
        )
        core = types.SimpleNamespace(
            step=types.SimpleNamespace(sparse=1),
            front=front,
            index_stream=None,
            gate_stream=None,
        )
        writer = object.__new__(dsa_verify.SparseVerifyIndexKey)
        writer.base, writer.core, writer.packed_weight = base, core, None
        return writer, calls

    def test_folded_sparse_step_runs_no_writer(self):
        writer, calls = self._writer(front=True)
        with patch("torch.cuda.current_stream", side_effect=AssertionError("launched")):
            self.assertIsNone(
                writer.run(torch.empty(5, 7168), torch.empty(5, dtype=torch.int64))
            )
        self.assertEqual(calls, [])

    def test_dense_step_keeps_the_stock_writer(self):
        writer, calls = self._writer(front=True)
        writer.core.step = types.SimpleNamespace(sparse=0)
        writer.run(torch.empty(5, 7168), torch.empty(5, dtype=torch.int64))
        self.assertEqual(calls, ["stock writer"])

    def test_folded_profile_gates_nothing(self):
        profile = object.__new__(dsa_verify.PreparedSparseVerifyMla)
        profile.step = types.SimpleNamespace(sparse=1)
        profile.fused_index, profile.front = False, True
        profile.index_projection = types.SimpleNamespace(
            prepare_gate=lambda hidden: self.fail("gate GEMM on a folded profile")
        )
        profile.prepare_gate(torch.empty(5, 7168))

    def test_both_dcp_paths_feed_the_front_the_rank_local_slots(self):
        src = (ROOT / "sgl_nvidia_mega/kimi_k31/dsa/verify.py").read_text()
        self.assertEqual(
            src.count(
                "self.index_projection.run(\n                    projected, self.index_cache, write_slots\n"
            ),
            2,
        )
        self.assertEqual(
            src.count("if not self.packed_index_gate and not self.front:"), 2
        )

    def test_front_on_main_keeps_the_mailbox_order_of_collectives(self):
        # The front-on-main order swaps streams only: one mailbox query, one selection, then the core.
        src = (ROOT / "sgl_nvidia_mega/kimi_k31/dsa/verify.py").read_text()
        body = src[
            src.index("def _run_mailbox_front_on_main") : src.index(
                "class SparseVerifyIndexKey"
            )
        ]
        # The default branch; the query-after-score branch reorders the query on purpose.
        body = body[body.index("else:", body.index("if self.query_after_score:")) :]
        order = [
            body.index(k)
            for k in (
                "side.wait_stream(main)",
                "self.index_projection.run(",
                "mbox.query(",
                "self.selection.run(",
                "main.wait_stream(side)",
                "mbox.core(",
                "mbox.value(",
            )
        ]
        self.assertEqual(order, sorted(order))


if __name__ == "__main__":
    unittest.main()
