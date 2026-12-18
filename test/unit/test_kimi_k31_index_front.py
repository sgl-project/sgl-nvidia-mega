# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 sparse verify's DCP index front on CPU: a profile with the front runs no separate index-K writer or
gate GEMM on its sparse steps, and both DCP mailbox schedules feed it the rank-local slots. The kernel (sm103/dsa/index_front.cuh) is checked on a GB300 against the stock chain it replaces and in
serving (declared tolerance: only FP32 summation orders and the GEMM producing key/gate differ)."""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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


class SmallFrontTmaBitwise(unittest.TestCase):
    """The TMA-fed SmallIndexFront (layout 1) against the cp.async ring (layout 0): q8, head gates and the stored index
    keys are bit-identical at 1-32 rows (both run the same m16n8k16 sequence; only the weight feed differs)."""

    def test_layouts_bitwise(self):
        try:
            from sgl_nvidia_mega.kimi_k31.sm103.dsa.index_front_s import load
        except ImportError as error:
            self.skipTest(str(error))
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (
            10,
            0,
        ):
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


class FoldedProfiles(unittest.TestCase):
    def _writer(self, front):
        calls = []
        base = types.SimpleNamespace(
            run=lambda hidden, slots: calls.append("stock writer")
        )
        core = types.SimpleNamespace(
            step=types.SimpleNamespace(sparse=1),
            front=front,
            qf=None,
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
        # _run_mailbox (inside the index stream) and both orders of _run_mailbox_front_on_main
        self.assertEqual(
            src.count(
                "self.index_projection.run(\n                    projected, self.index_cache, write_slots\n"
            ),
            1,
        )
        self.assertEqual(
            src.count(
                "self.index_projection.run(\n                projected, self.index_cache, write_slots\n"
            ),
            2,
        )
        self.assertEqual(
            src.count(
                "if self.qf is None and not self.packed_index_gate and not self.front:"
            ),
            1,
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
