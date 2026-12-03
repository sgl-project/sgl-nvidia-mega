# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 sparse verify's MK index score (sm103/dsa/index_score) on CPU: its development switches, the widths it
serves, and that the verify selection routes scoring to it (or keeps DeepGEMM's paged MQA logits) without changing
what the selection consumes. The kernel is checked on a GB300 against DeepGEMM's fp8_paged_mqa_logits (declared
tolerance: logits relative error <= 1e-3 and top-k set overlap >= 99.9 % per row; FP32 summation orders differ)."""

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
from sgl_nvidia_mega.kimi_k31.sm103.dsa import index_score  # noqa: E402

try:
    from sgl_nvidia_mega.kimi_k31.dsa import verify as dsa_verify
except ImportError as error:
    dsa_verify = None
    DSA_SKIP = str(error)
else:
    DSA_SKIP = ""


def _reload_binding(**env):
    saved = {k: os.environ.get(k) for k in env}
    try:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return importlib.reload(verify_binding)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class Switches(unittest.TestCase):
    def tearDown(self):
        importlib.reload(verify_binding)

    def test_defaults(self):
        b = _reload_binding(
            SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE=None,
            SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE_ROWS=None,
        )
        self.assertFalse(b.INDEX_SCORE)  # opt-in: slower than DeepGEMM on GB300
        self.assertEqual(b.INDEX_SCORE_ROWS, 64)

    def test_off(self):
        b = _reload_binding(SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE="0")
        self.assertFalse(b.INDEX_SCORE)
        b = _reload_binding(SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE="2")
        self.assertFalse(b.INDEX_SCORE)

    def test_on_and_cap(self):
        b = _reload_binding(
            SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE="1",
            SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE_ROWS="16",
        )
        self.assertTrue(b.INDEX_SCORE)
        self.assertEqual(b.INDEX_SCORE_ROWS, 16)


class Serves(unittest.TestCase):
    def test_query_width_and_requests(self):
        self.assertTrue(index_score.serves(1, 5))
        self.assertTrue(index_score.serves(8, 8))
        self.assertTrue(index_score.serves(12, 5))
        self.assertFalse(index_score.serves(1, 9))
        self.assertFalse(index_score.serves(0, 5))
        self.assertFalse(index_score.serves(65, 1))

    def test_header_is_beside_the_loader(self):
        self.assertTrue(Path(index_score.__file__).with_suffix(".cuh").is_file())


@unittest.skipIf(dsa_verify is None, f"dsa.verify unavailable: {DSA_SKIP}")
class Routing(unittest.TestCase):
    def _selection(self, score):
        sel = object.__new__(dsa_verify.VerifySelection)
        sel.split, sel.exchange, sel.exchange_out = None, None, None
        sel.selected = torch.empty(9, 2048, dtype=torch.int32)
        sel.row_tables = {}
        sel.score = score
        return sel

    def _step(self, q=5, b=1):
        return types.SimpleNamespace(
            batch_requests=b,
            query_width=q,
            dcp_size=1,
            score_contexts=torch.full((b, q), 100, dtype=torch.int32),
            local_contexts=None,
            score_schedule=torch.empty(1),
            causal_lengths=torch.full((b * q,), 100, dtype=torch.int32),
            topk_plan=None,
        )

    def _run(self, sel, step):
        rows = step.batch_requests * step.query_width
        calls = []
        fake_dg = types.ModuleType("deep_gemm")
        fake_dg.fp8_paged_mqa_logits = lambda *a, **k: (
            calls.append("deep_gemm") or torch.zeros(rows, 128)
        )
        topk = types.ModuleType("sglang.kernels.ops.attention.dsv4.topk")
        topk.topk_transform_paged_v2 = lambda *a, **k: calls.append("topk")
        logits = types.ModuleType("sglang.kernels.ops.attention.dsa.paged_mqa_logits")
        logits._restore_row_stride = lambda x: x
        with patch.dict(
            sys.modules,
            {
                "deep_gemm": fake_dg,
                "sglang.kernels.ops.attention.dsv4.topk": topk,
                "sglang.kernels.ops.attention.dsa.paged_mqa_logits": logits,
            },
        ):
            sel.run(
                torch.empty(rows, 32, 128),
                torch.empty(rows, 32, 1),
                torch.empty(4, 64 * 132, dtype=torch.uint8),
                torch.zeros(1, 2, dtype=torch.int32),
                step,
            )
        return calls

    def test_mk_score_when_serving(self):
        seen = []
        score = types.SimpleNamespace(
            run=lambda *a: seen.append(a) or torch.zeros(5, 128)
        )
        sel = self._selection(score)
        self.assertEqual(self._run(sel, self._step()), ["topk"])
        self.assertEqual(len(seen), 1)

    def test_deep_gemm_when_off_or_not_served(self):
        self.assertEqual(
            self._run(self._selection(None), self._step()), ["deep_gemm", "topk"]
        )
        score = types.SimpleNamespace(
            run=lambda *a: self.fail("served a 9-row request")
        )
        self.assertEqual(
            self._run(self._selection(score), self._step(q=9)), ["deep_gemm", "topk"]
        )


if __name__ == "__main__":
    unittest.main()
