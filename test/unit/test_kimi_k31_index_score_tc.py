# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 sparse verify's tcgen05 IndexerScore (sm103/dsa/index_score_tc) and the 64-CTA index front
(sm103/dsa/index_front_s) on CPU: their switches (the score on by default, the small front off), the widths the score serves, and
that the verify selection asks the score object which steps it serves. The kernels are checked on a GB300: the score
is bit for bit DeepGEMM's fp8_paged_mqa_logits on every row's valid range (declared numerics: same UMMA columns and
FP32 reduction); the small front's q8 / gates / index keys match FusedIndexFront's up to FP32 summation order."""

import importlib
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sgl_nvidia_mega.kimi_k31 import verify_binding  # noqa: E402
from sgl_nvidia_mega.kimi_k31.sm103.dsa import index_score_tc  # noqa: E402

DSA = ROOT / "sgl_nvidia_mega" / "kimi_k31" / "sm103" / "dsa"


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
            SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL=None,
        )
        self.assertTrue(b.INDEX_SCORE_TC)  # the tcgen05 score is the default
        self.assertFalse(b.INDEX_SCORE)
        self.assertFalse(b.FRONT_SMALL)
        b = _reload_binding(SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE="0")
        self.assertFalse(b.INDEX_SCORE_TC)  # "0": DeepGEMM
        self.assertFalse(b.INDEX_SCORE)

    def test_tc_switch_is_two(self):
        b = _reload_binding(SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE="2")
        self.assertTrue(b.INDEX_SCORE_TC)
        self.assertFalse(b.INDEX_SCORE)  # "1" stays the MK mma.sync score
        b = _reload_binding(SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE="1")
        self.assertFalse(b.INDEX_SCORE_TC)
        self.assertTrue(b.INDEX_SCORE)

    def test_small_front_switch(self):
        b = _reload_binding(SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL="1")
        self.assertTrue(b.FRONT_SMALL)
        self.assertTrue(
            b.small_front(5) and b.small_front(32) and not b.small_front(33)
        )
        b = _reload_binding(SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL=None)
        self.assertFalse(b.FRONT_SMALL)  # default "2": above 16 rows only
        self.assertTrue(
            not b.small_front(16)
            and b.small_front(17)
            and b.small_front(32)
            and not b.small_front(33)
        )
        b = _reload_binding(SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL="0")
        self.assertFalse(any(b.small_front(r) for r in range(1, 65)))

    def test_front_rows_switch(self):
        self.assertEqual(
            _reload_binding(
                SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_ROWS=None
            ).FRONT_MAX_ROWS,
            32,
        )
        self.assertEqual(
            _reload_binding(
                SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_ROWS="16"
            ).FRONT_MAX_ROWS,
            16,
        )


class Serves(unittest.TestCase):
    def test_module_bounds(self):
        self.assertTrue(index_score_tc.serves(1, 5))
        self.assertTrue(index_score_tc.serves(64, 8))
        self.assertFalse(index_score_tc.serves(1, 9))
        self.assertFalse(index_score_tc.serves(65, 5))
        self.assertFalse(index_score_tc.serves(0, 5))

    def test_object_serves_only_prepared_widths(self):
        score = index_score_tc.TcIndexerScore.__new__(index_score_tc.TcIndexerScore)
        self.assertFalse(
            score.serves(1, 5)
        )  # nothing built: never served (graph-safe fallback to DeepGEMM)
        score.widths = (5, 8)
        self.assertTrue(score.serves(4, 5))
        self.assertTrue(score.serves(8, 8))
        self.assertFalse(score.serves(1, 6))
        self.assertFalse(score.serves(65, 8))

    def test_selection_asks_the_score(self):
        try:
            from sgl_nvidia_mega.kimi_k31.dsa import verify as dsa_verify
        except ImportError as error:  # CuTe DSL / SGLang absent on this runner
            self.skipTest(str(error))
        sel = dsa_verify.VerifySelection.__new__(dsa_verify.VerifySelection)
        sel.score = SimpleNamespace(serves=lambda requests, q: q == 5)
        self.assertTrue(
            sel.score_serves(SimpleNamespace(batch_requests=2, query_width=5))
        )
        self.assertFalse(
            sel.score_serves(SimpleNamespace(batch_requests=2, query_width=8))
        )
        from sgl_nvidia_mega.kimi_k31 import verify_contract

        self.assertEqual(dsa_verify.VERIFY_SCORE_WIDTHS, (5, 6, 8))
        self.assertEqual(
            tuple(dsa_verify.VERIFY_SCORE_WIDTHS), tuple(verify_contract.SERVED_BLOCKS)
        )


class Sources(unittest.TestCase):
    def test_headers_vendorable(self):
        for stem in ("index_score_tc", "index_front_s"):
            text = (DSA / f"{stem}.cuh").read_text()
            self.assertTrue(text.isascii(), stem)
            self.assertNotIn("'''", text)
            self.assertTrue(
                text.startswith("// SPDX-License-Identifier: Apache-2.0"), stem
            )

    def test_score_source_fallback(self):
        self.assertEqual(
            index_score_tc._source_text(), (DSA / "index_score_tc.cuh").read_text()
        )


if __name__ == "__main__":
    unittest.main()
