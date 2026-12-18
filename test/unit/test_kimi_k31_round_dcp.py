# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The K3.1 DFlash round's DCP > 1 pieces on CPU: the bindings it declares for SGLang's
draft KV ring and split aux append, the round order (the aux projection launched once
the accept's sampling kernel is queued, its store before the KDA commit), and the plan
stream's guard on the draft graph's in-place verify block."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "sgl_nvidia_mega" / "kimi_k31" / "dflash" / "runtime.py"


def _method(name):
    tree = ast.parse(RUNTIME.read_text())
    (cls,) = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "K31DFlashRuntime"
    ]
    (fn,) = [n for n in cls.body if getattr(n, "name", "") == name]
    return ast.get_source_segment(RUNTIME.read_text(), fn)


class RoundDcp(unittest.TestCase):
    def test_it_declares_the_ring_and_split_aux_bindings_sglang_offers(self):
        src = RUNTIME.read_text()
        self.assertIn('DFLASH_RING_BINDINGS = frozenset({"draft_kv_ring"})', src)
        self.assertIn(
            'DFLASH_SPLIT_AUX_BINDINGS = frozenset({"aux_project", "aux_store"})', src
        )
        self.assertIn(
            "((DFLASH_RING_BINDINGS | DFLASH_SPLIT_AUX_BINDINGS) & BINDINGS.keys())",
            src,
        )

    def test_the_split_aux_projects_after_the_sample_and_stores_before_the_commit(self):
        body = _method("_round")
        order = [
            body.index(k)
            for k in (
                "self._plan_round(",
                "self._draft(",
                "self._verify(",
                "after_sample=lambda: projected.append(",
                "self._store_split_aux(",
                "self._commit(",
                "on_publish(new_seq_lens)",
                "self._append_aux(",
            )
        ]
        self.assertEqual(order, sorted(order))

    def test_a_planned_verify_keeps_the_draft_graph_off_the_verify_inputs(self):
        hook = _method("draft_graph_tail_hook")
        self.assertLess(
            hook.index("if self._plan_stream is not None:"),
            hook.index("self._verify_block_buffer(bs)"),
        )
        plan = _method("_plan_round")
        self.assertIn("self._draft_runner.private_graph_inputs", plan)

    def test_the_ring_locations_feed_the_draft_and_the_aux(self):
        block = _method("_prepare_block")
        self.assertIn("forward_batch.out_cache_loc = ring_locs", block)
        aux = _method("_append_aux")
        self.assertIn("ring_locs\n            if ring_locs is not None", aux)


if __name__ == "__main__":
    unittest.main()
