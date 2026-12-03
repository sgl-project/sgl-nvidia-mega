# SPDX-License-Identifier: Apache-2.0
"""The DFlash runtime's one-launch draft block prep (L2) is used only where the target embedding has a
peer-gather table, without a noise scale or a paged ring; otherwise the separate ops run (CPU)."""

import os
import types
import unittest
from unittest.mock import patch


def _runtime(**kw):
    from sgl_nvidia_mega.kimi_k31.dflash import runtime as rt

    r = object.__new__(rt.K31DFlashRuntime)
    r._block_prep = None
    r._target_tp_rank = 1
    r._noise_embed_scale = kw.get("scale", 1.0)
    r._ring = kw.get("ring")
    r._embed_module = (
        types.SimpleNamespace(_peer_gather=kw["peer"])
        if "peer" in kw
        else (lambda ids: ids)
    )
    return rt, r


class BlockPrep(unittest.TestCase):
    def test_served_with_the_op_and_a_peer_table(self):
        rt, r = _runtime(peer="table", ring=types.SimpleNamespace(paged=False))
        with patch.object(rt, "prepare_dflash_draft_block_embed", lambda **kw: None):
            self.assertEqual(r._fused_block_prep(), "table")

    def test_the_separate_ops_otherwise(self):
        cases = (
            dict(),  # no peer-gather table
            dict(peer="table", scale=2.0),  # a noise scale
            dict(peer="table", ring=types.SimpleNamespace(paged=True)),  # a paged ring
        )
        for kw in cases:
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                rt, r = _runtime(**kw)
                with patch.object(
                    rt, "prepare_dflash_draft_block_embed", lambda **kw: None
                ):
                    self.assertIsNone(r._fused_block_prep())
        # the development switch
        rt, r = _runtime(peer="table")
        with (
            patch.object(rt, "prepare_dflash_draft_block_embed", lambda **kw: None),
            patch.dict(os.environ, {"SGLANG_NVIDIA_MEGAKERNEL_BLOCK_PREP": "0"}),
        ):
            self.assertIsNone(r._fused_block_prep())


if __name__ == "__main__":
    unittest.main()
