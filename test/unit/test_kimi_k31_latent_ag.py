# SPDX-License-Identifier: Apache-2.0
"""K3.1 sparse verify: the TP-sharded MLA latent projection (sm103/k3/gemm/latent_push.py, dsa/latent.py), CPU checks.

The GPU checks (bitwise columns against the replicated folded projection at every served width, the box re-arm, a
late peer, the polled readers against the plain ones) need 8 GB300 GPUs over NVLink multicast: ARIA 02921b57
bench/latent_dev.py."""

import re
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    from sgl_nvidia_mega.kimi_k31.sm103.k3.gemm import latent_push
except Exception as exc:  # CuTe DSL / FlashInfer absent on the runner
    latent_push, PUSH_SKIP = None, repr(exc)
else:
    PUSH_SKIP = ""
try:
    from sgl_nvidia_mega.kimi_k31.dsa import latent
except Exception as exc:
    latent, LATENT_SKIP = None, repr(exc)
else:
    LATENT_SKIP = ""


@unittest.skipIf(latent_push is None, f"latent_push unavailable: {PUSH_SKIP}")
class LatentTiles(unittest.TestCase):
    def test_every_qkv_a_tile_once(self):
        for tp in (2, 4, 8, 16):
            covered = []
            for rank in range(tp):
                first, count = latent_push.latent_tiles(tp, rank)
                covered += list(range(first, first + count))
            self.assertEqual(covered, list(range(33)), tp)

    def test_tp8_split(self):
        self.assertEqual(
            [latent_push.latent_tiles(8, r)[1] for r in range(8)],
            [5, 4, 4, 4, 4, 4, 4, 4],
        )
        self.assertEqual(latent_push.latent_tiles(8, 6), (25, 4))

    def test_tp16_split(self):
        self.assertEqual(
            [latent_push.latent_tiles(16, r)[1] for r in range(16)], [3] + [2] * 15
        )

    def test_constants(self):
        self.assertEqual(latent_push.QKV_A_COLUMNS, 1536 + 512 + 64)
        self.assertEqual(latent_push.LATENT_CHUNKS * 8, latent_push.QKV_A_COLUMNS)
        self.assertEqual(latent_push.SENTINEL, 0x80000000)
        # 24 MLA layers a step: the parity rotation continues across steps
        self.assertEqual(24 % latent_push.PARITIES, 0)


@unittest.skipIf(latent is None, f"dsa.latent unavailable: {LATENT_SKIP}")
class Reasons(unittest.TestCase):
    TACTICS = {6: (64, 8, 4, 8), 12: (64, 16, 2, 10), 40: (64, 40, 2, 8)}

    def reasons(self, **kw):
        args = dict(
            tp=8,
            dcp_box=object(),
            folded=True,
            widths={6, 12},
            tactics=self.TACTICS,
            pitch=3840,
            mla_layers=24,
        )
        args.update(kw)
        return latent.latent_reasons(**args)

    def test_served(self):
        self.assertEqual(self.reasons(), [])

    def test_each_reason(self):
        self.assertTrue(any("mailbox" in r for r in self.reasons(dcp_box=None)))
        self.assertTrue(any("folded" in r for r in self.reasons(folded=False)))
        self.assertTrue(any("MLA layers" in r for r in self.reasons(mla_layers=25)))
        self.assertTrue(any("rows" in r for r in self.reasons(pitch=3648 + 1)))
        self.assertTrue(
            any(
                "M-tile" in r
                for r in self.reasons(widths={40}, tactics={40: (128, 40, 2, 8)})
            )
        )

    def test_row_cap(self):
        self.assertEqual(latent.LATENT_MAX_ROWS, 16)


@unittest.skipIf(latent is None, f"dsa.latent unavailable: {LATENT_SKIP}")
class Projection(unittest.TestCase):
    def test_latent_widths_return_the_box_view_others_the_base_output(self):
        calls = []
        box_view = torch.empty(6, 3840)
        base = types.SimpleNamespace(
            run=lambda x, out: calls.append(("base", x.shape[0])) or out,
            kernels={6: 0, 40: 0},
        )
        push = types.SimpleNamespace(
            run=lambda x: calls.append(("push", x.shape[0])) or box_view
        )
        projection = latent.LatentProjection(base, push, {6})
        out = torch.empty(40, 3840)
        self.assertIs(projection.run(torch.empty(6, 7168), out[:6]), box_view)
        self.assertIs(projection.run(torch.empty(40, 7168), out), out)
        self.assertEqual(calls, [("push", 6), ("base", 40)])
        self.assertEqual(projection.kernels, {6: 0, 40: 0})

    def test_folded_projection_unwraps_the_width_split(self):
        folded = object()
        self.assertIs(
            latent.folded_projection(types.SimpleNamespace(folded=folded)), folded
        )
        plain = types.SimpleNamespace(weight=None)
        self.assertIs(latent.folded_projection(plain), plain)


class Wiring(unittest.TestCase):
    def test_executor_reads_the_projection_result(self):
        src = (ROOT / "sgl_nvidia_mega/kimi_k31/verify_executor.py").read_text()
        self.assertEqual(
            src.count("projected = attn.projection.run(first, projected)"), 1
        )

    def test_verify_builds_the_box_after_the_mailbox_and_rotates_three_parities(self):
        src = (ROOT / "sgl_nvidia_mega/kimi_k31/dsa/verify.py").read_text()
        self.assertLess(
            src.index("self.dcp_box = self._build_dcp_box(weights)"),
            src.index("self._build_latent_box(weights)"),
        )
        # Whitespace-insensitive: the formatter may wrap the assignment.
        flat = re.sub(r"\s+", "", src)
        self.assertEqual(
            len(re.findall(r"parity_of\[record\.layer_id\]=\(?mla_index%3", flat)), 1
        )
        self.assertEqual(src.count("poll=rows in latent_widths"), 1)


if __name__ == "__main__":
    unittest.main()
