# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 routed experts' in-kernel next-weights L2 prefetch (``ahead``, CPU only):
the TP8 rows that take it run the incremental ``stream`` producer (<= 8 rows) or the
claimed work list (> 8 rows), both of which issue the table; the table is static (no
environment switch), and the (address, bytes) ranges are the weights' spans in order,
capped and 16-byte aligned, as vLLM's ``EXPERTS_AHEAD`` builds them."""

from __future__ import annotations

import os
import unittest
from unittest import mock

import torch

from sgl_nvidia_mega.kimi_k31.sm103.k3.moe import experts_runtime, prepared
from sgl_nvidia_mega.kimi_k31.sm103.k3.moe.experts import PREFETCH_ROWS, ExpertsKernel


class ExpertsAheadTest(unittest.TestCase):
    def test_table_rows_run_a_prefetching_producer(self):
        caps = prepared.ahead_caps(8)
        self.assertTrue(caps)
        for rows, cap in caps.items():
            if rows > 8:
                with self.subTest(rows=rows):
                    claimed = experts_runtime.claimed_pairs(8, rows, True)
                    self.assertGreater(claimed, 0)
                    self.assertGreater(cap, 0)
                    capacity = 1 << (rows - 1).bit_length()
                    kernel = ExpertsKernel(
                        8, capacity, 896, 152, True, claimed=claimed, prefetch=True
                    )
                    self.assertTrue(kernel.prefetch and kernel.claimed)
                continue
            with self.subTest(rows=rows):
                self.assertTrue(experts_runtime.streamed(rows))
                self.assertEqual(experts_runtime.claimed_pairs(8, rows, True), 0)
                self.assertGreater(cap, 0)
                capacity = 1 << (rows - 1).bit_length()
                walk = experts_runtime.static(rows), experts_runtime.dynamic(rows)
                kernel = ExpertsKernel(
                    8, capacity, 896, 136, True, True, static=walk[0],
                    dynamic=walk[1], prefetch=True,
                )  # fmt: skip
                self.assertTrue(kernel.prefetch and kernel.streamed)
        self.assertEqual(prepared.ahead_caps(16), {})

    def test_claimed_engine_takes_the_table(self):
        kernel = ExpertsKernel(8, 16, 896, 152, True, claimed=2, prefetch=True)
        self.assertTrue(kernel.prefetch and kernel.claimed and kernel.streamed)
        # Only the producers that issue the table accept it (the B1-3 ``produce``).
        with self.assertRaises(AssertionError):
            ExpertsKernel(8, 2, 896, 136, True, stream=False, prefetch=True)

    def test_static_table(self):
        self.assertEqual(
            prepared.ahead_caps(8),
            {6: 16, 8: 16, 12: 16, 16: 16, 18: 16, 24: 16, 30: 16},
        )
        self.assertEqual(prepared.ahead_caps(16), {})
        self.assertFalse(hasattr(prepared, "AHEAD_SPEC"))
        # The removed development switch no longer changes the table.
        env = {"SGLANG_NVIDIA_MEGAKERNEL_EXPERTS_AHEAD": "4-8:32"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(
                prepared.ahead_caps(8),
                {6: 16, 8: 16, 12: 16, 16: 16, 18: 16, 24: 16, 30: 16},
            )

    def test_ranges_are_capped_spans_in_order(self):
        up = torch.empty((896, 3584), dtype=torch.bfloat16)
        projection = torch.empty((3840, 7168), dtype=torch.bfloat16)
        ranges = prepared.weight_ranges((up,))
        self.assertEqual(ranges, [(up.data_ptr(), 896 * 3584 * 2)])
        capped = prepared.weight_ranges((projection,), 16 * 1024**2)
        self.assertEqual(capped, [(projection.data_ptr(), 16 * 1024**2)])
        both = prepared.weight_ranges((up, projection), 7 * 1024**2)
        self.assertEqual(both[0], (up.data_ptr(), 896 * 3584 * 2))
        self.assertEqual(sum(n for _, n in both), 7 * 1024**2)
        self.assertTrue(all(n % 16 == 0 for _, n in both))
        self.assertLessEqual(len(ranges + capped), PREFETCH_ROWS)


if __name__ == "__main__":
    unittest.main()
