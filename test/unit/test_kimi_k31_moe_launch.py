# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 MoE launch order on GB300 (CPU only): per step width, whether the routing
kernel releases the routed experts at entry, whether a one-CTA kernel pregroups the
routes, whether the experts wait for the shared expert's gate/up half, and whether the
split-K shared chain runs on the urgent side stream with no tail join, for plain decode
(q = 1) and target-verify steps (q rows per request)."""

from __future__ import annotations

import unittest

from sgl_nvidia_mega.kimi_k31.sm103.k3.common.policy import batch_table
from sgl_nvidia_mega.kimi_k31.sm103.k3.moe import experts_runtime, front, prepared


def plan(tp, q, requests):
    """(rows, routing releases at entry, pregrouped, unit table releases at entry,
    experts join the gate/up half, gated shared chain) of a step of ``requests``
    requests at ``q`` rows each, as ``SharedFront`` and ``PreparedMoE`` set them up.
    The join applies to split batches only (``SharedFront.split``)."""
    rows, verify = requests * q, q > 1
    fused = rows > 8 and bool(batch_table(front.FUSED).get(rows))
    return (
        rows,
        front.route_early(tp, q, rows),
        experts_runtime.pregrouped(tp, rows, verify),
        experts_runtime.early_group(tp, rows, verify),
        bool(prepared.joins(tp, verify).get(rows, 1)),
        front.shared_gated(tp, q, rows) and not fused,
    )


class MoeLaunchPlanTest(unittest.TestCase):
    def test_tp8_verify_q5(self):
        # K4 drafts: q = 5 rows per request. Rows 5: the split-K shared chain, gated,
        # released late; 10-40: the routing kernel releases the experts, which group the
        # routes themselves and do not wait for the gate/up half.
        expected = {
            1: (5, False, False, False, True, True),
            2: (10, True, False, False, False, False),
            3: (15, True, False, False, False, False),
            4: (20, True, False, False, False, False),
            5: (25, True, False, False, False, False),
            6: (30, True, False, False, False, False),
            7: (35, True, False, False, False, False),
            8: (40, True, False, False, False, False),
        }
        for requests, row in expected.items():
            with self.subTest(requests=requests):
                self.assertEqual(plan(8, 5, requests), row)

    def test_tp8_verify_q8(self):
        # K7 drafts: q = 8 rows per request; 41-64 rows (merged front) are unchanged.
        expected = {
            1: (8, False, False, False, True, True),
            2: (16, True, False, False, False, False),
            3: (24, True, False, False, False, False),
            4: (32, True, False, False, False, False),
            5: (40, True, False, False, False, False),
            6: (48, False, False, False, True, False),
            8: (64, False, False, False, True, False),
        }
        for requests, row in expected.items():
            with self.subTest(requests=requests):
                self.assertEqual(plan(8, 8, requests), row)

    def test_tp8_plain_decode(self):
        # Grouped batches run the claimed work list (no unit-table kernel); the join
        # and routing release are unchanged.
        for rows in range(1, 65):
            with self.subTest(rows=rows):
                early, grouped, release, join, gated = plan(8, 1, rows)[1:]
                self.assertEqual(early, rows <= 2)
                self.assertFalse(grouped)
                self.assertFalse(release)
                self.assertEqual(join, not 9 <= rows <= 16)
                self.assertFalse(gated)
                self.assertEqual(experts_runtime.claimed_pairs(8, rows), 2 * (rows > 8))

    def test_tp16_unchanged(self):
        for q in (1, 5, 8):
            for rows in range(1, 65):
                with self.subTest(q=q, rows=rows):
                    early, grouped, release, join, gated = plan(16, 1, rows)[1:]
                    self.assertEqual(early, rows <= 2)
                    self.assertEqual(grouped, 9 <= rows <= 32)
                    self.assertFalse(release)
                    self.assertTrue(join)
                    self.assertFalse(gated)
                    self.assertEqual(front.route_early(16, q, rows), rows <= 2)
                    self.assertFalse(front.shared_gated(16, q, rows))

    def test_gated_batches_run_the_split_k_chain(self):
        # Gating needs the split-K chain's push kernel (the tail polls its rows);
        # the fused shared expert takes every batch past 8 rows.
        for q in (1, 5, 8):
            for rows in range(1, 65):
                if front.shared_gated(8, q, rows):
                    with self.subTest(q=q, rows=rows):
                        self.assertLessEqual(rows, 8)
                        self.assertFalse(batch_table(front.FUSED).get(rows))

    def test_released_grouped_batches_group_themselves(self):
        # A released verify batch past 8 rows never waits for a unit-table kernel
        # launched behind the routing kernel.
        for q in (5, 8):
            for rows in range(9, 65):
                if front.route_early(8, q, rows):
                    with self.subTest(q=q, rows=rows):
                        self.assertFalse(experts_runtime.pregrouped(8, rows, True))
                        self.assertFalse(prepared.joins(8, True).get(rows, 1))


if __name__ == "__main__":
    unittest.main()
