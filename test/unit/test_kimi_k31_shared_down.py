# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 split shared expert on GB300 (CPU only): per step width, the SMs the
``SharedDown`` rows take from the routed experts' grid, its launch shape (queued or
persistent CTAs and their SMEM) and the experts' grid beside it, for plain decode and
target-verify steps (q rows per request)."""

from __future__ import annotations

import unittest

from sgl_nvidia_mega.kimi_k31.sm103.k3.common.policy import batch_table
from sgl_nvidia_mega.kimi_k31.sm103.k3.moe import front, shared
from sgl_nvidia_mega.kimi_k31.sm103.k3.moe.experts_runtime import (
    claimed_pairs,
    device_grids,
)

GB300_SMS = 152
KB = 1024


def plan(tp, q, requests, sms=GB300_SMS):
    """(rows, down SMs, SharedDown CTAs, SMEM per CTA, experts grid) of a step of
    ``requests`` requests at ``q`` rows each, as ``SharedFront`` and ``PreparedMoE``
    set them up; None past the rows when the shared expert is not split."""
    rows, verify = requests * q, q > 1
    cut = front.down_sms(tp, q).get(rows) if batch_table(front.FUSED).get(rows) else 0
    if not cut:
        return rows, None
    wider = batch_table(front.CLAIMED_SPLITS[tp][verify])
    split = wider.get(rows, cut) if claimed_pairs(tp, rows, verify) else cut
    default, grids = device_grids(tp, sms)
    grid = min(grids.get(rows, default), sms - split)
    return (rows, split, *shared.down_shape(tp, rows, split, verify), grid)


def cut_grid(tp, q, rows, sms=GB300_SMS):
    """The grid whose static split cuts the claimed experts' FC1 tiles
    (``PersistentExperts.cuts``, set by ``PreparedMoE``)."""
    default, grids = device_grids(tp, sms)
    return min(grids.get(rows, default), sms - front.down_sms(tp, q)[rows])


class SharedDownPlanTest(unittest.TestCase):
    def test_tp8_verify_q5(self):
        # K4 drafts: q = 5 rows per request.
        expected = {
            1: (5, None),  # B<=8: the split-K chain, no SharedDown
            2: (10, 8, 8, 200 * KB, 144),
            3: (15, 6, shared.ROWS, 64 * KB, 146),
            4: (20, 6, 6, 200 * KB, 146),  # beside the claimed experts
            5: (25, 4, 4, 200 * KB, 148),
            6: (30, 4, 4, 200 * KB, 148),
            7: (35, 3, 3, 200 * KB, 149),
            8: (40, 3, 3, 200 * KB, 149),
        }
        for requests, row in expected.items():
            with self.subTest(requests=requests):
                self.assertEqual(plan(8, 5, requests), row)

    def test_tp8_verify_q8(self):
        # K7 drafts: q = 8 rows per request.
        expected = {
            1: (8, None),
            2: (16, 6, shared.ROWS, 64 * KB, 146),
            3: (24, 6, 6, 200 * KB, 146),  # beside the claimed experts
            4: (32, 4, 4, 200 * KB, 148),
            5: (40, 3, 3, 200 * KB, 149),
            8: (64, 3, 3, 200 * KB, 149),
        }
        for requests, row in expected.items():
            with self.subTest(requests=requests):
                self.assertEqual(plan(8, 8, requests), row)

    def test_tp8_verify_claimed_experts_keep_the_static_k_split(self):
        # 17-24 verify rows: SharedDown on 6 persistent SMs, the claimed experts on the
        # 146 left, their FC1 K segments still cut as the 148-CTA static engine's.
        for rows in range(9, 65):
            with self.subTest(rows=rows):
                _, split, ctas, _, grid = plan(8, rows, 1)  # verify: one request
                wide = 17 <= rows <= 24
                self.assertEqual((split, ctas) == (6, 6), wide)  # persistent on 6
                self.assertEqual(cut_grid(8, rows, rows) - grid, 2 if wide else 0)
        # Plain decode keeps SPLITS' SMs and grid.
        for rows in range(9, 65):
            with self.subTest(rows=rows):
                self.assertEqual(cut_grid(8, 1, rows), plan(8, 1, rows)[-1])

    def test_tp8_verify_9_to_12_rows_take_8_sms(self):
        for rows in range(9, 13):
            with self.subTest(rows=rows):
                self.assertEqual(plan(8, rows, 1), (rows, 8, 8, 200 * KB, 144))

    def test_tp8_plain_decode_unchanged(self):
        down = front.down_sms(8, 1)
        for rows in range(9, 65):
            split = 6 if rows <= 12 else 4 if rows <= 24 else 3 if rows <= 32 else 2
            with self.subTest(rows=rows):
                self.assertEqual(down[rows], split)
        self.assertEqual(plan(8, 1, 10), (10, 6, 6, 200 * KB, 146))
        self.assertEqual(plan(8, 1, 16), (16, 4, shared.ROWS, 64 * KB, 148))
        self.assertEqual(plan(8, 1, 32), (32, 3, 3, 200 * KB, 149))
        self.assertEqual(plan(8, 1, 64), (64, 2, 2, 200 * KB, 150))

    def test_tp16_never_queued(self):
        for q in (1, 5):
            down = front.down_sms(16, q)
            for rows in range(9, 65):
                with self.subTest(q=q, rows=rows):
                    ctas, budget = shared.down_shape(16, rows, down[rows])
                    self.assertEqual((ctas, budget), (down[rows], shared.DOWN_BUDGET))

    def test_persistent_grid_limits(self):
        # Each persistent CTA owns whole 64-row tiles of the 7168 down rows.
        self.assertEqual(shared.down_shape(8, 40, shared.ROWS), (shared.ROWS, 200 * KB))
        for sms in (0, shared.ROWS + 1):
            with (
                self.subTest(sms=sms),
                self.assertRaisesRegex(ValueError, "SharedDown"),
            ):
                shared.down_shape(8, 40, sms)
        # Queued batches launch ROWS one-tile CTAs whatever the reservation.
        self.assertEqual(shared.down_shape(8, 20, 0), (shared.ROWS, 96 * KB))

    def test_one_persistent_cta_per_sm(self):
        # The persistent SMEM budget leaves no room for a second CTA on the SM, so
        # ``sms`` CTAs occupy exactly the SMs the experts' grid leaves.
        self.assertGreater(2 * shared.DOWN_BUDGET, 228 * KB)
        self.assertLessEqual(2 * 96 * KB, 228 * KB)  # queued CTAs: two per SM


if __name__ == "__main__":
    unittest.main()
