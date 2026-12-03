# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 routed-experts work-list schedules on GB300 (CPU only): per step width,
which schedule the TP8 experts run (static walk and dynamic FC2 claims at 4-8 rows, the
claimed work list at grouped verify widths), and the invariants that keep them
bit-identical to the static engine: a claimed FC1 tile closes its K segments exactly
where the static split over the grid cuts it, the FC2(B) balance keeps every job once,
the work-list counters return to -1 after every call, and the claimed SMEM fits."""

from __future__ import annotations

import unittest

from sgl_nvidia_mega.kimi_k31.sm103.k3.moe import experts_runtime
from sgl_nvidia_mega.kimi_k31.sm103.k3.moe.experts import ExpertsKernel

TILES, JOBS, STAGES = 6, 14, 14  # TP8: FC1 row tiles, FC2 tile pairs, FC1 K stages
GB300_SMEM = 232448  # dynamic SMEM per block (227 KiB)


def schedule(tp, q, requests):
    """(rows, static walk, dynamic FC2, claimed tile pairs) of a step."""
    rows, verify = requests * q, q > 1
    walk = experts_runtime.static(rows) and tp == 8
    return (
        rows,
        walk,
        walk and experts_runtime.dynamic(rows),
        experts_runtime.claimed_pairs(tp, rows, verify),
    )


def middle(units):
    return (units * 50 + 99) // 100 if units > 40 else units


def static_cuts(units, grid):
    """Per FC1 tile (unit-major, groups A then B), the stages (0-13) that end a K
    segment in the static engine: a CTA range ``[c * size // grid, (c + 1) * size //
    grid)`` of each group closes at its last stage, and every tile closes at 13."""
    mid, closes = middle(units), []
    for start, count in ((0, mid), (mid, units - mid)):
        size = TILES * STAGES * count
        ends = {(c + 1) * size // grid - 1 for c in range(grid)}
        for local in range(TILES * count):
            first = STAGES * local
            closes.append({ks for ks in range(STAGES) if first + ks in ends} | {13})
    return closes


def decoded_cuts(units, grid):
    """``ExpertsKernel.decode``'s segment-close mask per FC1 item, in Python."""
    mid, t0, fc1 = middle(units), TILES * middle(units), TILES * units
    out = []
    for item in range(fc1):
        local, count = (item, mid) if item < t0 else (item - t0, units - mid)
        size = TILES * STAGES * count
        first = STAGES * local
        cut_index = ((first + 1) * grid + size - 1) // size
        cut = cut_index * size // grid if cut_index < grid else size
        mask = 1 << 13
        for ks in range(13):
            if first + ks + 1 == cut:
                mask |= 1 << ks
                while cut == first + ks + 1 and cut_index < grid:
                    cut_index += 1
                    cut = cut_index * size // grid if cut_index < grid else size
        out.append({ks for ks in range(STAGES) if mask >> ks & 1})
    return out


class WorklistScheduleTest(unittest.TestCase):
    def test_tp8_verify_q5(self):
        # K4 drafts: 5 rows walk statically with dynamic FC2 claims; every grouped
        # width runs the claimed list, two tile pairs per claim.
        expected = {1: (5, True, True, 0)}
        expected.update({r: (5 * r, False, False, 2) for r in range(2, 9)})
        for requests, row in expected.items():
            with self.subTest(requests=requests):
                self.assertEqual(schedule(8, 5, requests), row)

    def test_tp8_verify_q8(self):
        expected = {1: (8, True, True, 0)}
        expected.update({r: (8 * r, False, False, 2) for r in range(2, 9)})
        for requests, row in expected.items():
            with self.subTest(requests=requests):
                self.assertEqual(schedule(8, 8, requests), row)

    def test_plain_decode_and_tp16(self):
        for rows in range(1, 65):
            with self.subTest(rows=rows):
                pairs, walk = (2 if rows > 8 else 0), 4 <= rows <= 8
                self.assertEqual(schedule(8, 1, rows), (rows, walk, walk, pairs))
                self.assertEqual(schedule(16, 1, rows)[1:], (False, False, 0))
                self.assertEqual(experts_runtime.claimed_pairs(16, rows, True), 0)

    def test_claimed_tables_cover_grouped_widths_only(self):
        for tp, (decode, verify) in experts_runtime.CLAIMED.items():
            for spec in (decode, verify):
                for rows, pairs in experts_runtime.batch_table(spec).items():
                    self.assertTrue(tp == 8 and 9 <= rows <= 64, (tp, rows))
                    self.assertIn(pairs, range(1, JOBS + 1))


class WorklistNumericsTest(unittest.TestCase):
    def test_claimed_segments_match_static_split(self):
        # Bit-identity: a claimed FC1 tile sums the same K segments, in the same
        # order, as the static owner's partials at the cut grid.
        for grid in (128, 136, 146, 148, 152):
            for units in list(range(1, 130)) + [175, 246, 319, 433, 512, 912]:
                with self.subTest(grid=grid, units=units):
                    self.assertEqual(
                        decoded_cuts(units, grid), static_cuts(units, grid)
                    )

    def test_balance_covers_fc2_b_once(self):
        # ExpertsKernel.balance in Python: monotone cut points from 0 to every job.
        for grid in (128, 136):
            for units in range(1, 129):
                mid = middle(units)
                size_a, size_b = TILES * STAGES * mid, TILES * STAGES * (units - mid)
                jobs_a, jobs_b = JOBS * mid, JOBS * (units - mid)
                if jobs_b < 2 * grid:
                    continue
                total = size_a + size_b + 3 * (jobs_a + jobs_b)
                cuts = []
                for c in range(grid + 1):
                    fc1 = c * size_a // grid + c * size_b // grid
                    x = c * total // grid - fc1 - 3 * (c * jobs_a // grid)
                    cuts.append(min(max((x + 1) // 3, 0), jobs_b))
                with self.subTest(grid=grid, units=units):
                    self.assertEqual(cuts[0], 0)
                    self.assertEqual(cuts[-1], jobs_b)
                    self.assertEqual(cuts, sorted(cuts))

    def test_claim_counters_rearm(self):
        # claim_items: CTA c starts on item c and claims until a claim fails; the
        # claim that returns total - 2 is the call's last and re-arms the counter.
        # fc2_dynamic: every CTA claims until one fails (total + grid - 2 re-arms).
        for grid in (128, 152):
            for total in (0, 1, grid - 1, grid, grid + 1, 3 * grid + 7):
                claims = max(0, total - grid) + min(grid, total)
                values = list(range(-1, -1 + claims))
                with self.subTest(grid=grid, total=total):
                    if claims:
                        self.assertEqual(values[-1], total - 2)
                    dynamic = list(range(-1, total + grid - 1))
                    self.assertEqual(dynamic[-1], total + grid - 2)


class WorklistGeometryTest(unittest.TestCase):
    def test_claimed_smem(self):
        for capacity in (16, 32, 64):
            moe = ExpertsKernel(8, capacity, 896, 152, claimed=1)
            misc = moe.off_misc
            with self.subTest(capacity=capacity):
                self.assertTrue(moe.walked and not moe.steal and not moe.pregrouped)
                self.assertLessEqual(moe.smem_bytes, GB300_SMEM)
                # Unit map and ring stay clear of the epilogue's hidden staging rows
                # (misc 3200-4223), the item queue and its barriers, and the unit queue.
                units = (moe.at_units, moe.at_units + 2 * moe.claim_cap)
                ring = (moe.at_ring, moe.at_ring + 256)
                queue = (misc + moe.CLAIM_QUEUE, misc + moe.CLAIM_BARS + 24)
                for a, b in ((units, ring), (units, queue), (ring, queue)):
                    self.assertTrue(a[1] <= b[0] or b[1] <= a[0], (a, b))
                for span in (units, ring):
                    self.assertTrue(span[1] <= misc + 3200 or span[0] >= misc + 4224)
                    self.assertLessEqual(span[1], moe.off_queue)
                # Token marks before the dependency wait fit the weight ring.
                self.assertLessEqual(896 * max(capacity, 16), 6 * 32768)

    def test_worklist_counters_after_steal(self):
        moe = ExpertsKernel(8, 8, 896, 136, static=True, dynamic=True)
        self.assertTrue(moe.static and moe.dynamic and not moe.claimed)
        self.assertGreaterEqual(moe.ws_claim, moe.ws_steal + 2 * 256 * 4)
        self.assertEqual(moe.workspace_bytes, moe.ws_claim + 16)
        # Grouped engines never walk statically; capacity <= 8 never claims.
        self.assertFalse(ExpertsKernel(8, 32, 896, 152, static=True).static)
        self.assertEqual(ExpertsKernel(8, 8, 896, 136, claimed=1).claimed, 0)


if __name__ == "__main__":
    unittest.main()
