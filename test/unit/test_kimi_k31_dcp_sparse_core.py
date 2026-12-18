# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 DCP sparse verify core on CPU: the KV split window the trtllm-gen CP core is
sized with (dsa/mla.py cp_split_window), the widths the pushing TcsDecode serves
(sm103/dsa/tcs_decode.py tcs_plan: TcsDecode, TcsDecodePair or neither, every reason listed), and DcpSparseValue's grid with
and without the pushing decode before it. The kernels themselves are checked on GPUs."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from sgl_nvidia_mega.kimi_k31.dsa import mla
except ImportError as error:  # SGLang missing on this runner
    mla = None
    MLA_SKIP = str(error)
else:
    MLA_SKIP = ""

try:
    from sgl_nvidia_mega.kimi_k31.sm103.dsa import mailbox, tcs_decode
except ImportError as error:  # CuTe DSL or SGLang missing on this runner
    tcs_decode = mailbox = None
    TCS_SKIP = str(error)
else:
    TCS_SKIP = ""


@unittest.skipIf(mla is None, f"mla module unavailable: {MLA_SKIP}")
class SplitWindow(unittest.TestCase):
    def test_local_share_of_the_top_k(self):
        self.assertEqual(mla.cp_split_window(8), 256)
        self.assertEqual(mla.cp_split_window(16), 128)
        self.assertEqual(mla.cp_split_window(2), 1024)
        self.assertEqual(mla.cp_split_window(3), 683)  # rounded up

    def test_one_split_at_dcp8(self):
        # trtllm-gen: ceil(min(max_seq_len, top_k) / (2 x 128)) CTAs per row at most
        window = mla.cp_split_window(8)
        self.assertEqual(-(-min(window, 2048) // 256), 1)


@unittest.skipIf(tcs_decode is None, f"tcs_decode module unavailable: {TCS_SKIP}")
class TcsPlan(unittest.TestCase):
    def test_one_wave_of_clusters(self):
        for rows in (1, 5, 8, 10, 16, 20, 32, 37):
            self.assertEqual(tcs_decode.tcs_plan(rows, 96, 8, 128), (4, []), rows)
        self.assertEqual(tcs_decode.tcs_plan(8, 96, 16, 128), (4, []))

    def test_pairs_past_one_wave_of_clusters(self):
        for rows in (38, 40, 64, 74):
            self.assertEqual(tcs_decode.tcs_plan(rows, 96, 8, 128), (2, []), rows)
        self.assertEqual(tcs_decode.tcs_plan(40, 96, 8, 128, sms=160), (4, []))

    def test_every_reason_is_listed(self):
        groups, reasons = tcs_decode.tcs_plan(75, 128, 32, 120)
        self.assertEqual(groups, 0)
        self.assertEqual(len(reasons), 3, reasons)
        joined = "; ".join(reasons)
        self.assertIn("128 gathered heads", joined)
        self.assertIn("DCP 32 owners", joined)
        self.assertIn(
            "75 rows: 150 CTAs of TcsDecodePair exceed one wave on 148 SMs", joined
        )

    def test_wide_steps_keep_trtllm(self):
        self.assertEqual(tcs_decode.tcs_plan(75, 96, 8, 128)[0], 0)
        self.assertEqual(tcs_decode.tcs_plan(80, 96, 8, 128)[0], 0)

    def test_sentinels_match_the_mailbox(self):
        self.assertEqual(tcs_decode.Q_SENT, mailbox.Q_SENT)
        self.assertEqual(tcs_decode.EMPTY_LSE, mailbox.EMPTY_LSE)
        self.assertEqual(tcs_decode.TCS_OWN, 96)


@unittest.skipIf(mailbox is None, f"mailbox module unavailable: {TCS_SKIP}")
class ValueGrid(unittest.TestCase):
    def test_pushed_merge_has_no_push_only_ctas(self):
        for rows in (5, 20, 40, 64):
            stock = mailbox.DcpSparseValue(12, 8, rows, 5, 128)
            pushed = mailbox.DcpSparseValue(12, 8, rows, 5, 128, sms=152, pushed=True)
            self.assertEqual(pushed.grid[2], 1)
            self.assertEqual(stock.rows_per_cta, 16)
            self.assertTrue(pushed.pushed)
            self.assertFalse(stock.pushed)

    def test_pushed_merge_rows_per_cta(self):
        # TP8 + DCP8 (12 heads): every Q5 (5 x 1..12), Q6 (6 x 1..10) and Q8 (8 x 1..8) verify width takes
        # PUSHED_MERGE's (rows per CTA, early trigger); the grid follows from it
        widths = (
            {5 * b for b in range(1, 13)}
            | {6 * b for b in range(1, 11)}
            | {8 * b for b in range(1, 9)}
        )
        self.assertEqual(set(mailbox.PUSHED_MERGE[12]), widths)
        for rows in sorted(widths):
            per, early = mailbox.PUSHED_MERGE[12][rows]
            self.assertIn(per, (2, 4, 8), rows)
            value = mailbox.DcpSparseValue(12, 8, rows, 5, 128, sms=152, pushed=True)
            self.assertEqual((value.rows_per_cta, value.early_trigger), (per, early))
            self.assertEqual(value.grid, (12, -(-rows // per), 1), rows)
        for rows, per in (
            (20, 8),
            (40, 8),
            (32, 4),
            (16, 8),
            (5, 2),
            (6, 2),
            (12, 4),
            (18, 8),
        ):
            self.assertEqual(mailbox.PUSHED_MERGE[12][rows][0], per, rows)

    def test_pushed_merge_fallback(self):
        # widths and head counts without a table entry: merge_rows (the fewest of 2 / 4 / 8
        # rows per CTA leaving a sixth of the SMs free), no early trigger
        for heads, rows, per in ((12, 7, 2), (12, 13, 2), (6, 20, 2), (6, 64, 4)):
            value = mailbox.DcpSparseValue(
                heads, 16, rows, 5, 128, sms=152, pushed=True
            )
            self.assertEqual(value.rows_per_cta, per, (heads, rows))
            self.assertFalse(value.early_trigger)
            self.assertLessEqual(heads * value.grid[1], 152 - 152 // 6)
        self.assertEqual(mailbox.merge_rows(12, 512, 152), 16)

    def test_stock_merge_keeps_16_rows(self):
        for rows in (5, 20, 64):
            stock = mailbox.DcpSparseValue(12, 8, rows, 5, 128, sms=152)
            self.assertEqual((stock.rows_per_cta, stock.early_trigger), (16, False))

    def test_stock_grid_unchanged(self):
        # one wave of push-only CTAs, at least 4 chunks per thread (DcpValue's rule)
        self.assertEqual(mailbox.DcpSparseValue(12, 8, 5, 5, 128).grid, (12, 1, 2))
        self.assertEqual(mailbox.DcpSparseValue(12, 8, 20, 5, 128).grid, (12, 2, 3))


if __name__ == "__main__":
    unittest.main()
