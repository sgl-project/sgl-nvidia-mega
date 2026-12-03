# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""K3.1 verify request contract: the served Breq per query width stays inside the 64-row
envelope that the row-sized buffers (DCP q mailbox CAP, sparse-attention _CP_MAX_ROWS,
o_proj / front / tail mailboxes) are built for."""

import unittest

from sgl_nvidia_mega.kimi_k31 import verify_contract as vc


class ServedRequestBatches(unittest.TestCase):
    def test_q8_serves_one_to_eight(self):
        self.assertEqual(vc.served_request_batches(8), tuple(range(1, 9)))

    def test_q5_serves_one_to_twelve(self):
        self.assertEqual(vc.served_request_batches(5), tuple(range(1, 13)))
        self.assertEqual(vc.verify_keys(5, range(1, 13))[-1], (12, 5, 60))

    def test_q6_serves_one_to_ten(self):
        self.assertTrue(vc.supported_query_width(6))
        self.assertEqual(vc.served_request_batches(6), tuple(range(1, 11)))
        self.assertEqual(
            vc.verify_keys(6, range(1, 11)), tuple((b, 6, 6 * b) for b in range(1, 11))
        )

    def test_only_the_served_blocks_and_legacy_q16_are_admitted(self):
        self.assertEqual(vc.SERVED_BLOCKS, (5, 6, 8))
        for q in (2, 3, 4, 7, 9, 12):
            with self.subTest(q=q):
                self.assertFalse(vc.supported_query_width(q))
                with self.assertRaises(ValueError):
                    vc.verify_keys(q, (1,))

    def test_rows_stay_inside_the_row_envelope(self):
        self.assertEqual(vc.MAX_VERIFY_ROWS, 64)
        for q in vc.SERVED_BLOCKS:
            keys = vc.verify_keys(q, vc.served_request_batches(q))
            self.assertLessEqual(max(rows for _, _, rows in keys), vc.MAX_VERIFY_ROWS)
            self.assertGreater((max(b for b, _, _ in keys) + 1) * q, vc.MAX_VERIFY_ROWS)

    def test_q16_is_breq1_only(self):
        self.assertEqual(vc.served_request_batches(16), (1,))

    def test_breq_past_the_envelope_is_refused(self):
        with self.assertRaises(ValueError):
            vc.verify_keys(5, range(1, 14))
        with self.assertRaises(ValueError):
            vc.verify_keys(8, range(1, 10))
        with self.assertRaises(ValueError):
            vc.verify_keys(6, range(1, 12))

    def test_row_sized_caps_did_not_move(self):
        # The caps derive from the Q8 tuple, not from the wider Q5 list.
        self.assertEqual(8 * max(vc.Q8_REQUEST_BATCHES), 64)
        self.assertEqual(vc.request_capacity(9, vc.served_request_batches(5)), 9)
        self.assertIsNone(vc.request_capacity(9, vc.served_request_batches(8)))
        self.assertEqual(vc.request_capacity(10, vc.served_request_batches(6)), 10)
        self.assertIsNone(vc.request_capacity(11, vc.served_request_batches(6)))


if __name__ == "__main__":
    unittest.main()
