# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 DcpValue on CPU: the planes of its grid and the threads its pushes are dealt to."""

import unittest

Q, HEADS, SIZE = 5, 12, 8


def _kernels(test):
    try:
        from sgl_nvidia_mega.kimi_k31.sm107.k3.mla import dcp
    except ImportError as error:
        test.skipTest(f"the SM107 kernels are not importable: {error}")
    return dcp


class Kernel(unittest.TestCase):
    def test_the_grid_has_nine_planes_where_one_wave_holds_them(self):
        dcp = _kernels(self)
        make = lambda rows, sms=212: dcp.DcpValue(HEADS, SIZE, rows, sms, Q)  # noqa: E731
        self.assertEqual(dcp.SPARSE_PLANES, 9)
        self.assertEqual(make(5).grid, (12, 1, 9))
        self.assertEqual(make(16).grid, (12, 1, 9))
        # capped at one wave of the 212 SMs
        self.assertEqual(make(20).grid, (12, 2, 8))
        self.assertEqual(make(40).grid, (12, 3, 5))
        self.assertEqual(make(5, 148).grid, (12, 1, 9))
        self.assertEqual(make(40, 148).grid, (12, 3, 4))

    def test_the_owner_plane_does_not_push(self):
        dcp = _kernels(self)
        kernel = dcp.DcpValue(HEADS, SIZE, 5, 212, Q)
        self.assertEqual((kernel.push_planes, kernel.push_threads), (8, 96 * 512))
        kernel = dcp.DcpValue(HEADS, SIZE, 40, 212, Q)
        self.assertEqual((kernel.push_planes, kernel.push_threads), (4, 144 * 512))
        with self.assertRaisesRegex(ValueError, "one plane of CTAs, none to push"):
            dcp.DcpValue(HEADS, SIZE, 5, 23, Q)


if __name__ == "__main__":
    unittest.main()
